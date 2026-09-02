"""Train a restart-safe bidirectional LSTM crop classifier."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEEP_LEARNING_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEEP_LEARNING_ROOT))

from data.dataset_loader import (  # noqa: E402
    NUM_BANDS,
    get_regional_dataloaders,
    make_dataset_dataloader,
    valid_timestep_mask,
)
from model import LSTMClassifier  # noqa: E402
from train import preload_dataset, run_preloaded_epoch  # noqa: E402


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(dataset):
    labels = dataset.index["classid"].to_numpy(dtype=int)
    counts = np.bincount(labels, minlength=dataset.nclasses)
    weights = len(labels) / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, optimizer=None, description=""):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = total = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(loader, desc=description, leave=False, unit="batch")
        for x_batch, y_batch, _ in progress:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            mask = valid_timestep_mask(x_batch).float()
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch, mask)
            loss = criterion(logits, y_batch)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            batch_size = x_batch.size(0)
            total_loss += loss.item() * batch_size
            correct += logits.argmax(dim=-1).eq(y_batch).sum().item()
            total += batch_size
            progress.set_postfix(
                loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}"
            )
    return total_loss / total, correct / total


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument(
        "--train-regions", nargs="+", default=["frh01", "frh02"]
    )
    parser.add_argument("--val-region", default="frh03")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--preload-device",
        action="store_true",
        help="Load the complete train/validation split into device memory once.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default=str(DEEP_LEARNING_ROOT / "checkpoints" / "lstm_best.pt"),
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_loader, val_loader = get_regional_dataloaders(
        train_regions=args.train_regions,
        val_region=args.val_region,
        root=args.data_root,
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
    )
    config = {
        "num_bands": NUM_BANDS,
        "num_classes": train_loader.dataset.nclasses,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "bidirectional": True,
    }
    run_signature = {
        "config": config,
        "train_regions": list(args.train_regions),
        "validation_region": args.val_region,
        "random_seed": args.seed,
        "batch_size": args.batch_size,
        "amp": args.amp,
        "preload_device": args.preload_device,
    }
    model = LSTMClassifier(**config).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_loader.dataset).to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    latest_output = output.with_name(f"{output.stem}_latest.pt")
    history_path = output.with_name(f"{output.stem}_history.json")
    history = []
    best_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1

    if args.resume and latest_output.exists():
        checkpoint = torch.load(latest_output, map_location=device)
        if checkpoint.get("run_signature") != run_signature:
            raise ValueError(
                "Latest LSTM checkpoint configuration or data split does not match. "
                "Use a different --output path or omit --resume."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        best_loss = checkpoint["best_loss"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming after epoch {checkpoint['epoch']} from {latest_output}")

    print(
        f"Train regions: {args.train_regions}; validation region: {args.val_region}; "
        f"training parcels: {len(train_loader.dataset):,}; "
        f"validation parcels: {len(val_loader.dataset):,}"
    )
    preloaded = None
    if args.preload_device:
        if device.type != "cuda":
            raise ValueError("--preload-device requires a CUDA device.")
        max_seq_len = max(
            train_loader.dataset.maxseqlength, val_loader.dataset.maxseqlength
        )
        preload_train_loader = make_dataset_dataloader(
            train_loader.dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        train_tensors = preload_dataset(
            preload_train_loader, max_seq_len, device, "Preloading train"
        )
        val_tensors = preload_dataset(
            val_loader, max_seq_len, device, "Preloading validation"
        )
        preloaded = train_tensors, val_tensors
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"Preloaded datasets on GPU; allocated memory: {allocated:.2f} GiB")
    for epoch in range(start_epoch, args.epochs + 1):
        if preloaded is None:
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, device, optimizer,
                f"Epoch {epoch} train",
            )
            validation_loss, validation_accuracy = run_epoch(
                model, val_loader, criterion, device,
                description=f"Epoch {epoch} val",
            )
        else:
            train_loss, train_accuracy = run_preloaded_epoch(
                model, preloaded[0], args.batch_size, criterion, device,
                optimizer, scaler, f"Epoch {epoch} train",
            )
            validation_loss, validation_accuracy = run_preloaded_epoch(
                model, preloaded[1], args.batch_size, criterion, device,
                scaler=scaler, description=f"Epoch {epoch} val",
            )
        scheduler.step(validation_loss)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row))

        metadata = {
            "model_type": "lstm",
            "train_regions": args.train_regions,
            "validation_region": args.val_region,
            "best_epoch": epoch,
            "best_validation_loss": validation_loss,
            "random_seed": args.seed,
        }
        if validation_loss < best_loss - 1e-4:
            best_loss = validation_loss
            epochs_without_improvement = 0
            metadata["best_validation_loss"] = best_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "metadata": metadata,
                },
                output,
            )
        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "config": config,
                "history": history,
                "best_loss": best_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "metadata": metadata,
                "run_signature": run_signature,
            },
            latest_output,
        )
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after epoch {epoch}.")
            break
    print("Saved best LSTM checkpoint to", output)


if __name__ == "__main__":
    main()
