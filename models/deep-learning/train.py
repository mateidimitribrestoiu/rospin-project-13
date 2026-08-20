"""Train the crop-classification Transformer reproducibly."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.dataset_loader import (  # noqa: E402
    NUM_BANDS,
    get_regional_dataloaders,
    valid_timestep_mask,
)
from model import CropClassifier  # noqa: E402


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model, loader, criterion, device, optimizer=None, scaler=None, description=""
):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = total = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(loader, desc=description, leave=False, unit="batch")
        for x_batch, y_batch, _ in progress:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            mask = valid_timestep_mask(x_batch).float()
            if training:
                optimizer.zero_grad(set_to_none=True)
            use_amp = scaler is not None and scaler.is_enabled()
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                logits = model(x_batch, mask)
                loss = criterion(logits, y_batch)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            batch_size = x_batch.size(0)
            total_loss += loss.item() * batch_size
            correct += logits.argmax(dim=-1).eq(y_batch).sum().item()
            total += batch_size
            progress.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}")
    return total_loss / total, correct / total


def class_weights(dataset):
    labels = dataset.index["classid"].to_numpy(dtype=int)
    counts = np.bincount(labels, minlength=dataset.nclasses)
    weights = len(labels) / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data")
    parser.add_argument(
        "--train-regions", nargs="+", default=["frh01", "frh02"]
    )
    parser.add_argument("--val-region", default="frh03")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-embed", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "checkpoints" / "model_best.pt"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint_latest.pt next to --output when available.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_loader, val_loader = get_regional_dataloaders(
        train_regions=args.train_regions,
        val_region=args.val_region,
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
    )
    num_classes = train_loader.dataset.nclasses
    max_seq_len = max(
        train_loader.dataset.maxseqlength, val_loader.dataset.maxseqlength
    )
    config = {
        "num_bands": NUM_BANDS,
        "num_classes": num_classes,
        "max_seq_len": max_seq_len,
        "n_embed": args.n_embed,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
    }
    run_signature = {
        "config": config,
        "train_regions": list(args.train_regions),
        "validation_region": args.val_region,
        "random_seed": 42,
        "batch_size": args.batch_size,
        "amp": args.amp,
    }
    model = CropClassifier(**config).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_loader.dataset).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    latest_output = output.with_name(f"{output.stem}_latest.pt")
    history = []
    best_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1
    if args.resume and latest_output.exists():
        checkpoint = torch.load(latest_output, map_location=device)
        if checkpoint.get("run_signature") != run_signature:
            raise ValueError(
                "Latest checkpoint configuration or data split does not match this run. "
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
        f"Training parcels: {len(train_loader.dataset):,}; "
        f"validation parcels: {len(val_loader.dataset):,}; max length: {max_seq_len}"
    )
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, f"Epoch {epoch} train"
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, device, scaler=scaler, description=f"Epoch {epoch} val"
        )
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        history.append(row)
        print(json.dumps(row))
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "metadata": {
                        "model_type": "transformer",
                        "train_regions": args.train_regions,
                        "validation_region": args.val_region,
                        "best_epoch": epoch,
                        "best_validation_loss": best_loss,
                        "random_seed": 42,
                    },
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
                "run_signature": run_signature,
            },
            latest_output,
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    history_path = output.with_name(f"{output.stem}_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Saved best checkpoint to", output)


if __name__ == "__main__":
    main()
