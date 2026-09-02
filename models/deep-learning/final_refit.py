"""Fixed-epoch final refit on H01+H02+H03 with no validation leakage."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEEP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEEP_ROOT))

from data.dataset_loader import (  # noqa: E402
    NUM_BANDS,
    make_dataset_dataloader,
    make_multi_region_dataloader,
)
from model import CropClassifier, LSTMClassifier  # noqa: E402
from train import preload_dataset, run_preloaded_epoch  # noqa: E402


FINAL_REFIT_SPECS = {
    "transformer": {
        "epochs": 30,
        "learning_rate": 5e-4,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "config": {"n_embed": 128, "num_heads": 4, "num_layers": 3, "dropout": 0.2},
    },
    "lstm": {
        "epochs": 30,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": 512,
        "config": {"hidden_size": 128, "num_layers": 3, "dropout": 0.2, "bidirectional": True},
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("transformer", "lstm"), required=True)
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--train-regions", nargs="+", default=["frh01", "frh02", "frh03"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--preload-device", action="store_true")
    parser.add_argument("--preload-batch-size", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def class_weights(dataset):
    labels = dataset.index["classid"].to_numpy(dtype=int)
    counts = np.bincount(labels, minlength=dataset.nclasses)
    return torch.tensor(len(labels) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)


def main():
    args = parse_args()
    spec = FINAL_REFIT_SPECS[args.model]
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)
    train_loader = make_multi_region_dataloader(
        args.train_regions, root=args.data_root, batch_size=spec["batch_size"],
        shuffle=True, pin_memory=device.type == "cuda",
    )
    config = {"num_bands": NUM_BANDS, "num_classes": train_loader.dataset.nclasses, **spec["config"]}
    if args.model == "transformer":
        config["max_seq_len"] = train_loader.dataset.maxseqlength
        model = CropClassifier(**config)
    else:
        model = LSTMClassifier(**config)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_loader.dataset).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    if args.model == "lstm":
        # Freeze the ReduceLROnPlateau reductions observed in the successful
        # H01+H02/H03 run so the final refit does not require validation.
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[12, 15, 18, 21, 24, 27, 30],
            gamma=0.5,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=spec["epochs"]
        )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    latest = output.with_name(f"{output.stem}_latest.pt")
    history_path = output.with_name(f"{output.stem}_history.json")
    signature = {"model": args.model, "config": config, "train_regions": list(args.train_regions), "spec": spec, "seed": 42}
    history, start_epoch = [], 1
    if args.resume and latest.exists():
        checkpoint = torch.load(latest, map_location=device)
        if checkpoint.get("run_signature") != signature:
            raise ValueError("Final-refit checkpoint does not match this fixed configuration.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming after epoch {checkpoint['epoch']}")
    if not args.preload_device or device.type != "cuda":
        raise ValueError("Final Colab refit requires --preload-device on CUDA.")
    print(
        f"Train regions: {args.train_regions}; "
        f"training parcels: {len(train_loader.dataset):,}; "
        f"max length: {train_loader.dataset.maxseqlength}",
        flush=True,
    )
    preload_loader = make_dataset_dataloader(
        train_loader.dataset,
        batch_size=args.preload_batch_size,
        shuffle=False,
        pin_memory=True,
    )
    tensors = preload_dataset(preload_loader, train_loader.dataset.maxseqlength, device, "Preloading final-refit training data")
    allocated = torch.cuda.memory_allocated() / 1024**3
    print(f"Preloaded dataset on GPU; allocated memory: {allocated:.2f} GiB", flush=True)
    print(f"Final refit: {args.model}; regions={args.train_regions}; parcels={len(train_loader.dataset):,}; epochs={spec['epochs']}")
    for epoch in range(start_epoch, spec["epochs"] + 1):
        loss, accuracy = run_preloaded_epoch(model, tensors, spec["batch_size"], criterion, device, optimizer, scaler, f"Final refit epoch {epoch}")
        scheduler.step()
        row = {"epoch": epoch, "train_loss": loss, "train_accuracy": accuracy, "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        metadata = {
            "model_type": args.model,
            "experiment": "proven_lstm_final_refit" if args.model == "lstm" else "tuned_transformer_final_refit",
            "train_regions": list(args.train_regions), "validation_region": None,
            "fixed_epochs": spec["epochs"], "completed_epoch": epoch,
            "learning_rate": spec["learning_rate"], "weight_decay": spec["weight_decay"], "random_seed": 42,
        }
        payload = {"model_state": model.state_dict(), "config": config, "metadata": metadata}
        torch.save(payload, output)
        torch.save({**payload, "epoch": epoch, "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(), "history": history, "run_signature": signature}, latest)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Saved fixed-epoch final refit to", output)


if __name__ == "__main__":
    main()
