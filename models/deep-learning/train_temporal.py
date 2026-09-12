"""Train the day-of-year Transformer (``TemporalCropClassifier``) reproducibly.

This is the Sentinel-2 "Plan A" trainer. It mirrors ``train.py`` (same
checkpoint format, ``run_signature`` guard, resume, cosine LR schedule, AMP and
``--preload-device`` fast path) but:

* consumes the day-of-year aware dataloaders, so every batch is
  ``(x, doy, y, ids)`` instead of ``(x, y, ids)``;
* trains :class:`~model.temporal_classifier.TemporalCropClassifier`;
* adds ``--augment`` (train-only temporal jitter + observation dropout),
  ``--label-smoothing`` and ``--select-metric {loss,macro_f1}``.

``train.py`` and ``train_lstm.py`` are not imported for their training loops
(those assume a 3-tuple batch); only the side-effect-free helpers ``set_seed``
and ``class_weights`` are reused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.dataset_loader import (  # noqa: E402
    NUM_BANDS,
    full_sequence_transform_with_doy,
    get_regional_dataloaders_doy,
    make_dataset_dataloader_with_doy,
    make_multi_region_dataset,
)
from model import TemporalCropClassifier  # noqa: E402
from train import class_weights, set_seed  # noqa: E402  (side-effect-free helpers)


# --------------------------------------------------------------------------- #
# Augmentation (training split only)
# --------------------------------------------------------------------------- #
def augment_batch(
    x: torch.Tensor,
    doy: torch.Tensor,
    mask: torch.Tensor,
    jitter_std: float,
    obs_dropout: float,
):
    """Add reflectance jitter and randomly drop valid observations.

    ``mask`` is a float tensor ``[B, T]`` (1 = valid). Rows keep at least one
    observation. Dropped steps are zeroed in ``x`` and ``doy`` so the model's
    masking and the recomputed ``mask`` stay consistent.
    """
    if jitter_std > 0:
        x = x + torch.randn_like(x) * jitter_std * mask.unsqueeze(-1)
    if obs_dropout > 0:
        keep = (torch.rand_like(mask) > obs_dropout).to(mask.dtype)
        new_mask = mask * keep
        empty = new_mask.sum(dim=1) == 0
        if empty.any():
            new_mask[empty] = mask[empty]
        x = x * new_mask.unsqueeze(-1)
        doy = doy * new_mask.long()
        mask = new_mask
    return x, doy, mask


# --------------------------------------------------------------------------- #
# Epoch loops
# --------------------------------------------------------------------------- #
def _step(model, x, doy, y, criterion, optimizer, scaler, device, augment):
    x = x.to(device, non_blocking=True)
    doy = doy.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    # Day-of-year zero is the padding contract. Real standardized observations
    # can legitimately have values that sum to zero, so values must not define
    # sequence validity.
    mask = doy.ne(0).to(dtype=x.dtype)
    training = optimizer is not None
    if training and augment is not None:
        x, doy, mask = augment_batch(x, doy, mask, *augment)
    if training:
        optimizer.zero_grad(set_to_none=True)
    use_amp = scaler is not None and scaler.is_enabled()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(x, doy, mask)
        loss = criterion(logits, y)
    if training:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    return loss.detach(), logits.detach(), y.detach()


def run_epoch_doy(
    model, loader, criterion, device, optimizer=None, scaler=None,
    description="", augment=None, collect_predictions=False,
):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = total = 0.0
    preds_all, labels_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(loader, desc=description, leave=False, unit="batch")
        for x_batch, doy_batch, y_batch, _ in progress:
            loss, logits, y = _step(
                model, x_batch, doy_batch, y_batch, criterion,
                optimizer, scaler, device, augment,
            )
            batch_size = y.size(0)
            predictions = logits.argmax(dim=-1)
            total_loss += loss.item() * batch_size
            correct += predictions.eq(y).sum().item()
            total += batch_size
            if collect_predictions:
                preds_all.append(predictions.cpu())
                labels_all.append(y.cpu())
            progress.set_postfix(
                loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}"
            )
    macro_f1 = None
    if collect_predictions:
        preds = torch.cat(preds_all).numpy()
        labels = torch.cat(labels_all).numpy()
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    return total_loss / total, correct / total, macro_f1


def preload_dataset_doy(loader, max_seq_len, device, description, num_bands=NUM_BANDS):
    """Materialise a doy-aware dataset once as contiguous device tensors."""
    sample_count = len(loader.dataset)
    x_all = torch.empty(
        (sample_count, max_seq_len, num_bands), dtype=torch.float32, device=device
    )
    doy_all = torch.zeros(
        (sample_count, max_seq_len), dtype=torch.long, device=device
    )
    y_all = torch.empty(sample_count, dtype=torch.long, device=device)
    offset = 0
    for x_batch, doy_batch, y_batch, _ in tqdm(loader, desc=description, unit="batch"):
        if x_batch.size(1) < max_seq_len:
            pad = max_seq_len - x_batch.size(1)
            x_batch = F.pad(x_batch, (0, 0, 0, pad))
            doy_batch = F.pad(doy_batch, (0, pad))
        end = offset + x_batch.size(0)
        x_all[offset:end].copy_(x_batch, non_blocking=True)
        doy_all[offset:end].copy_(doy_batch, non_blocking=True)
        y_all[offset:end].copy_(y_batch, non_blocking=True)
        offset = end
    if device.type == "cuda":
        torch.cuda.synchronize()
    return x_all, doy_all, y_all


def run_preloaded_epoch_doy(
    model, tensors, batch_size, criterion, device,
    optimizer=None, scaler=None, description="", augment=None,
    collect_predictions=False,
):
    training = optimizer is not None
    model.train(training)
    x_all, doy_all, y_all = tensors
    order = (
        torch.randperm(len(y_all), device=device)
        if training
        else torch.arange(len(y_all), device=device)
    )
    total_loss = correct = total = 0.0
    preds_all, labels_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(
            range(0, len(y_all), batch_size), desc=description, unit="batch"
        )
        for start in progress:
            idx = order[start : start + batch_size]
            loss, logits, y = _step(
                model, x_all[idx], doy_all[idx], y_all[idx], criterion,
                optimizer, scaler, device, augment,
            )
            current = y.size(0)
            predictions = logits.argmax(dim=-1)
            total_loss += loss.item() * current
            correct += predictions.eq(y).sum().item()
            total += current
            if collect_predictions:
                preds_all.append(predictions.cpu())
                labels_all.append(y.cpu())
            progress.set_postfix(
                loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}"
            )
    macro_f1 = None
    if collect_predictions:
        preds = torch.cat(preds_all).numpy()
        labels = torch.cat(labels_all).numpy()
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    return total_loss / total, correct / total, macro_f1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data",
                        help="BreizhCrops root for --modality s2; the directory "
                        "holding s1_<region>.npz for --modality s1.")
    parser.add_argument("--modality", choices=("s2", "s1"), default="s2",
                        help="s2 = 13-band BreizhCrops reflectance (default); "
                        "s1 = 3-channel Sentinel-1 (VV, VH, VH-VV) in dB.")
    parser.add_argument("--train-regions", nargs="+", default=["frh01", "frh02"])
    parser.add_argument("--val-region", default="frh03")
    parser.add_argument(
        "--final-refit",
        action="store_true",
        help="Train for exactly --epochs on all --train-regions with no validation "
        "or early stopping. Use only after configuration/epoch selection.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Run every requested development epoch while still saving the best "
        "validation checkpoint. Final refits already always run fixed epochs.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--preload-batch-size",
        type=int,
        default=1024,
        help="I/O-only batch size used while copying datasets to the GPU.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--preload-device", action="store_true",
        help="Load the whole train/validation split into device memory once.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--n-embed", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--date-embedding", choices=("learned", "sinusoidal"), default="learned"
    )
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--select-metric", choices=("loss", "macro_f1"), default="macro_f1",
        help="Validation metric used to pick the best checkpoint.",
    )
    parser.add_argument(
        "--augment", action="store_true",
        help="Enable train-only reflectance jitter + observation dropout.",
    )
    parser.add_argument("--jitter-std", type=float, default=0.01)
    parser.add_argument("--obs-dropout", type=float, default=0.15)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument(
        "--class-weight-power", type=float, default=1.0,
        help="Raise the inverse-frequency class weights to this power, then "
        "renormalise to mean 1. 1.0 = unchanged, 0.5 = softened, 0.0 = uniform. "
        "Ignored when --no-class-weights is set.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parent / "checkpoints" / "temporal_best.pt"
        ),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from <output stem>_latest.pt when its signature matches.",
    )
    return parser.parse_args()


def is_improvement(metric, value, best):
    if metric == "loss":
        return value < best - 1e-4
    return value > best + 1e-4


def main():
    args = parse_args()
    if args.final_refit and "frh04" in args.train_regions:
        raise ValueError("frh04 is the test region and cannot be used for final refitting")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if args.modality == "s1":
        from data.s1_loader import (
            S1_NUM_BANDS,
            get_regional_dataloaders_s1,
            make_s1_dataloader,
            make_s1_dataset,
        )

        num_bands = S1_NUM_BANDS
        if args.final_refit:
            train_dataset = make_s1_dataset(args.train_regions, args.data_root)
            train_loader = make_s1_dataloader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                prefetch_factor=args.prefetch_factor,
            )
            val_loader = None
        else:
            train_loader, val_loader = get_regional_dataloaders_s1(
                train_regions=args.train_regions,
                val_region=args.val_region,
                root=args.data_root,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                prefetch_factor=args.prefetch_factor,
            )
    else:
        num_bands = NUM_BANDS
        if args.final_refit:
            train_dataset = make_multi_region_dataset(
                args.train_regions,
                root=args.data_root,
                transform=full_sequence_transform_with_doy,
            )
            train_loader = make_dataset_dataloader_with_doy(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                prefetch_factor=args.prefetch_factor,
            )
            val_loader = None
        else:
            train_loader, val_loader = get_regional_dataloaders_doy(
                train_regions=args.train_regions,
                val_region=args.val_region,
                root=args.data_root,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                prefetch_factor=args.prefetch_factor,
            )
    num_classes = train_loader.dataset.nclasses
    max_seq_len = train_loader.dataset.maxseqlength
    if val_loader is not None:
        max_seq_len = max(max_seq_len, val_loader.dataset.maxseqlength)
    config = {
        "num_bands": num_bands,
        "num_classes": num_classes,
        "n_embed": args.n_embed,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "date_embedding": args.date_embedding,
        # Sentinel-1 has only 3 channels and is standardised per channel in the
        # dataset; a LayerNorm across them would erase the backscatter level.
        "input_norm": "none" if args.modality == "s1" else "layer",
    }
    run_signature = {
        "config": config,
        "modality": args.modality,
        "train_regions": list(args.train_regions),
        "validation_region": args.val_region,
        "final_refit": args.final_refit,
        "random_seed": args.seed,
        "batch_size": args.batch_size,
        "preload_batch_size": args.preload_batch_size,
        "epochs": args.epochs,
        "no_early_stopping": args.no_early_stopping,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "amp": args.amp,
        "preload_device": args.preload_device,
        "augment": args.augment,
        "jitter_std": args.jitter_std,
        "obs_dropout": args.obs_dropout,
        "label_smoothing": args.label_smoothing,
        "select_metric": args.select_metric,
        "no_class_weights": args.no_class_weights,
        "class_weight_power": args.class_weight_power,
    }

    model = TemporalCropClassifier(**config).to(device)
    weight = None
    if not args.no_class_weights:
        weight = class_weights(train_loader.dataset)
        if args.class_weight_power != 1.0:
            weight = weight.pow(args.class_weight_power)
            weight = weight * (len(weight) / weight.sum())  # renormalise to mean 1
        weight = weight.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weight, label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    augment = (args.jitter_std, args.obs_dropout) if args.augment else None

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    latest_output = output.with_name(f"{output.stem}_latest.pt")

    history = []
    best_metric = float("inf") if args.select_metric == "loss" else float("-inf")
    epochs_without_improvement = 0
    start_epoch = 1
    if args.resume and latest_output.exists():
        checkpoint = torch.load(latest_output, map_location=device)
        if checkpoint.get("run_signature") != run_signature:
            raise ValueError(
                "Latest checkpoint signature does not match this run. "
                "Use a different --output or omit --resume."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        best_metric = checkpoint.get("best_metric", best_metric)
        epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming after epoch {checkpoint['epoch']} from {latest_output}")

    protocol = "fixed-epoch final refit" if args.final_refit else "development"
    message = (
        f"Protocol: {protocol}; training parcels: {len(train_loader.dataset):,}; "
        f"max length: {max_seq_len}"
    )
    if val_loader is not None:
        message += f"; validation parcels: {len(val_loader.dataset):,}"
    print(message)

    train_tensors = val_tensors = None
    if args.preload_device:
        if device.type != "cuda":
            raise ValueError("--preload-device requires a CUDA device.")
        preload_train_loader = make_dataset_dataloader_with_doy(
            train_loader.dataset, batch_size=args.preload_batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        )
        train_tensors = preload_dataset_doy(
            preload_train_loader, max_seq_len, device, "Preloading train", num_bands
        )
        if val_loader is not None:
            val_tensors = preload_dataset_doy(
                val_loader, max_seq_len, device, "Preloading validation", num_bands
            )
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"Preloaded datasets on GPU; allocated memory: {allocated:.2f} GiB")

    for epoch in range(start_epoch, args.epochs + 1):
        if args.final_refit:
            if train_tensors is None:
                train_loss, train_acc, _ = run_epoch_doy(
                    model, train_loader, criterion, device, optimizer, scaler,
                    f"Final refit epoch {epoch}", augment=augment,
                )
            else:
                train_loss, train_acc, _ = run_preloaded_epoch_doy(
                    model, train_tensors, args.batch_size, criterion, device,
                    optimizer, scaler, f"Final refit epoch {epoch}", augment=augment,
                )
            scheduler.step()
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(row)
            print(json.dumps(row))
            payload = {
                "model_state": model.state_dict(),
                "config": config,
                "metadata": {
                    "model_type": "temporal_transformer",
                    "modality": args.modality,
                    "experiment": f"{args.modality}_temporal_final_refit",
                    "train_regions": list(args.train_regions),
                    "validation_region": None,
                    "fixed_epochs": args.epochs,
                    "completed_epoch": epoch,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "date_embedding": args.date_embedding,
                    "augment": args.augment,
                    "jitter_std": args.jitter_std,
                    "obs_dropout": args.obs_dropout,
                    "no_class_weights": args.no_class_weights,
                    "class_weight_power": args.class_weight_power,
                    "random_seed": args.seed,
                },
            }
            torch.save(payload, output)
            torch.save(
                {
                    **payload,
                    "epoch": epoch,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "history": history,
                    "run_signature": run_signature,
                },
                latest_output,
            )
            continue

        if train_tensors is None:
            train_loss, train_acc, _ = run_epoch_doy(
                model, train_loader, criterion, device, optimizer, scaler,
                f"Epoch {epoch} train", augment=augment,
            )
            val_loss, val_acc, val_macro_f1 = run_epoch_doy(
                model, val_loader, criterion, device, scaler=scaler,
                description=f"Epoch {epoch} val", collect_predictions=True,
            )
        else:
            train_loss, train_acc, _ = run_preloaded_epoch_doy(
                model, train_tensors, args.batch_size, criterion, device,
                optimizer, scaler, f"Epoch {epoch} train", augment=augment,
            )
            val_loss, val_acc, val_macro_f1 = run_preloaded_epoch_doy(
                model, val_tensors, args.batch_size, criterion, device,
                scaler=scaler, description=f"Epoch {epoch} val",
                collect_predictions=True,
            )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "validation_macro_f1": val_macro_f1,
        }
        history.append(row)
        print(json.dumps(row))

        selected_value = val_loss if args.select_metric == "loss" else val_macro_f1
        if is_improvement(args.select_metric, selected_value, best_metric):
            best_metric = selected_value
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "metadata": {
                        "model_type": "temporal_transformer",
                        "modality": args.modality,
                        "train_regions": args.train_regions,
                        "validation_region": args.val_region,
                        "best_epoch": epoch,
                        "best_validation_loss": val_loss,
                        "best_validation_accuracy": val_acc,
                        "best_validation_macro_f1": val_macro_f1,
                        "selection_metric": args.select_metric,
                        "date_embedding": args.date_embedding,
                        "augment": args.augment,
                        "no_class_weights": args.no_class_weights,
                        "class_weight_power": args.class_weight_power,
                        "random_seed": args.seed,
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
                "best_metric": best_metric,
                "epochs_without_improvement": epochs_without_improvement,
                "run_signature": run_signature,
            },
            latest_output,
        )

        if (not args.no_early_stopping
                and epochs_without_improvement >= args.patience):
            print(f"Early stopping after {epoch} epochs.")
            break

    history_path = output.with_name(f"{output.stem}_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    label = "fixed-epoch final-refit checkpoint" if args.final_refit else "best checkpoint"
    print(f"Saved {label} to", output)


if __name__ == "__main__":
    main()
