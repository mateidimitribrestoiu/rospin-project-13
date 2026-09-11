"""Compare best-loss and final development checkpoints on H03 in one data pass."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.dataset_loader import get_evaluation_dataloader  # noqa: E402
from evaluate import (  # noqa: E402
    get_class_names,
    load_sequence_model,
    predict_all,
    save_model_results,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--checkpoint-root", default=str(PROJECT_ROOT / "colab"))
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "results"
            / "sentinel-2-breizh-crops"
            / "01-model-development"
            / "neural-checkpoints"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(requested)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_root = Path(args.checkpoint_root)
    checkpoint_paths = {
        "transformer_best_loss": checkpoint_root / "transformer_optimized_best.pt",
        "transformer_epoch_30": checkpoint_root / "transformer_optimized_best_latest.pt",
        "lstm_best_loss": checkpoint_root / "lstm_preloaded_best.pt",
        "lstm_epoch_30": checkpoint_root / "lstm_preloaded_best_latest.pt",
    }
    models = {}
    metadata = {}
    for name, path in checkpoint_paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"Loading {name} from {path} on {device}", flush=True)
        model, model_metadata, config = load_sequence_model(path, device)
        checkpoint = torch.load(path, map_location="cpu")
        models[name] = model
        metadata[name] = {
            **model_metadata,
            "config": config,
            "checkpoint": path.name,
            "checkpoint_epoch": checkpoint.get("epoch", model_metadata.get("best_epoch")),
        }

    loader = get_evaluation_dataloader(
        root=args.data_root,
        region="frh03",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    class_names = get_class_names(loader.dataset)
    y_true, predictions, parcel_ids, _ = predict_all(loader, None, models, device)
    evaluation_metadata = {
        "region": "frh03",
        "held_out": False,
        "purpose": "development checkpoint selection",
        "class_names": class_names,
        "batch_size": args.batch_size,
        "sample_count": int(len(y_true)),
    }
    summary = {}
    for name, prediction in predictions.items():
        summary[name] = save_model_results(
            args.output_dir,
            name,
            y_true,
            prediction,
            parcel_ids,
            class_names,
            metadata[name],
            evaluation_metadata,
        )
        print(name, json.dumps(summary[name], indent=2), flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison_summary.json").write_text(
        json.dumps({"evaluation": evaluation_metadata, "models": summary}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
