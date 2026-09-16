"""Held-out evaluation for the day-of-year Transformer and the S1/S2 fusion model.

This is the day-of-year aware counterpart of :mod:`utils.evaluate`. It reuses
that module's metric, confusion-matrix and artifact writers unchanged, and only
adds:

* checkpoint loaders that recognise ``metadata["model_type"]`` in
  ``{"temporal_transformer", "fusion"}``;
* a predict loop over ``(x, doy, ...)`` batches (temporal) or
  ``(s2_x, s2_doy, s1_x, s1_doy, ...)`` batches (fusion).

``utils/evaluate.py`` itself is not modified: the RF / Transformer / LSTM
held-out runs and ``final_refit.py`` keep using it as before.

Examples
--------
Temporal Transformer on the held-out region::

    python utils/evaluate_fusion.py --model temporal \
        --checkpoint models/deep-learning/checkpoints/temporal_best.pt \
        --test-region frh04

Fusion model against the placeholder S1 source (equivalent to S2-only until
real Sentinel-1 data exists)::

    python utils/evaluate_fusion.py --model fusion \
        --checkpoint models/deep-learning/checkpoints/fusion_best.pt \
        --test-region frh04 --s1-source placeholder
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
# Project root must come first: models/deep-learning/utils.py (a module) would
# otherwise shadow the repo-root utils/ package and break `from utils.evaluate`.
sys.path.insert(0, str(DEEP_LEARNING_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import (  # noqa: E402
    REGIONS,
    full_sequence_transform_with_doy,
    get_evaluation_dataloader_doy,
    make_dataset,
)
from data.s1_loader import (  # noqa: E402
    FusionDataset,
    PlaceholderS1Dataset,
    SyntheticS1Dataset,
    collate_fusion,
)
from model import DualBranchCropClassifier, TemporalCropClassifier  # noqa: E402
from utils.evaluate import (  # noqa: E402  (reused, unmodified)
    get_class_names,
    resolve_device,
    save_model_results,
)

DEFAULT_RUN_NAME = {
    "temporal": "00-s2-temporal-transformer",
    "fusion": "01-s1s2-fusion",
}
EXPECTED_MODEL_TYPE = {
    "temporal": "temporal_transformer",
    "fusion": "fusion",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the temporal / fusion models.")
    parser.add_argument("--model", choices=("temporal", "fusion"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--test-region", default="frh04")
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "results" / "sentinel-1-fusion")
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Sub-directory under --output-dir; defaults per model.",
    )
    parser.add_argument(
        "--modality", choices=("s2", "s1"), default="s2",
        help="--model temporal only: s2 reads BreizhCrops from --data-root, "
        "s1 reads s1_<region>.npz from --data-root.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dump-probs", metavar="PATH", default=None,
        help="Also write per-parcel softmax probabilities to this .npz "
        "(ids, y_true, probs). Needed to blend two models.",
    )
    parser.add_argument(
        "--s1-source",
        choices=("placeholder", "synthetic"),
        default="placeholder",
        help="Fusion only: which stand-in Sentinel-1 source to pair with S2.",
    )
    parser.add_argument("--s1-seq-len", type=int, default=1)
    return parser.parse_args()


def _check_model_type(metadata, model_choice):
    actual = metadata.get("model_type")
    expected = EXPECTED_MODEL_TYPE[model_choice]
    if actual != expected:
        raise ValueError(
            f"Checkpoint model_type is {actual!r}; expected {expected!r} for "
            f"--model {model_choice}."
        )


def load_model(path, model_choice, device):
    checkpoint = torch.load(path, map_location=device)
    missing = {"model_state", "config"}.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing: {sorted(missing)}")
    metadata = checkpoint.get("metadata", {})
    _check_model_type(metadata, model_choice)
    cls = TemporalCropClassifier if model_choice == "temporal" else DualBranchCropClassifier
    model = cls(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, metadata, checkpoint["config"]


def build_s1_source(name, seq_len):
    if name == "placeholder":
        return PlaceholderS1Dataset(seq_len=seq_len)
    return SyntheticS1Dataset()


def make_loader(model_choice, args):
    if model_choice == "temporal":
        if getattr(args, "modality", "s2") == "s1":
            from data.s1_loader import get_evaluation_dataloader_s1

            return get_evaluation_dataloader_s1(
                root=args.data_root,
                region=args.test_region,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
        return get_evaluation_dataloader_doy(
            root=args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            region=args.test_region,
        )
    s2_dataset = make_dataset(
        region=args.test_region,
        root=args.data_root,
        transform=full_sequence_transform_with_doy,
    )
    fusion_dataset = FusionDataset(
        s2_dataset, build_s1_source(args.s1_source, args.s1_seq_len)
    )
    return DataLoader(
        fusion_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fusion,
        num_workers=args.num_workers,
    )


def base_dataset(loader):
    """Unwrap to the BreizhCrops dataset that carries class metadata."""
    dataset = loader.dataset
    return getattr(dataset, "s2_dataset", dataset)


def predict_all(model, loader, model_choice, device, max_batches=None,
                keep_probs=False):
    labels, parcel_ids, preds, probs = [], [], [], []
    with torch.inference_mode():
        progress = tqdm(loader, desc="Held-out evaluation", unit="batch")
        for batch_index, batch in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            if model_choice == "temporal":
                x, doy, y, ids = batch
                logits = model(x.to(device), doy.to(device))
            else:
                s2_x, s2_doy, s1_x, s1_doy, y, ids = batch
                logits = model(
                    s2_x.to(device),
                    s2_doy.to(device),
                    None,
                    s1_x.to(device),
                    s1_doy.to(device),
                )
            preds.append(logits.argmax(dim=-1).cpu().numpy())
            if keep_probs:
                probs.append(
                    torch.softmax(logits.float(), dim=-1).cpu().numpy()
                )
            labels.append(y.numpy())
            parcel_ids.extend(ids)
    if not labels:
        raise ValueError("Evaluation produced no batches.")
    stacked = np.concatenate(probs) if keep_probs else None
    return np.concatenate(labels), np.concatenate(preds), parcel_ids, stacked


def main():
    args = parse_args()
    device = resolve_device(args.device)
    run_name = args.run_name or DEFAULT_RUN_NAME[args.model]

    print(f"Loading {args.model} checkpoint from {args.checkpoint} on {device}")
    model, metadata, config = load_model(args.checkpoint, args.model, device)

    loader = make_loader(args.model, args)
    class_names = get_class_names(base_dataset(loader))

    y_true, y_pred, parcel_ids, probs = predict_all(
        model, loader, args.model, device, args.max_batches,
        keep_probs=args.dump_probs is not None,
    )
    if len(parcel_ids) != len(y_true):
        raise RuntimeError("Parcel IDs and labels became misaligned.")

    if args.dump_probs is not None:
        dump_path = Path(args.dump_probs)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        np.savez_compressed(
            dump_path,
            ids=np.array(parcel_ids, dtype=np.int64),
            y_true=y_true,
            probs=probs.astype(np.float32),
            class_names=np.array(class_names),
            region=np.array(args.test_region),
            modality=np.array(args.modality if args.model == "temporal" else "fusion"),
            checkpoint_sha256=np.array(checkpoint_hash),
        )
        print(f"Wrote per-parcel probabilities to {dump_path} {probs.shape}")

    evaluation_metadata = {
        "region": args.test_region,
        "held_out": args.test_region == "frh04" and args.max_batches is None,
        "protocol": "exploratory_h04" if args.test_region == "frh04" else "development",
        "class_names": class_names,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "sample_count": int(len(y_true)),
    }
    if args.model == "temporal":
        evaluation_metadata["modality"] = args.modality
    if args.model == "fusion":
        evaluation_metadata["s1_source"] = args.s1_source

    metrics = save_model_results(
        args.output_dir,
        run_name,
        y_true,
        y_pred,
        parcel_ids,
        class_names,
        {**metadata, "config": config},
        evaluation_metadata,
    )
    print(json.dumps({"run": run_name, "metrics": metrics}, indent=2))
    print(f"Saved evaluation artifacts to {(Path(args.output_dir) / run_name).resolve()}")


if __name__ == "__main__":
    main()
