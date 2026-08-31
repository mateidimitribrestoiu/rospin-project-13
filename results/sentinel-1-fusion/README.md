# Sentinel-1 / Sentinel-2 fusion results

Results for the `ana-brihac/multimodal-fusion` work. This subtree is kept
separate from the frozen `results/final_h04/` and `results/development_*`
directories so it cannot disturb the Random Forest / Transformer / LSTM
benchmark that `final_refit.py` and `final_report.md` depend on.

## Protocol

Same split and classes as the main benchmark:

- Train: `frh01` + `frh02` (319,258 parcels)
- Development / checkpoint selection: `frh03` (166,391 parcels)
- Held-out test, evaluated once after selection is frozen: `frh04` (122,614 parcels)
- 9 crop classes, 13 Sentinel-2 L1C bands, random seed 42

Sentinel-2 baselines to beat (held-out `frh04`, from `results/final_report.md`):

| Model | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer (old) | 51.65% | 43.85% | 36.37% | 55.56% |
| **LSTM** | **77.47%** | **58.19%** | **55.40%** | **77.50%** |

## Directory layout

- `00-s2-temporal-transformer/` — the improved Sentinel-2 "Plan A" model
  (`TemporalCropClassifier`, day-of-year encoding). `training_history.json` is
  the per-epoch dev log; `metrics.json` / `confusion_matrix.*` /
  `per_class_metrics.csv` are written by `utils/evaluate_fusion.py --model temporal`.
- `01-s1s2-fusion/` — the two-branch `DualBranchCropClassifier`. Populated only
  once aligned Sentinel-1 data exists; until then any run here uses the
  placeholder (zero) S1 source and is equivalent to the S2-only model.

## How results are produced

```bash
# Plan A: train on Colab (see notebooks/colab_fusion_training.ipynb), then
python utils/evaluate_fusion.py --model temporal \
    --checkpoint models/deep-learning/checkpoints/temporal_best.pt \
    --test-region frh04 --output-dir results/sentinel-1-fusion

# Fusion (contingent on real Sentinel-1 data + models/deep-learning/train_fusion.py)
python utils/evaluate_fusion.py --model fusion \
    --checkpoint models/deep-learning/checkpoints/fusion_best.pt \
    --test-region frh04 --output-dir results/sentinel-1-fusion
```

## Run log

### `00-s2-temporal-transformer` — first dev run (2026-08-31)

`train_temporal.py --amp --preload-device --augment` (learned day-of-year
embedding, checkpoint selected on macro-F1), train `frh01`+`frh02`, validate
`frh03`. Best epoch 8 of 16 (early stopped, patience 8).

| Split | Accuracy | Macro F1 | Val loss |
|---|---:|---:|---:|
| `frh03` dev (this model, epoch 8) | 74.42% | 54.62% | 0.797 |
| `frh03` dev — LSTM epoch 30 (selected) | 76.50% | 55.78% | — |
| `frh03` dev — LSTM epoch 9 (best loss) | 73.90% | 55.42% | — |

Competitive with the LSTM on the development split and a large jump over the
old Transformer (whose `frh03` best validation loss was 1.79 vs 0.797 here).
Held-out `frh04` numbers for this model are not measured yet.
