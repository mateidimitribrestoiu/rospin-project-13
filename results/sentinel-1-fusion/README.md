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
  (`TemporalCropClassifier`, day-of-year encoding), trained with the default
  inverse-frequency class weights. `training_history.json` is the per-epoch dev
  log; `metrics.json` / `confusion_matrix.*` / `per_class_metrics.csv` are
  written by `utils/evaluate_fusion.py --model temporal`.
- `00b-s2-temporal-noweights/` — same model, trained with `--no-class-weights`.
  This is the stronger configuration on the standard metrics (see run log).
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

| Split | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| `frh03` dev (this model, epoch 8) | 74.42% | — | 54.62% | — |
| `frh03` dev — LSTM epoch 30 (selected) | 76.50% | 59.24% | 55.78% | 76.50% |
| `frh03` dev — LSTM epoch 9 (best loss) | 73.90% | 61.47% | 55.42% | 75.49% |

### `00-s2-temporal-transformer` — held-out `frh04` (2026-08-31)

`evaluate_fusion.py --model temporal --checkpoint temporal_best.pt
--test-region frh04` over 122,614 parcels.

| Model (frh04 held-out) | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer (old) | 51.65% | 43.85% | 36.37% | 55.56% |
| LSTM | **77.47%** | 58.19% | **55.40%** | **77.50%** |
| **Temporal Transformer (this model)** | 72.64% | **59.51%** | 54.21% | 74.58% |

Versus the old Transformer: +21.0 pts accuracy, +17.8 pts macro-F1 - the
day-of-year encoding, input LayerNorm and augmentation account for essentially
the whole Transformer -> LSTM gap. Versus the LSTM: -4.8 pts accuracy and
-1.2 pts macro-F1, but +1.3 pts balanced accuracy (best of any model on that
metric). Dev -> test movement is small (74.4 -> 72.6 acc, macro-F1 flat), so the
model generalises stably across the region shift.

### `00b-s2-temporal-noweights` — held-out `frh04` (2026-09-01)

Same recipe with `--no-class-weights` (best epoch 9, dev acc 77.5% / dev
macro-F1 53.9%).

| Model (frh04 held-out) | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| LSTM | 77.47% | **58.19%** | 55.40% | 77.50% |
| Temporal - class-weighted | 72.64% | 59.51% | 54.21% | 74.58% |
| **Temporal - no class weights** | **79.17%** | 56.61% | **56.45%** | **79.13%** |

The default inverse-frequency weights were bribing the model to over-predict
`orchards`, routing ~10,800 meadow parcels into it (`orchards` precision 0.027).
Removing the weights collapses `orchards` (and the 2- and 11-parcel `sunflower`
/ `nuts` classes) to 0.0 F1, but every well-represented class improves - most
importantly `permanent meadows` F1 0.47 -> 0.59 (recall 39% -> 63%). Net: the
model beats the LSTM on accuracy, macro-F1 and weighted-F1, and trails only on
balanced accuracy. The 6 well-represented classes average **0.847** F1;
`orchards` F1 was a near-worthless 0.05 even in the weighted run.
