# Sentinel-1 / Sentinel-2 fusion results

## Final selected system

The final project system combines the 30-epoch Sentinel-2 LSTM refit with the 30-epoch Sentinel-1 temporal Transformer refit. A logistic stacker selected on `frh03` reaches **80.55% accuracy** and **80.18% weighted F1** on `frh04`. The macro-F1-selected scalar blend reaches the best official nine-class macro-F1, **58.37%**. Verified artifacts are in `04-final-lstm-s1-fusion/`; frozen early-season outputs are in `05-final-early-season/`.

The older `03-ensemble` is a separate temporal-S2 + temporal-S1 experiment (80.18% accuracy). It remains useful development evidence but is not the selected final configuration.

Results for the `ana-brihac/multimodal-fusion` work. This subtree is kept
separate from the frozen Sentinel-2 baseline under
`results/sentinel-2-breizh-crops/`
directories so it cannot disturb the Random Forest / Transformer / LSTM
benchmark that `final_refit.py` and `final_report.md` depend on.

## Protocol

Same split and classes as the main benchmark:

- Train: `frh01` + `frh02` (319,258 parcels)
- Development / checkpoint selection: `frh03` (166,391 parcels)
- Fixed evaluation region: `frh04` (122,614 parcels). The initial run followed frozen selection; later comparisons are project diagnostics after repeated inspection.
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
  This is the stronger single Sentinel-2 model (see run log).
- `02-s1-temporal/` — the Sentinel-1 model: the same `TemporalCropClassifier`
  architecture with 3 radar channels (VV, VH, VH-VV in dB) instead of 13
  reflectance bands.
- `03-ensemble/` — the S1 + S2 ensemble. `alpha_sweep.json` records the full
  blend-weight sweep on the development region.
- `01-s1s2-fusion/` — reserved for the joint two-branch
  `DualBranchCropClassifier`. Not trained; see "future work" in
  `models/deep-learning/README_fusion.md`.

## How results are produced

Checkpoints (`*.pt`) and the extracted Sentinel-1 arrays (`s1_*.npz`) are
gitignored. Their exact filenames, sizes, and SHA-256 hashes are recorded in
`artifacts/checkpoint_manifest.json`; matching copies are kept in the team's
shared model storage. Only metrics and
figures are committed here. `notebooks/colab_fusion_training.ipynb` runs all of
the below in order; full details are in
`models/deep-learning/README_fusion.md`.

```bash
# Sentinel-2 model, held out on frh04
python utils/evaluate_fusion.py --model temporal --modality s2 \
    --checkpoint temporal_noweights.pt --data-root ./data \
    --test-region frh04 --output-dir results/sentinel-1-fusion \
    --run-name 00b-s2-temporal-noweights

# Sentinel-1 model (--data-root is the directory holding s1_<region>.npz)
python utils/evaluate_fusion.py --model temporal --modality s1 \
    --checkpoint s1_temporal_best.pt --data-root <s1_dataset> \
    --test-region frh04 --output-dir results/sentinel-1-fusion \
    --run-name 02-s1-temporal

# Ensemble: dump probabilities for both models on frh03 and frh04 with
# --dump-probs, then choose alpha on frh03 and apply it once to frh04
python stretch_goal/blend_s1_s2.py \
    --s2-dev probs/s2_frh03.npz --s1-dev probs/s1_frh03.npz \
    --s2-test probs/s2_frh04.npz --s1-test probs/s1_frh04.npz \
    --output-dir results/sentinel-1-fusion --run-name 03-ensemble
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

### `02-s1-temporal` — Sentinel-1 only, held-out `frh04` (2026-09-06)

Same architecture and recipe as `00b`, but on the extracted Sentinel-1 series:
3 channels (VV, VH, VH-VV in dB), `--modality s1`, best epoch 8 of 16.

Sentinel-1 has only three channels, one of which is a linear combination of the
other two, so the encoder runs with `input_norm="none"` and the channels are
standardised in the dataset instead. A `LayerNorm` across three channels would
remove the absolute backscatter level at every timestep, and the seasonal rise
and fall of that level is the phenology signal.

| Held-out `frh04` | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| LSTM (original H01+H02 model) | 77.47% | 58.19% | 55.40% | 77.50% |
| LSTM (H01+H02+H03 final refit) | 79.07% | **59.83%** | **57.65%** | **79.22%** |
| S2 temporal (`00b`) | 79.17% | 56.61% | 56.45% | 79.13% |
| **S1 temporal (radar only)** | 76.83% | 55.54% | 55.88% | 76.76% |

A radar-only model reaches 76.8% accuracy and beats the original development
LSTM on macro-F1 (55.88 vs 55.40), but not the later final-refit LSTM (57.65).
Its macro-precision
(0.618) is well above the S2 model's (0.564) - it is confident about different
parcels, which is what makes the ensemble below worth building.

### `03-ensemble` — Sentinel-1 + Sentinel-2, held-out `frh04` (2026-09-06)

Late (decision-level) fusion: the two models predict independently and their
per-parcel class probabilities are mixed,

    p = alpha * p_s2 + (1 - alpha) * p_s1

`alpha` was swept on the development region `frh03` and frozen before this
particular ensemble was evaluated on `frh04`. The macro-F1 optimum was `alpha = 0.48`; the accuracy optimum was
`alpha = 0.50`, so the choice is insensitive to the selection metric.

| Held-out `frh04` | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer (old) | 51.65% | 43.85% | 36.37% | 55.56% |
| LSTM | 77.47% | **58.19%** | 55.40% | 77.50% |
| LSTM final refit | 79.07% | **59.83%** | **57.65%** | 79.22% |
| S2 temporal (`00b`) | 79.17% | 56.61% | 56.45% | 79.13% |
| S1 temporal | 76.83% | 55.54% | 55.88% | 76.76% |
| **S1 + S2 ensemble** | **80.18%** | 57.40% | **57.15%** | **79.94%** |

This earlier temporal-S2/S1 ensemble was the strongest artifact at that development stage on accuracy and weighted-F1. It
is +1.12 percentage points in accuracy over the final-refit LSTM, but lower by
0.50 points in macro-F1 and 2.43 points in balanced accuracy. Alpha is affected
by component calibration, so `alpha = 0.48` is not evidence that the sensors are
equally informative. Since H04 has now been inspected in multiple experiments,
subsequent comparisons must be described as exploratory.

#### Where the gain comes from - and where it does not

| Class | Support | S2 F1 | Ensemble F1 | change |
|---|---:|---:|---:|---:|
| barley | 5,978 | 0.912 | **0.938** | **+0.026** |
| wheat | 16,993 | 0.958 | 0.963 | +0.005 |
| rapeseed | 3,236 | 0.964 | 0.970 | +0.007 |
| corn | 31,333 | 0.969 | 0.964 | -0.005 |
| permanent meadows | 26,117 | 0.592 | 0.591 | -0.001 |
| temporary meadows | 38,391 | 0.687 | **0.710** | **+0.023** |
| orchards | 553 | 0.000 | 0.007 | ~0 |
| sunflower | 2 | 0.000 | 0.000 | 0 |
| nuts | 11 | 0.000 | 0.000 | 0 |

The gain is concentrated in `barley` and `temporary meadows` - both cases where
crop *structure* differs from the class they were being confused with (a cereal
canopy versus grass), which is exactly what radar backscatter measures.

**Radar did not rescue the rare classes.** `orchards` reaches F1 0.007 only
because the ensemble predicted that class three times and happened to be right
twice; that is noise, not a capability. `sunflower` (2 parcels) and `nuts` (11)
stay at zero. These classes are limited by how few labelled parcels exist in the
region, not by which sensor is used, and no fusion scheme can fix that.
