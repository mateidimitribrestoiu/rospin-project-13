# Sentinel-2 — BreizhCrops results

## Scope

These experiments classify nine BreizhCrops crop types from Sentinel-2 L1C
parcel time series. They do **not** contain Sentinel-1 inputs and they do not
constitute Romanian-coverage validation.

## Results map

| Stage | Purpose | Evaluation region |
|---|---|---|
| [`00-initial-frh03/`](00-initial-frh03/) | First reproducible RF/Transformer experiment | FRH03 |
| [`01-model-development/`](01-model-development/) | RF selection and neural checkpoint comparison | FRH03 |
| [`02-original-models/`](02-original-models/) | Original RF, Transformer, and LSTM benchmark | Untouched FRH04 |
| [`03-final-refits/`](03-final-refits/) | Models refitted on FRH01–FRH03 | Untouched FRH04 |
| [`04-final-refit-early-season/`](04-final-refit-early-season/) | Frozen refits versus available observations | Untouched FRH04 |

## Headline held-out comparison

| Model | Original accuracy | Refit accuracy | Original macro F1 | Refit macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 77.05% | 27.70% | 53.13% |
| Transformer | 51.65% | 76.53% | 36.37% | 55.77% |
| LSTM | 77.47% | **79.07%** | 55.40% | **57.65%** |

The original models trained on FRH01–FRH02, used FRH03 for development, and
were evaluated on FRH04. The refits trained on FRH01–FRH03 and were then
evaluated on FRH04. Because the refits include the former development region,
they are reported as a separate stage rather than silently replacing the
original benchmark.

The rejected 70.98%-accuracy Transformer run is deliberately excluded. It was
an intermediate published-hyperparameter refit and is neither the retained
51.65% original Transformer nor the retained 76.53% tuned final refit.

The historical RF/Transformer early-season experiment belongs to the initial
FRH03 stage and is archived under
[`00-initial-frh03/early-season-frh03/`](00-initial-frh03/early-season-frh03/).

## Interpretation

- The LSTM is the strongest retained model overall.
- The tuned Transformer ranks second on balanced accuracy and macro F1.
- The refitted Random Forest has slightly higher raw accuracy than the tuned
  Transformer, but worse class-balanced metrics.
- Sunflower and nuts have extremely small FRH04 support, so macro averages must
  always be interpreted alongside per-class support.
- Permanent/temporary meadow confusion and orchard recognition remain the main
  supported-class weaknesses.
