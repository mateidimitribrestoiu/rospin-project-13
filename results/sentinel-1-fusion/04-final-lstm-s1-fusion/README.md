# Final LSTM + Sentinel-1 fusion

This directory contains the lightweight verified outputs of the final fusion run. Large checkpoints, probability arrays and parcel-level French predictions are excluded from Git and identified by hash in `../../../artifacts/checkpoint_manifest.json`.

The S2 branch is the 30-epoch final-refit bidirectional LSTM. The S1 branch is the 30-epoch final-refit temporal Transformer. Both were refit on `frh01 + frh02 + frh03`; fusion parameters were selected on development-region probabilities and applied unchanged to `frh04`.

| Directory | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| `s2-lstm` | 79.07% | **59.83%** | 57.65% | 79.22% |
| `s1-temporal` | 76.75% | 56.15% | 56.34% | 75.07% |
| `alpha-macro` (`alpha=0.52`) | 79.58% | 59.51% | **58.37%** | 78.79% |
| `alpha-accuracy` (`alpha=0.66`) | 79.87% | 59.71% | 58.22% | 79.55% |
| `logistic-stacking` | **80.55%** | 57.55% | 57.92% | **80.18%** |

`logistic-stacking/showcase/support_sensitivity_metrics.csv` records the same predictions under nine-, seven- and six-class reporting views. The official result remains the nine-class metric.
