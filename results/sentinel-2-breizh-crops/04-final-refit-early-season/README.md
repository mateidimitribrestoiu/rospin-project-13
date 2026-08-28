# Final-refit early-season evaluation on FRH04

The frozen final-refit Random Forest, Transformer, and LSTM were evaluated on
all 122,614 held-out FRH04 parcels after exposing the first 10%, 20%, ..., 100%
of each parcel's chronological Sentinel-2 acquisitions. No model was retrained.

## Overall accuracy

| Available observations | LSTM | Random Forest | Transformer |
|---:|---:|---:|---:|
| 10% | 24.88% | 22.97% | 5.19% |
| 20% | 36.53% | 37.75% | 25.24% |
| 30% | 50.80% | 51.59% | 36.76% |
| 40% | 72.00% | **73.60%** | 54.30% |
| 50% | **75.78%** | 74.56% | 66.04% |
| 60% | **76.72%** | 75.57% | 71.03% |
| 70% | 73.22% | **76.47%** | 75.51% |
| 80% | **77.92%** | 76.78% | 75.93% |
| 90% | **77.27%** | 77.07% | 77.08% |
| 100% | **79.07%** | 77.05% | 76.53% |

## Main findings

- The largest gain occurs between 30% and 40% of available observations.
- Random Forest reaches at least 95% of its full-season accuracy and macro F1
  at 40%.
- LSTM reaches at least 95% of full-season accuracy at 50% and macro F1 at 80%.
- Transformer reaches at least 95% of both full-season accuracy and macro F1
  at 70%.
- Major crops become strong around the halfway point; orchards and the two
  meadow classes remain the main supported-class weaknesses.
- The RF 10% result is provisional: 76,533 parcels had no cloud-free prefix
  observation and used the documented finite-observation fallback. Only 226
  required it at 20%, and none required it from 30% onward.

Fractions refer to each parcel's observation count, not directly to calendar
dates or percentage of the year. Slight non-monotonicity is expected because
later acquisitions can add noise to a model trained on full-season sequences.

## Artifacts

- `metrics_by_fraction.csv`: overall metrics for 3 models x 10 fractions.
- `per_class_metrics_by_fraction.csv`: precision, recall, F1, and support.
- `summary.json`: model provenance, thresholds, and RF fallback counts.
- `*_by_fraction.png`: comparison curves.
