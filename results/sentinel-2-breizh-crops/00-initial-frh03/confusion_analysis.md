# Held-out Crop-Confusion Analysis

Evaluation region: `frh03`

Parcels: 166,391

Models: Random Forest baseline and Transformer

## Overall comparison

| Metric | Random Forest | Transformer | Difference (Transformer - RF) |
|---|---:|---:|---:|
| Accuracy | 51.68% | 47.94% | -3.74 pp |
| Balanced accuracy | 24.37% | 30.12% | +5.74 pp |
| Macro F1 | 24.37% | 26.40% | +2.03 pp |
| Weighted F1 | 46.90% | 45.66% | -1.24 pp |

The Random Forest classifies more parcels correctly overall, primarily because
it performs strongly on the large corn and temporary-meadow classes. The
Transformer has better balanced accuracy and macro F1, indicating more even
performance across classes, but its gains on barley, wheat, and orchards do not
fully compensate for its lower recall on corn and permanent meadows.

## Per-class F1 comparison

| Crop | Support | Random Forest F1 | Transformer F1 | Better model |
|---|---:|---:|---:|---|
| Barley | 7,148 | 8.33% | 24.23% | Transformer |
| Wheat | 27,189 | 22.53% | 44.17% | Transformer |
| Rapeseed | 3,557 | 29.70% | 28.55% | Random Forest (slightly) |
| Corn | 41,992 | 67.46% | 66.83% | Random Forest (slightly) |
| Sunflower | 10 | 0.00% | 0.00% | Neither |
| Orchards | 1,223 | 0.30% | 7.14% | Transformer |
| Nuts | 10 | 0.00% | 0.00% | Neither |
| Permanent meadows | 32,534 | 29.98% | 10.28% | Random Forest |
| Temporary meadows | 52,728 | 61.01% | 56.37% | Random Forest |

Sunflower and nuts each have only ten held-out parcels. Their zero scores should
be reported with the support counts and should not be interpreted as stable
estimates of general crop performance.

## Main confusion patterns

Both models have difficulty separating permanent from temporary meadows:

- Random Forest: 64.20% of permanent meadows are predicted as temporary meadows.
- Transformer: 76.62% of permanent meadows are predicted as temporary meadows.

This is the dominant high-support confusion. The classes likely have similar
spectral signatures and seasonal vegetation patterns, and the Transformer in
particular collapses many permanent-meadow parcels into the larger temporary-
meadow class.

The Random Forest also confuses:

- 51.40% of wheat with corn.
- 38.70% of barley with temporary meadows.
- 34.54% of barley with corn.
- 41.54% of orchards with temporary meadows.

The Transformer reduces the wheat-to-corn failure substantially but introduces
different errors:

- 30.25% of wheat is predicted as temporary meadows.
- 26.36% of wheat is predicted as barley.
- 41.17% of barley is predicted as temporary meadows.
- 32.62% of corn is predicted as temporary meadows.
- 60.43% of orchards is predicted as temporary meadows.

The Transformer's wheat F1 improvement (22.53% to 44.17%) is meaningful, but
its broad tendency to predict temporary meadows limits overall accuracy.

## Interpretation

Neither model is uniformly superior on the geographically held-out region.
The Random Forest is the stronger choice when overall parcel accuracy is the
priority. The Transformer is more balanced across crop classes and is notably
better for wheat and barley, making it more informative when minority-class
performance matters.

The gap between validation performance and `frh03` test performance also shows
regional distribution shift. Model selection results from `frh02` should not be
reported as final performance; the metrics in this report are the appropriate
held-out comparison.
