# Person 4 Preliminary Evaluation Report

## Scope

This report records the first reproducible experiment before GPU retraining and
the addition of an LSTM. It must remain separate from the later final benchmark.

The experiment compares a Random Forest and a small Transformer for crop-type
classification using Sentinel-2 L1C parcel time series from BreizhCrops.

## Experimental protocol

- Training region: `frh01` (178,613 parcels)
- Validation/model-selection region: `frh02` (140,645 parcels)
- Untouched test region: `frh03` (166,391 parcels)
- Classes: nine
- Input bands: 13
- Random seed: 42

The Random Forest receives padding-aware per-band temporal means. The
Transformer receives the ordered variable-length sequence with padding masks.
Both models are evaluated on exactly the same test parcel IDs and labels.

## Full-season results

| Metric | Random Forest | Transformer |
|---|---:|---:|
| Accuracy | 51.68% | 47.94% |
| Balanced accuracy | 24.37% | 30.12% |
| Macro F1 | 24.37% | 26.40% |
| Weighted F1 | 46.90% | 45.66% |

The Random Forest has higher overall accuracy. The Transformer has higher
balanced accuracy and macro F1, showing better average treatment of crop
classes despite making fewer correct predictions overall.

## Per-class findings

The Transformer substantially improves barley F1 (8.33% to 24.23%), wheat F1
(22.53% to 44.17%), and orchards F1 (0.30% to 7.14%). The Random Forest is
stronger for permanent meadows (29.98% versus 10.28%) and temporary meadows
(61.01% versus 56.37%). Corn is similar: 67.46% for Random Forest and 66.83%
for Transformer.

Sunflower and nuts both score zero, but `frh03` contains only ten examples of
each. These values are not stable estimates and must always be reported with
their support counts.

The dominant high-support confusion is permanent meadow to temporary meadow:
64.20% for Random Forest and 76.62% for Transformer.

## Early-season results

Both models were evaluated after retaining the first 10%, 20%, ..., 100% of
each parcel's valid observations.

| Threshold | Random Forest | Transformer |
|---|---:|---:|
| 80% of full accuracy | 40% observations | 60% observations |
| 90% of full accuracy | 80% observations | 80% observations |
| 80% of full macro F1 | 90% observations | 60% observations |
| 90% of full macro F1 | 90% observations | 90% observations |

At 50% of observations, Random Forest accuracy is 44.87% and macro F1 is
16.11%. Transformer accuracy is 32.72% and macro F1 is 19.90%. This mirrors the
full-season tradeoff: Random Forest favors overall accuracy, while Transformer
is more balanced across classes.

Performance is not strictly monotonic at every cutoff. This is plausible
because additional observations can shift decision boundaries or introduce
seasonally ambiguous signals. For example, the Transformer's permanent-meadow
F1 is higher at 50% than at 100%, showing that later observations can increase
confusion with temporary meadows.

## Reliability validation

The following checks passed:

1. Padding does not alter masked Transformer predictions.
2. Padding is excluded from Random Forest temporal means.
3. Every early-season prefix retains at least one valid observation.
4. Metrics preserve all class rows when a class is absent from a subset.
5. Both independent 100%-season metrics match the full evaluation to numerical
   floating-point precision.
6. Full and early-season outputs each contain all 166,391 test parcels.

Exact hashes for models and principal artifacts are stored in
`preliminary_manifest.json`.

## Limitations

- Only `frh01` was used for training, substantially less data than the official
  BreizhCrops benchmark setup.
- The Transformer is a CPU-feasible reduced configuration with two layers and
  64-dimensional embeddings.
- Observation positions are used instead of explicit calendar dates.
- The Random Forest discards seasonal ordering by averaging each band.
- Strong geographic and class-distribution shift exists between regions.
- Extremely rare classes make macro metrics unstable.

## Preliminary conclusion

Both models exceed uniform-random and majority-class baselines, but neither is
ready for reliable operational crop mapping. The experiment demonstrates that
model rankings depend on the metric: Random Forest leads in accuracy, while the
Transformer leads in balanced and macro performance. The next benchmark will
add an LSTM, stronger GPU training, more development data, and an untouched
`frh04` test region.
