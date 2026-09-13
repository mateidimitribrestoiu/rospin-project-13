# Original-model crop-classification benchmark

## Experimental protocol

The models were trained on the `frh01` and `frh02` regions (319,258 parcels).
The `frh03` region (166,391 parcels) was used for development validation and
checkpoint selection. After those choices were frozen, the selected models
were evaluated once on the untouched `frh04` region (122,614 parcels). No
training or model selection used `frh04`.

The compared model families are a Random Forest using padding-aware temporal
band means, a small Transformer, and a bidirectional LSTM. All three models
were evaluated on the same parcels and nine crop classes.

## Development selection on frh03

| Model | Selected state | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| Random Forest | 400 trees, depth 20, leaf size 2 | 51.42% | 25.39% | 25.71% | 48.12% |
| Transformer | Epoch 17, best validation loss | 49.10% | 36.67% | 30.36% | 54.12% |
| LSTM | Epoch 30 | **76.50%** | **59.24%** | **55.78%** | **76.50%** |

The Transformer epoch-17 checkpoint was preferred to epoch 30 because its
validation accuracy and F1 scores were higher. LSTM epoch 30 was selected
because it improved validation accuracy and macro F1 over the best-loss epoch
9 checkpoint. Detailed development results are in
`../01-model-development/report.md`.

## Final held-out results on frh04

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer | 51.65% | 43.85% | 36.37% | 55.56% |
| LSTM | **77.47%** | **58.19%** | **55.40%** | **77.50%** |

The LSTM is clearly the strongest model: it exceeds the Transformer by 25.82
percentage points in accuracy and 19.04 points in macro F1. Its H04 accuracy is
also 0.97 points above its H03 validation accuracy, indicating stable overall
generalization across these regions. The Transformer improves class-balanced
metrics over the Random Forest, but neither approaches the LSTM.

## LSTM class-level results on frh04

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Barley | 69.14% | 96.79% | 80.66% | 5,978 |
| Wheat | 94.67% | 92.23% | 93.43% | 16,993 |
| Rapeseed | 92.04% | 96.48% | 94.21% | 3,236 |
| Corn | 96.62% | 96.33% | 96.47% | 31,333 |
| Sunflower | 0.00% | 0.00% | 0.00% | 2 |
| Orchards | 6.25% | 21.34% | 9.67% | 553 |
| Nuts | 0.00% | 0.00% | 0.00% | 11 |
| Permanent meadows | 59.34% | 50.30% | 54.45% | 26,117 |
| Temporary meadows | 69.24% | 70.25% | 69.74% | 38,391 |

The strongest classes are corn, rapeseed, and wheat. The main supported-class
error is confusion between meadow types: 42.52% of permanent meadows are
classified as temporary meadows, while 22.29% of temporary meadows are
classified as permanent. Orchard performance is weak. Sunflower and nuts have
only 2 and 11 H04 examples respectively, so their individual results are not
statistically reliable and strongly depress macro metrics.

## Conclusion

The bidirectional LSTM is the recommended model for this task. Its 77.47%
held-out accuracy and 77.50% weighted F1 substantially outperform both the
classical baseline and the small Transformer. Accuracy alone would obscure
rare-class failures, so macro F1, per-class metrics, and confusion matrices
should be reported alongside it. Future work should prioritize imbalance-aware
handling of rare crops and the permanent-versus-temporary meadow distinction.

## Reproduction and artifacts

The exact training commands and data split are documented in the repository
README. Final machine-readable metrics, per-class tables, confusion matrices,
plots, and confusion-pair summaries are under `held-out-frh04/`. The test
suite is run with:

```powershell
python -m pytest -q
```

Large model checkpoints, raw datasets, and parcel-level prediction CSV files
are intentionally ignored by Git. Early-season analysis is a separate,
deferred experiment and is not included in the results above.
