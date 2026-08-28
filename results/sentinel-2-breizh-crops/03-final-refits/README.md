# Final refits — held-out FRH04 benchmark

These models were refitted on FRH01, FRH02, and FRH03, then evaluated on the
same 122,614 FRH04 parcels and nine-class label space.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 77.05% | 52.89% | 53.13% | 75.47% |
| Transformer (tuned, 30 epochs) | 76.53% | 58.30% | 55.77% | 77.12% |
| LSTM (30 epochs) | **79.07%** | **59.83%** | **57.65%** | **79.22%** |

The LSTM is the retained leader. The Transformer is second on balanced
accuracy and macro F1. Random Forest per-class predictions have not yet been
regenerated locally; its aggregate metrics and full model metadata are
preserved in the held-out directory.

The 70.98% published-hyperparameter Transformer is intentionally excluded.
