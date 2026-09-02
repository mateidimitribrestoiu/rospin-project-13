# Original models — held-out FRH04 benchmark

These are the original, frozen development choices. They trained on FRH01 and
FRH02, used FRH03 for validation/model selection, and were evaluated once on
the untouched FRH04 region.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer | 51.65% | 43.85% | 36.37% | 55.56% |
| LSTM | **77.47%** | **58.19%** | **55.40%** | **77.50%** |

Full model-level artifacts are under [`held-out-frh04/`](held-out-frh04/).
The longer interpretation is in [`report.md`](report.md).
