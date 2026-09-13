# Initial FRH03 experiment

This is the first reproducible Sentinel-2 BreizhCrops experiment. It trained on
FRH01, selected models on FRH02, and tested a Random Forest and small
Transformer on FRH03. It predates the LSTM and the later FRH04 benchmark.

- [`held-out-frh03/`](held-out-frh03/) contains the model artifacts.
- [`report.md`](report.md) records the original interpretation.
- [`confusion_analysis.md`](confusion_analysis.md) details class confusions.
- [`manifest.json`](manifest.json) preserves artifact hashes and split details.
