# Results

All reportable outputs are separated by sensor, dataset and protocol:

- [`sentinel-2-breizh-crops/`](sentinel-2-breizh-crops/README.md): Sentinel-2 model development, final refits and early-season evaluation on BreizhCrops 2017.
- [`sentinel-1-fusion/`](sentinel-1-fusion/README.md): Sentinel-1 extraction/modeling, temporal fusion development, the selected final LSTM/S1 system and frozen early-season fusion.
- [`romania-dacia5-2021/`](romania-dacia5-2021/README.md): independent Romanian transfer case near Ghimbav, Brașov County.

Each directory contains its own split, model and selection protocol. Do not combine numbers from different protocols without naming them explicitly. Smoke-test outputs and large probability/checkpoint files are intentionally excluded from report artifacts.
