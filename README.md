# RoSpin Project 13 — crop classification from satellite time series

RoSpin classifies agricultural parcels from year-long Sentinel-2 optical and Sentinel-1 radar sequences. The selected system uses a bidirectional LSTM for Sentinel-2, a day-of-year temporal Transformer for Sentinel-1, and a frozen logistic stacker trained on development-region probabilities.

## Verified headline results

All French results use BreizhCrops 2017 region `frh04` (122,614 parcels) as the fixed evaluation region. Model and fusion choices used `frh01`–`frh03`; later fusion comparisons on the already-inspected `frh04` region are final project diagnostics rather than a new untouched benchmark.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Sentinel-2 LSTM | 79.07% | **59.83%** | 57.65% | 79.22% |
| Sentinel-1 temporal Transformer | 76.75% | 56.15% | 56.34% | 75.07% |
| Frozen macro-F1 blend | 79.58% | 59.51% | **58.37%** | 78.79% |
| Frozen accuracy blend | 79.87% | 59.71% | 58.22% | 79.55% |
| **Logistic S1/S2 stacker** | **80.55%** | 57.55% | 57.92% | **80.18%** |

The stacker reaches F1 scores of 95.9–97.4% on barley, wheat, rapeseed and corn. The official nine-class macro-F1 is reduced by two nearly absent classes (2 sunflower and 11 nut parcels in `frh04`): the same predictions yield 74.47% macro-F1 over seven classes and 86.06% over the six major supported classes. These views supplement, not replace, the official metric.

The Romanian transfer case uses public DACIA5 2021 labels near Ghimbav in Brașov County. On 15 corn, winter-wheat and winter-rapeseed parcels aligned with the French taxonomy, the Sentinel-2 temporal Transformer and frozen temporal S2/S1 blend each classify 14/15 (93.3%); the Sentinel-2 LSTM classifies 11/15. No Romanian parcel was used for training or fusion-weight selection. See [`results/romania-dacia5-2021`](results/romania-dacia5-2021/README.md).

Authoritative final fusion artifacts are under [`results/sentinel-1-fusion/04-final-lstm-s1-fusion`](results/sentinel-1-fusion/04-final-lstm-s1-fusion/README.md).

This repository contains the source code for Project 13, focused on crop type classification using Sentinel-2 and Sentinel-1 satellite time-series data from the BreizhCrops dataset.

The project is modularly structured to support both classic Machine Learning experiments and Deep Learning architectures.

Project Structure:

data/: The core data pipeline. Contains dataset_loader.py for downloading, processing, and formatting Sentinel-2 data. (Local raw data is ignored via .gitignore).

models/: Model architectures. This is where classical Machine Learning models (e.g., Random Forest, XGBoost) and Deep Learning models (e.g., TempCNN, LSTM) will be implemented.

utils/: Reusable helper functions (metrics, evaluation plots, custom loss functions).

stretch_goal/: Advanced project features (spatial cross-validation, map visualizations, etc.).

eda.py: Script dedicated to Exploratory Data Analysis (class distributions, parcel counts, visualizations).

requirements.txt: List of dependencies required to run the project.

## Train the models

From the repository root:

```powershell
python models\baseline.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --output models\rf_development.pkl
python models\deep-learning\train.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --epochs 30 --patience 5 --output models\deep-learning\checkpoints\transformer_dev_best.pt --resume
python models\deep-learning\train_lstm.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --resume
```

The LSTM supports the same GPU-resident fast path:

```powershell
python models\deep-learning\train_lstm.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --epochs 30 --patience 30 --batch-size 512 --amp --preload-device --output models\deep-learning\checkpoints\lstm_preloaded_best.pt --resume
```

On a CUDA runtime, the Transformer supports a higher-throughput input path with
parallel workers, pinned asynchronous transfers, and mixed precision:

```powershell
python models\deep-learning\train.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --batch-size 1024 --num-workers 4 --prefetch-factor 2 --amp --output models\deep-learning\checkpoints\transformer_optimized_best.pt
```

If the complete split fits in GPU memory, `--preload-device` pays the HDF5 read
cost once and trains subsequent epochs directly from contiguous GPU tensors:

```powershell
python models\deep-learning\train.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --batch-size 512 --amp --preload-device --output models\deep-learning\checkpoints\transformer_preloaded_best.pt
```

For Colab GPU training, open `notebooks/colab_gpu_training.ipynb`, select a GPU
runtime, and set its Google Drive data/checkpoint paths. Its development runs
are restart-safe and can resume after a Colab disconnect. Because the repository
is private, add a read-only fine-grained token as `GITHUB_TOKEN` in Colab's
Secrets panel and enable notebook access before running the setup cell.

During development, the project trains on `frh01` + `frh02` and uses `frh03`
for validation and model selection. The selected frozen models are then
evaluated once on untouched `frh04`; no retraining uses `frh03` or `frh04`.

## Development evaluation

### Paper-aligned Random Forest reproduction

The original team Random Forest remains available through `models/baseline.py`.
A separate paper-aligned development experiment reproduces the BreizhCrops RF
design: cloud-free linear interpolation on 71 five-day dates (923 L1C
features), followed by 500 trees, maximum depth 25, and `sqrt` feature sampling.
It trains on `frh01` + `frh02` and validates on `frh03`:

```powershell
python models\rf_benchmark.py --data-root .\data --train-regions frh01 frh02 --val-region frh03 --output models\rf_benchmark_development.pkl
```

The model binary is ignored by Git; its JSON metadata is suitable for version
control. The 2020 paper specifies 71 dates separated by five days but does not
state the grid endpoints. This implementation records its explicit interior
full-year grid in the artifact metadata instead of presenting that detail as an
exact reproduction.

For the fixed published-inspired final refit, the Colab notebook trains each
selected model from scratch on `frh01` + `frh02` + `frh03` for a predetermined
epoch count, without a validation loader or early stopping, and evaluates the
frozen result on `frh04`. Deep-model final refits use
`models/deep-learning/final_refit.py`; existing development checkpoints and
results are not overwritten.

Evaluate saved models on the `frh03` development-validation parcels:

```powershell
python utils\evaluate.py --model both --data-root .\data --output-dir results
```

For a quick integration smoke test, limit the number of batches and write to a
separate directory:

```powershell
python utils\evaluate.py --model both --data-root .\data --output-dir results_smoke --max-batches 2
```

Each model directory contains:

- `metrics.json`: overall, balanced, macro, and weighted metrics
- `per_class_metrics.csv`: precision, recall, F1, and support per crop
- `confusion_matrix.csv` and `.npy`: reusable raw counts
- `confusion_matrix.png`: report-ready raw matrix
- `normalized_confusion_matrix.png`: class-normalized matrix
- `confusion_pairs.json`: largest directional crop confusions
- `predictions.csv`: parcel-level labels and predictions

Each benchmark directory contains a `comparison_summary.json` for the models
evaluated under that exact protocol. The complete, provenance-preserving
results index is in `results/sentinel-2-breizh-crops/README.md`. Results
produced with `--max-batches` are smoke tests and must not be reported as final
model performance.

After an LSTM checkpoint has been trained, evaluate all three model families
with:

```powershell
python utils\evaluate.py --model all --data-root .\data --lstm-model models\deep-learning\checkpoints\lstm_best.pt
```

For final held-out testing, freeze the choices made on `frh03`, use `frh04` as
the evaluation region, and write to a separate output directory. The original
model artifacts are in
`results/sentinel-2-breizh-crops/02-original-models/held-out-frh04/`. The
full-data refits are in
`results/sentinel-2-breizh-crops/03-final-refits/held-out-frh04/`. Model
binaries and raw parcel predictions remain local because of their size.

The retained neural refits can be regenerated independently with:

```powershell
python utils\evaluate.py --model transformer --data-root .\data --test-region frh04 --transformer-model models\deep-learning\checkpoints\transformer_tuned_final_refit.pt --output-dir results\sentinel-2-breizh-crops\03-final-refits\held-out-frh04
python utils\evaluate.py --model lstm --data-root .\data --test-region frh04 --lstm-model models\deep-learning\checkpoints\lstm_proven_final_refit.pt --output-dir results\sentinel-2-breizh-crops\03-final-refits\held-out-frh04
```

The paper-aligned Random Forest uses a different 923-feature interpolation
pipeline from the original temporal-mean baseline. Its aggregate result is
preserved, but its per-class artifacts require the dedicated evaluator that is
the next regeneration task; do not pass it through the legacy baseline branch
of `utils/evaluate.py`.

## Early-season evaluation

`utils/early_season.py` is retained only for the historical FRH03 experiment.
Use `utils/early_season_refits.py` for the frozen final models on FRH04. It
does not retrain: it retains the first 10%, 20%, ..., 100% of each parcel's
chronological observations and reruns inference.

Evaluate the neural refits on GPU:

```powershell
python utils\early_season_refits.py --models transformer lstm --data-root .\data --test-region frh04 --device cuda --output-dir results\sentinel-2-breizh-crops\04-final-refit-early-season
```

Then evaluate the existing paper-aligned Random Forest on a CPU/High-RAM
runtime and merge it into the same directory:

```powershell
python utils\early_season_refits.py --models random-forest --append --data-root .\data --test-region frh04 --device cpu --output-dir results\sentinel-2-breizh-crops\04-final-refit-early-season
```

The output includes overall and per-class CSV tables, accuracy and F1 curves,
and the first fraction at which each model reaches 80%, 90%, and 95% of its
full-season performance. Random Forest prefixes are interpolated using only
observations available at the cutoff; later acquisitions are never inspected.

The final Sentinel-1/Sentinel-2 combinations have a separate frozen-combiner
early-season evaluator. It retains the first 10%, 20%, ..., 100% of each
sensor's chronological acquisitions independently, reruns the two frozen base
models, and applies the H03-selected scalar alphas and logistic-stacker
coefficients unchanged on H04:

```powershell
python stretch_goal\early_season_fusion.py `
  --s2-model .\checkpoints\lstm_proven_final_refit.pt `
  --s1-model .\checkpoints\s1_temporal_final_refit_30ep.pt `
  --s2-data-root .\data --s1-data-root .\data\s1_dataset `
  --macro-alpha-config .\results\sentinel-1-fusion\04-final-lstm-s1-fusion\alpha-macro\alpha_sweep.json `
  --accuracy-alpha-config .\results\sentinel-1-fusion\04-final-lstm-s1-fusion\alpha-accuracy\alpha_sweep.json `
  --stacker-config .\results\sentinel-1-fusion\04-final-lstm-s1-fusion\logistic-stacking\stacking_search.json `
  --output-dir .\results\sentinel-1-fusion\05-final-early-season --device cuda
```

This is an inference-only deployment diagnostic. It does not select a new
weight at each H04 fraction and does not use H04 to tune the fusion.

## Reliability checks

Run the evaluation reliability tests with:

```powershell
python -m pytest -q
```

The checks cover padding-aware Random Forest features, valid prefix lengths,
metrics with absent classes, and Transformer prediction invariance to added
zero-padding.
