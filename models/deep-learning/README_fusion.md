# Day-of-year Transformer and S1/S2 fusion

## Current status

This document preserves the development history of the temporal-S2 + temporal-S1 ensemble (80.18% accuracy). The selected final project system was added later: final-refit Sentinel-2 LSTM + final-refit Sentinel-1 temporal Transformer + logistic stacking, reaching 80.55% accuracy. Its authoritative artifacts are in `results/sentinel-1-fusion/04-final-lstm-s1-fusion/`.


This is my work on the `ana-brihac/multimodal-fusion` branch. It has two parts.

**Part 1 - a better Sentinel-2 Transformer.** The original Transformer here
encoded the *position* of each observation (0, 1, 2, ...). Sentinel-2 time
series are sampled irregularly, so two parcels with the same number of
observations can cover very different parts of the season. My version
(`TemporalCropClassifier`) encodes the actual **day of year** of each
observation instead, and also normalises the input the way the LSTM does. This
part is finished, trained and evaluated on the held-out region.

**Part 2 - combining Sentinel-1 with Sentinel-2.** The idea (agreed with our
mentor) was to train a model on Sentinel-1 radar data and combine it with one of
our Sentinel-2 models. No Sentinel-1 data existed for these parcels, so I
extracted it myself from Google Earth Engine - a per-parcel VV/VH time series for
all 608,263 BreizhCrops parcels - trained a radar-only model on it, and blended
the two models' predictions. **The ensemble reaches 80.2% accuracy on the
held-out region. Against the later final-refit LSTM, that is +1.12 percentage
points of accuracy, while the LSTM remains higher on macro-F1 and balanced
accuracy.**

I also built a two-branch `DualBranchCropClassifier` that fuses the two sensors
*inside* one network. It is written and tested but not trained; the ensemble was
the agreed approach and it was what fitted in the time available.

I didn't touch the Random Forest, the LSTM, the original Transformer,
`utils/evaluate.py` or `final_refit.py`. Everything below is either a new file
or lines appended to an existing one, so the frozen Sentinel-2 baseline under
`results/sentinel-2-breizh-crops/`
benchmark still runs exactly as before.

## What you need to run this

**Where the artifacts are.** Model checkpoints and the Sentinel-1 arrays are too
big for git (`*.pt` is in `.gitignore`), so they are **not in the repo**. Their
exact filenames, sizes, and SHA-256 hashes are recorded in
`artifacts/checkpoint_manifest.json`; obtain matching copies from the team's
shared model storage.
Committed here are only the metrics, confusion matrices
and per-class tables under `results/sentinel-1-fusion/`.

| Artifact | What it is | Where |
|---|---|---|
| `temporal_noweights.pt` | the Sentinel-2 model (79.17%) | shared storage |
| `s1_temporal_best.pt` | the Sentinel-1 model (76.83%) | shared storage |
| `s1_dataset/s1_frh0{1..4}.npz` | the extracted radar series, ~420 MB | shared storage |
| `s1_export/*.csv` | raw Earth Engine export, 308 files | shared storage |
| `results/sentinel-1-fusion/**` | all metrics and figures | in the repo |

**To retrain or re-evaluate** you only need the `.pt` and `.npz` files above plus
this repo - no Earth Engine account, and Sentinel-1 training does not even
download BreizhCrops (the labels are inside the `.npz`).

**To re-extract the Sentinel-1 data from scratch** you additionally need:

- a Google Earth Engine account (free; register a non-commercial cloud project
  at earthengine.google.com) and your project id;
- `pip install earthengine-api geopandas` - deliberately kept out of
  `requirements.txt`, since only the extraction step needs them;
- roughly 8 Earth Engine EECU-hours for all four regions, well inside the free
  Community tier's monthly 150.

`notebooks/colab_fusion_training.ipynb` runs the whole pipeline end to end on
Colab in the intended order.

## New model code

**`model/temporal_encoding.py`** - `DateEmbedding`. Turns an integer day-of-year
tensor `[B, T]` (values 1-366, with 0 meaning "padding") into embeddings
`[B, T, n_embed]`. Two modes: `learned` (an `nn.Embedding` table with
`padding_idx=0`) or `sinusoidal` (a fixed table, row 0 zeroed). Anything outside
1-366 is clamped.

**`model/temporal_encoder.py`** - `TemporalEncoder`, the shared backbone. It
does: normalise the raw bands, a linear projection to `n_embed`, add the
`DateEmbedding` of the day-of-year, dropout, then `N` of the existing
`TransformerBlock`s (I reuse that class as-is), a final `LayerNorm`, and a
masked mean over the real (non-padded) timesteps. `forward(x, doy, mask=None)`
returns one vector per parcel, `[B, n_embed]`. If a whole sequence is padding it
returns exactly zeros - I had to add that guard because otherwise attention over
an all-masked row gives `NaN`, which then survives the pooling. The same encoder
is used by the single-modality model and by both fusion branches.

`input_norm` picks the input normalisation: `"layer"` (default, a
`LayerNorm` across the bands - right for the 13 Sentinel-2 bands) or `"none"`
for Sentinel-1, which is standardised per channel in the dataset instead. The
reasoning is in "Getting the Sentinel-1 data" below.

**`model/temporal_classifier.py`** - `TemporalCropClassifier`: the encoder plus
one linear layer. Its checkpoints are tagged
`metadata["model_type"] = "temporal_transformer"`.

**`model/fusion_classifier.py`** - `DualBranchCropClassifier`. Two
`TemporalEncoder`s, one for S2 (13 bands) and one for S1 (3 channels: VV, VH and
the VH-VV ratio in dB). The two pooled
vectors are combined, either by concatenation or by a learned gate
(`g*s2 + (1-g)*s1`), then a `LayerNorm` and a small MLP head. `forward` takes
the S2 stream and optionally the S1 stream; if the S1 arguments are left out,
that branch is skipped and replaced with zeros. Because an all-padding sequence
also pools to zero, feeding in an empty S1 tensor gives exactly the same output
as leaving S1 out entirely - which is what lets the whole pipeline be smoke
tested against a zero-filled S1 source. There's also a `modality_dropout`
option that randomly blanks the S1 branch during training so the model can't
end up completely dependent on it.

This is the *joint* fusion model. It is written and tested but not trained - the
result reported below is the ensemble instead (see "Future work").

**`model/__init__.py`** - now also exports `TemporalEncoder`,
`TemporalCropClassifier`, `DualBranchCropClassifier` and `S1_BANDS`.

## New data code

**`data/dataset_loader.py`** (appended, nothing existing changed) - a set of
day-of-year aware loaders that sit next to the originals:

- `day_of_year_from_doa` converts BreizhCrops' raw `doa` field (int64
  nanoseconds, raw L1C column 16) into a day-of-year 1-366.
- `full_sequence_transform_with_doy` returns `(reflectance[T,13], doy[T])`
  instead of just the reflectance.
- `collate_with_doy` pads a batch into `(x, doy, y, ids)` - reflectance padded
  with 0.0, day-of-year padded with 0.
- `get_regional_dataloaders_doy` / `get_evaluation_dataloader_doy` and the
  `*_with_doy` builders they use.

**`data/s1_loader.py`** - everything Sentinel-1. Two halves:

*The real data.* `S1RegionDataset` reads one `s1_<region>.npz` (built by
`stretch_goal/build_s1_dataset.py`) and yields
`((s1_x[T,3], s1_doy[T]), classid, parcel_id)` - the same shape
`collate_with_doy` already expects, so Sentinel-1 batches are the same
`(x, doy, y, ids)` 4-tuple as Sentinel-2 with 3 channels instead of 13. It
exposes `nclasses`, `maxseqlength` and `index` so the existing training helpers
work unchanged. `get_regional_dataloaders_s1` and `get_evaluation_dataloader_s1`
mirror their day-of-year Sentinel-2 counterparts. Channels are standardised with
`S1_CHANNEL_MEAN` / `S1_CHANNEL_STD`.

*The joint-fusion scaffold.* An "S1 source" is anything with
`get(parcel_id) -> (s1_x[T,3], s1_doy[T])`. `PlaceholderS1Dataset` (all zeros -
a fusion model on this is identical to S2-only) and `SyntheticS1Dataset`
(deterministic fake backscatter, for tests) exist so the two-branch model can be
smoke-tested; `FusionDataset` pairs a day-of-year BreizhCrops dataset with an S1
source by parcel id, and `collate_fusion` pads the two streams separately into
`(s2_x, s2_doy, s1_x, s1_doy, y, ids)`.

## Training script

**`models/deep-learning/train_temporal.py`** - trains `TemporalCropClassifier`.
It follows `train.py` closely (same checkpoint format, the `run_signature`
resume guard, cosine LR, AMP, the `--preload-device` GPU fast path) but works
with `(x, doy, y, ids)` batches. It only imports the plain helpers `set_seed`
and `class_weights` from `train.py`, not its training loop.

The flags I added on top of the usual ones:

| Flag | Default | What it does |
|---|---|---|
| `--modality` | `s2` | `s2` = 13 BreizhCrops bands; `s1` = 3 Sentinel-1 channels from `s1_<region>.npz` |
| `--date-embedding` | `learned` | `learned` or `sinusoidal` day-of-year embedding |
| `--augment` | off | train-only reflectance jitter (`--jitter-std`, 0.01) and random observation dropout (`--obs-dropout`, 0.15) |
| `--label-smoothing` | `0.0` | label smoothing in the cross-entropy loss |
| `--select-metric` | `macro_f1` | pick the best checkpoint by `macro_f1` or by `loss` |
| `--no-class-weights` | off | train without the inverse-frequency class weighting |
| `--class-weight-power` | `1.0` | raise the class weights to this power and renormalise: 1.0 = unchanged, 0.5 = softer, 0.0 = uniform (ignored with `--no-class-weights`) |

It saves the best checkpoint, a `_latest.pt` for resuming, and a
`_history.json` with the per-epoch numbers.

Example run (on Colab):

```
python models/deep-learning/train_temporal.py \
    --data-root ./data --train-regions frh01 frh02 --val-region frh03 \
    --amp --preload-device --augment --no-class-weights \
    --output checkpoints/temporal_noweights.pt --resume
```

## Evaluation script

**`utils/evaluate_fusion.py`** - held-out evaluation for the new checkpoint
types. It reuses all the metric, confusion-matrix and file-writing code from
`utils/evaluate.py` without changing it, and only adds a predict loop that
understands `(x, doy, ...)` and fusion batches.

```
python utils/evaluate_fusion.py --model temporal \
    --checkpoint checkpoints/temporal_noweights.pt \
    --data-root ./data --test-region frh04 \
    --output-dir results/sentinel-1-fusion
```

`--model` is `temporal` or `fusion`; `--modality {s2,s1}` picks the sensor for
`--model temporal`; `--run-name` sets the output sub-folder; `--dump-probs PATH`
also writes per-parcel softmax probabilities (needed to blend two models);
`--s1-source {placeholder,synthetic}` applies to `--model fusion` only.

## Tests

`tests/test_temporal_and_fusion.py`, 16 tests. Run them with pytest (plain
`python -m unittest tests/test_temporal_and_fusion.py` fails to import because
there's no `tests/__init__.py`):

```
python -m pytest tests/test_temporal_and_fusion.py -q
```

They check the date embedding (shapes, padding, determinism, clamping), the
encoder pooling and its invariance to zero-padding, the day-of-year conversion,
both collate functions, the fusion output shape, that the fusion model gives the
same answer with S1 left out as with an all-zero S1, that modality dropout is
off in eval mode, and that the fusion model can overfit a tiny synthetic batch.

## Getting the Sentinel-1 data

BreizhCrops ships only Sentinel-2, so the radar side had to be built from
scratch. Two scripts in `stretch_goal/`:

**`extract_s1.py`** takes each region's parcel polygons (BreizhCrops ships them
via `geodataframe()`), reduces them to centroids, bins them into a coarse
spatial grid, and samples `COPERNICUS/S1_GRD` VV/VH at every 2017 acquisition.
It writes long-format `id,date,VV,VH` CSVs to Google Drive, one per chunk (308
in total across the four regions).

The grid binning matters more than it looks. Chunking parcels in row order (or
by Morton/Z-order, which jumps across quadrant boundaries) leaves each chunk
scattered over the whole region, so Earth Engine computes Sentinel-1 over the
entire region for *every* chunk. Grid cells bound each chunk to ~18 km. That,
plus `tileScale=1` and 20 m sampling, cut the cost per chunk about 24x - the
difference between the extraction fitting in the free quota and not.

Two flags exist to avoid burning quota on a broken run: `--test N` samples
synchronously and prints real rows for almost nothing, and `--max-chunks N`
launches a single chunk so its cost can be measured before committing.

**`build_s1_dataset.py`** melts those CSVs into one `s1_<region>.npz` per region
- an offset-indexed layout for variable-length series, with the labels baked in
so training never needs the 1.6 GB BreizhCrops HDF5 files.

Result: **100% coverage** - every one of the 608,263 parcels has a Sentinel-1
series, median ~120 observations each. Unlike Sentinel-2 they are evenly spaced,
because radar sees through cloud.

Training on them is the same script with `--modality s1`:

```
python models/deep-learning/train_temporal.py --modality s1 \
    --data-root <dir with s1_*.npz> --train-regions frh01 frh02 --val-region frh03 \
    --amp --preload-device --augment --jitter-std 0.05 --no-class-weights \
    --output checkpoints/s1_temporal_best.pt --resume
```

One detail that matters: Sentinel-1 has only three channels, one of which is a
linear combination of the other two. A `LayerNorm` across three channels removes
the absolute backscatter level at every timestep - and the seasonal rise and
fall of that level *is* the phenology signal. So the S1 model runs with
`input_norm="none"` and the channels are standardised per-channel in the dataset
instead. (`--jitter-std` is also raised to 0.05, since standardised data has
unit variance where S2 reflectance sits in 0-1.)

## Combining the two models

`stretch_goal/blend_s1_s2.py` does decision-level fusion: both models predict
independently and their per-parcel class probabilities are mixed,

    p = alpha * p_s2 + (1 - alpha) * p_s1

`alpha` is swept on the development region `frh03` and frozen before `frh04` is
touched, so the held-out score is never tuned. The script writes the usual
metrics and confusion matrices plus the full sweep in `alpha_sweep.json`.

```
# one dump per (model, region); --modality selects the sensor
python utils/evaluate_fusion.py --model temporal --modality s2 \
    --checkpoint checkpoints/temporal_noweights.pt \
    --data-root ./data --test-region frh03 --dump-probs probs/s2_frh03.npz

python stretch_goal/blend_s1_s2.py \
    --s2-dev probs/s2_frh03.npz --s1-dev probs/s1_frh03.npz \
    --s2-test probs/s2_frh04.npz --s1-test probs/s1_frh04.npz \
    --output-dir results/sentinel-1-fusion --run-name 03-ensemble
```

## Results

Initially evaluated on the fixed `frh04` region (122,614 parcels), same split,
classes and seed as the main benchmark. Per-class numbers and the full
discussion are in `results/sentinel-1-fusion/README.md`.

| Model | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Random Forest | 50.23% | 27.26% | 27.70% | 48.94% |
| Transformer (original) | 51.65% | 43.85% | 36.37% | 55.56% |
| LSTM (original H01+H02 model) | 77.47% | 58.19% | 55.40% | 77.50% |
| LSTM (current H01+H02+H03 final refit) | 79.07% | **59.83%** | **57.65%** | 79.22% |
| S2 temporal Transformer, class-weighted | 72.64% | 59.51% | 54.21% | 74.58% |
| S2 temporal Transformer, `--no-class-weights` | 79.17% | 56.61% | 56.45% | 79.13% |
| S1 temporal Transformer (radar only) | 76.83% | 55.54% | 55.88% | 76.76% |
| **S1 + S2 ensemble (alpha = 0.48)** | **80.18%** | 57.40% | **57.15%** | **79.94%** |

Three things worth pulling out:

- The temporal Transformer experiment improved from 51.65% to 79.17% accuracy;
  date encoding was one change among several, so it is not a controlled estimate
  of the effect of date encoding alone. Dropping inverse-frequency class weights
  within the new temporal setup was worth another 6.5 points:
  they were bribing the model to over-predict the tiny `orchards` class, which
  dragged the well-represented classes down with it.
- A **radar-only** model reaches 76.83% without seeing a single optical band.
- At that development stage, the temporal ensemble was best on accuracy and weighted-F1. The
  final-refit LSTM remains best on macro-F1 and balanced accuracy. The near-even
  alpha is affected by probability calibration and must not be interpreted as
  proof that the sensors are equally informative.

The ensemble's gain is concentrated in `barley` (F1 +0.026) and `temporary
meadows` (+0.023) - classes whose structure differs from what they were being
confused with, which is what radar backscatter measures.

It did **not** fix the rare classes. `orchards` (553 parcels) reaches F1 0.007,
and `sunflower` (2 parcels) and `nuts` (11) stay at zero. Those classes are
limited by how few labelled parcels exist in the region, not by which sensor is
used, and no fusion scheme changes that.

## Future work

- **Joint fusion.** `DualBranchCropClassifier` fuses the two sensors inside one
  network rather than averaging two independent opinions, and in the literature
  that usually beats late fusion. It is written and tested; what is missing is a
  `train_fusion.py` (essentially `train_temporal.py` over `collate_fusion`
  batches, with a `--s2-init` flag to warm-start the S2 branch) and one training
  run. `FusionDataset` can now be pointed at the real `s1_*.npz` data instead of
  `PlaceholderS1Dataset`.
- **The rare classes** need more labelled parcels or a different evaluation
  protocol, not a different sensor.
- **Polygon means instead of centroids.** The extraction samples each parcel's
  centroid; averaging over the whole polygon would reduce speckle further, at
  roughly 10x the Earth Engine cost.
