# Day-of-year Transformer and S1/S2 fusion

This is my work on the `ana-brihac/multimodal-fusion` branch. It has two parts.

**Part 1 - a better Sentinel-2 Transformer.** The original Transformer here
encoded the *position* of each observation (0, 1, 2, ...). Sentinel-2 time
series are sampled irregularly, so two parcels with the same number of
observations can cover very different parts of the season. My version
(`TemporalCropClassifier`) encodes the actual **day of year** of each
observation instead, and also normalises the input the way the LSTM does. This
part is finished, trained and evaluated on the held-out region.

**Part 2 - a two-branch fusion model.** A colleague suggested extending the
Transformer into a Sentinel-1 + Sentinel-2 fusion model. I built the whole
structure for it - `DualBranchCropClassifier` (one temporal encoder per
modality) and a Sentinel-1 data loader - and it is tested and working. The
Sentinel-1 data itself still has to be assembled (that part is on me), so for
now the model runs against a zero-filled placeholder and just behaves like the
S2-only model. Once I build the real S1 dataset it's ready to train; see the
last section.

I didn't touch the Random Forest, the LSTM, the original Transformer,
`utils/evaluate.py` or `final_refit.py`. Everything below is either a new file
or lines appended to an existing one, so the frozen `results/final_h04/`
benchmark still runs exactly as before.

## New model code

**`model/temporal_encoding.py`** - `DateEmbedding`. Turns an integer day-of-year
tensor `[B, T]` (values 1-366, with 0 meaning "padding") into embeddings
`[B, T, n_embed]`. Two modes: `learned` (an `nn.Embedding` table with
`padding_idx=0`) or `sinusoidal` (a fixed table, row 0 zeroed). Anything outside
1-366 is clamped.

**`model/temporal_encoder.py`** - `TemporalEncoder`, the shared backbone. It
does: `LayerNorm` on the raw bands, a linear projection to `n_embed`, add the
`DateEmbedding` of the day-of-year, dropout, then `N` of the existing
`TransformerBlock`s (I reuse that class as-is), a final `LayerNorm`, and a
masked mean over the real (non-padded) timesteps. `forward(x, doy, mask=None)`
returns one vector per parcel, `[B, n_embed]`. If a whole sequence is padding it
returns exactly zeros - I had to add that guard because otherwise attention over
an all-masked row gives `NaN`, which then survives the pooling. The same encoder
is used by the single-modality model and by both fusion branches.

**`model/temporal_classifier.py`** - `TemporalCropClassifier`: the encoder plus
one linear layer. Its checkpoints are tagged
`metadata["model_type"] = "temporal_transformer"`.

**`model/fusion_classifier.py`** - `DualBranchCropClassifier`. Two
`TemporalEncoder`s, one for S2 (13 bands) and one for S1 (3 bands: VV, VH and
the VH-VV ratio in dB - a guess until we see the real data). The two pooled
vectors are combined, either by concatenation or by a learned gate
(`g*s2 + (1-g)*s1`), then a `LayerNorm` and a small MLP head. `forward` takes
the S2 stream and optionally the S1 stream; if the S1 arguments are left out,
that branch is skipped and replaced with zeros. Because an all-padding sequence
also pools to zero, feeding in an empty S1 tensor gives the same output as
leaving S1 out entirely - that's the trick that lets the model run against the
placeholder loader before real data exists. There's also a `modality_dropout`
option that randomly blanks the S1 branch during training so the model can't
end up completely dependent on it.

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

**`data/s1_loader.py`** - the Sentinel-1 scaffold. An "S1 source" is anything
with `get(parcel_id) -> (s1_x[T,3], s1_doy[T])`. Three are provided:
`PlaceholderS1Dataset` (all zeros, prints a warning - a fusion model on this is
identical to S2-only), `SyntheticS1Dataset` (deterministic fake backscatter,
seeded per parcel id, only for tests), and `FusionDataset`, which pairs a
day-of-year BreizhCrops dataset with an S1 source by parcel id.
`collate_fusion` pads the S2 and S1 streams separately and returns
`(s2_x, s2_doy, s1_x, s1_doy, y, ids)`. The `TODO(s1-data)` comments mark where
a real Earth Engine / Sentinel Hub export would go.

## Training script

**`models/deep-learning/train_temporal.py`** - trains `TemporalCropClassifier`.
It follows `train.py` closely (same checkpoint format, the `run_signature`
resume guard, cosine LR, AMP, the `--preload-device` GPU fast path) but works
with `(x, doy, y, ids)` batches. It only imports the plain helpers `set_seed`
and `class_weights` from `train.py`, not its training loop.

The flags I added on top of the usual ones:

| Flag | Default | What it does |
|---|---|---|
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

`--model` is `temporal` or `fusion`; `--run-name` sets the output sub-folder;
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

## Results

Evaluated once on the held-out `frh04` region (122,614 parcels), same split,
classes and seed as the main benchmark. Full per-class numbers and the
class-weighting discussion are in `results/sentinel-1-fusion/README.md`.

| Model | Accuracy | Balanced acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| LSTM (previous best) | 77.47% | **58.19%** | 55.40% | 77.50% |
| My temporal Transformer, class-weighted | 72.64% | 59.51% | 54.21% | 74.58% |
| **My temporal Transformer, `--no-class-weights`** | **79.17%** | 56.61% | **56.45%** | **79.13%** |

The default inverse-frequency class weights were pushing the model to
over-predict the tiny `orchards` class, which dragged everything down. Training
without them is the version I'd use: it beats the LSTM on accuracy, macro-F1 and
weighted-F1, and is only behind on balanced accuracy.

## What's left on the fusion part

The model and the data plumbing are done and tested. What still has to happen:

1. **Build the Sentinel-1 dataset** - a per-parcel VV/VH time series aligned to
   the frh01-frh04 parcels, exported from Earth Engine or Sentinel Hub and keyed
   by parcel id, then wired in as a real S1 source in place of
   `PlaceholderS1Dataset`. This is the main piece of work remaining.
2. **`train_fusion.py`** - essentially `train_temporal.py` but over
   `collate_fusion` batches, with a `--s2-init` flag so the S2 branch starts
   from the Plan-A checkpoint instead of from scratch.

Once the S1 dataset exists it's one training run and then
`evaluate_fusion.py --model fusion --test-region frh04`. If the S1 export isn't
ready by the deadline, the `--no-class-weights` S2 model above is the fallback
result and this stays documented as unfinished.
