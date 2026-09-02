# Crop Classification Transformer

## Architecture Overview

This module implements an **encoder-only Transformer** for classifying satellite time-series data into crop types.

### Key Design Decisions

| Property | Choice | Rationale |
|---|---|---|
| Attention type | Bidirectional (full self-attention) | Every time step can attend to every other step, suitable for classification where the full context is available at inference time |
| Positional encoding | Learned embedding | Handles irregular temporal sampling better than fixed sinusoidal encodings |
| Layer normalisation | Pre-LN (applied before each sub-layer) | More stable training gradient flow |
| Sequence pooling | Masked mean pooling | Correctly averages only valid (non-padded) time steps for variable-length series |

### Module Graph

```
x [B, T, num_bands]
        │
   Linear proj  ──► [B, T, n_embed]
        │
   + PositionalEncoding [T, n_embed]
        │
   ┌─── TransformerBlock × num_layers ───┐
   │  LayerNorm → MultiHeadAttention     │
   │  LayerNorm → FeedForward            │
   └─────────────────────────────────────┘
        │
   LayerNorm (final)
        │
   Masked Mean Pooling  ──► [B, n_embed]
        │
   Linear head  ──► logits [B, num_classes]
```

### Masked Mean Pooling

For a batch where different samples have different valid lengths, the forward pass accepts a float mask of shape `[B, T]` (1 = valid, 0 = padded). The pooling step computes:

```
pooled = (x * mask_expanded).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
```

This ensures padded positions contribute zero weight to the class representation.

---

## Instantiation

```python
from model import CropClassifier

model = CropClassifier(
    num_bands=13,       # Sentinel-2 spectral bands (BreizhCrops)
    num_classes=9,      # crop categories in BreizhCrops benchmark
    max_seq_len=71,     # maximum time-series length in dataset
    n_embed=128,        # model dimension
    num_heads=4,        # attention heads (must divide n_embed)
    num_layers=3,       # stacked transformer blocks
    dropout=0.1,
)
```

### Parameter Notes

- `n_embed` must be divisible by `num_heads`.
- `max_seq_len` sets the size of the learnable position embedding table; sequences longer than this value will raise an index error.
- Pass `mask=None` to use standard mean pooling when all sequences in a batch are the same length.

---

## Quick Test

**1. Create and activate a virtual environment** (first time only):

```bash
cd /root/rospin-project-13        # go to the project root
python3 -m venv .venv             # create the venv
source .venv/bin/activate         # activate it
pip install -r requirements.txt   # install all dependencies
```

**2. Run the shape verification test:**

```bash
cd models/deep-learning
python3 utils.py
```

Expected output:
```
Input shape  : torch.Size([8, 32, 10])
Mask shape   : torch.Size([8, 32])
Output shape : torch.Size([8, 7])
All shape assertions passed.
```

---

## File Structure

```
models/deep-learning/
├── checkpoints/          # saved model weights
├── model/
│   ├── __init__.py       # exports CropClassifier
│   ├── attention.py      # Head, MultiHeadAttention
│   ├── classifier.py     # CropClassifier (top-level model)
│   ├── positional_encoding.py
│   └── transformer_block.py
├── train.py              # training loop, checkpointing, resume support
└── utils.py              # shape-verification test — run this to confirm setup
```
