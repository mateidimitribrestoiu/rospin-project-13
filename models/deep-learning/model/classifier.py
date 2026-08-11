import torch
import torch.nn as nn
from model.positional_encoding import PositionalEncoding
from model.transformer_block import TransformerBlock


class CropClassifier(nn.Module):
    def __init__(self, num_bands, num_classes, max_seq_len, n_embed, num_heads, num_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_bands, n_embed)
        self.pos_enc = PositionalEncoding(max_seq_len, n_embed)
        self.blocks = nn.ModuleList([TransformerBlock(n_embed, num_heads, dropout) for _ in range(num_layers)])
        self.ln_final = nn.LayerNorm(n_embed)
        self.head = nn.Linear(n_embed, num_classes)

    def forward(self, x, mask=None):
        x = self.input_proj(x) + self.pos_enc(x)
        attn_mask = mask.unsqueeze(1).unsqueeze(2) if mask is not None else None
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.ln_final(x)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        else:
            x = x.mean(dim=1)
        logits = self.head(x)
        return logits
