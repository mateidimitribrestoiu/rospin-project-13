import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, max_seq_len, n_embed):
        super().__init__()
        self.position_embedding_table = nn.Embedding(max_seq_len, n_embed)

    def forward(self, x):
        B, T, C = x.shape
        positions = torch.arange(0, T, device=x.device)
        return self.position_embedding_table(positions)