from math import sqrt

import torch
import torch.nn as nn


class FullAttention(nn.Module):
    def __init__(self, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        _, _, _, head_dim = queries.shape
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attention = self.dropout(torch.softmax(scores / sqrt(head_dim), dim=-1))
        output = torch.einsum("bhls,bshd->blhd", attention, values)
        return output.contiguous(), attention if self.output_attention else None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        d_head = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_head * n_heads)
        self.key_projection = nn.Linear(d_model, d_head * n_heads)
        self.value_projection = nn.Linear(d_model, d_head * n_heads)
        self.out_projection = nn.Linear(d_head * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        batch, query_len, _ = queries.shape
        key_len = keys.shape[1]
        queries = self.query_projection(queries).view(batch, query_len, self.n_heads, -1)
        keys = self.key_projection(keys).view(batch, key_len, self.n_heads, -1)
        values = self.value_projection(values).view(batch, key_len, self.n_heads, -1)
        output, attention = self.inner_attention(queries, keys, values)
        return self.out_projection(output.view(batch, query_len, -1)), attention
