"""Attention with a free sequence length, for ONNX export.

``torch.nn.MultiheadAttention`` writes the traced length into the reshapes of an exported
graph. :class:`FreeLengthAttention` computes the same self-attention with the same weights,
and takes each length from the input.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class FreeLengthAttention(torch.nn.Module):
    """Replaces a ``MultiheadAttention`` (``batch_first=False``, no mask, evaluation only)."""

    def __init__(self, attention: torch.nn.MultiheadAttention):
        super().__init__()
        self.heads = attention.num_heads
        self.head_dim = attention.embed_dim // attention.num_heads
        self.in_proj_weight = attention.in_proj_weight
        self.in_proj_bias = attention.in_proj_bias
        self.out_proj = attention.out_proj

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        """``[L, N, E]`` inputs that are one tensor; returns ``(output, None)``."""
        projected = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = (t.reshape(query.shape[0], -1, self.head_dim).transpose(0, 1)
                   for t in projected.chunk(3, dim=-1))
        weights = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(self.head_dim), dim=-1)
        context = (weights @ v).transpose(0, 1)
        context = context.reshape(query.shape[0], query.shape[1], query.shape[2])
        return self.out_proj(context), None
