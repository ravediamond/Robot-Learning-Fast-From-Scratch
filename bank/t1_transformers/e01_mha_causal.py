"""E01: multi-head self-attention from scratch, batched, causal mask + padding mask.

Reported: Mistral (verbatim, two reports: "Implement Multi Headed Self Attention, from scratch
(batched etc) + Causal Mask"). Budget: 25 min.

Rules: no nn.MultiheadAttention, no F.scaled_dot_product_attention. nn.Linear is fine.

Mask convention everywhere in this repo: bool, True = this position may be attended to.
"""
import math

import torch
from torch import nn


def causal_mask(T: int, device=None) -> torch.Tensor:
    """(T, T) bool, True on and below the diagonal (query i may see keys 0..i)."""
    raise NotImplementedError("TODO")


def scaled_dot_product(q, k, v, mask=None):
    """q: (B, H, Tq, Dh), k, v: (B, H, Tk, Dh), mask: broadcastable to (B, H, Tq, Tk), True = keep.

    Returns (out (B, H, Tq, Dh), attn (B, H, Tq, Tk)).
    A query row whose keys are ALL masked must give zeros (out and attn), never NaN.
    """
    raise NotImplementedError("TODO")


class MultiHeadSelfAttention(nn.Module):
    """Attributes (tests copy weights through them):
    qkv: nn.Linear(d_model, 3 * d_model), output split in the order q, k, v.
    proj: nn.Linear(d_model, d_model).
    """

    def __init__(self, d_model: int, n_heads: int, bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, causal: bool = True, key_padding_mask=None):
        """x: (B, T, D). key_padding_mask: (B, T) bool, True = real token. Returns (B, T, D)."""
        raise NotImplementedError("TODO")
