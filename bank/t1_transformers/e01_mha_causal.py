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
    # >>> SOLUTION
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()
    # <<< SOLUTION


def scaled_dot_product(q, k, v, mask=None):
    """q: (B, H, Tq, Dh), k, v: (B, H, Tk, Dh), mask: broadcastable to (B, H, Tq, Tk), True = keep.

    Returns (out (B, H, Tq, Dh), attn (B, H, Tq, Tk)).
    A query row whose keys are ALL masked must give zeros (out and attn), never NaN.
    """
    # >>> SOLUTION
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, H, Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    attn = torch.nan_to_num(attn, nan=0.0)  # fully masked rows: softmax of all -inf = NaN
    return attn @ v, attn
    # <<< SOLUTION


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
        # >>> SOLUTION
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)  # 3 x (B, T, D)
        # (B, T, D) -> (B, T, H, Dh) -> (B, H, T, Dh): split channels, never time
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        mask = None
        if causal:
            mask = causal_mask(T, x.device)[None, None]  # (1, 1, T, T)
        if key_padding_mask is not None:
            pad = key_padding_mask[:, None, None, :]  # (B, 1, 1, T)
            mask = pad if mask is None else mask & pad
        out, _ = scaled_dot_product(q, k, v, mask)  # (B, H, T, Dh)
        out = out.transpose(1, 2).reshape(B, T, D)  # (B, T, D)
        return self.proj(out)
        # <<< SOLUTION
