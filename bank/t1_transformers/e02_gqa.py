"""E02: grouped-query attention (GQA), with multi-query attention (MQA) as the n_kv_heads=1 case.

Reported twist list (Mistral candidate tip): "MHA, GQA, MQA, Self/Cross attention, ...". Mistral models use GQA.
Budget: 20 min.

You may use torch.nn.functional.scaled_dot_product_attention here: the point is the head bookkeeping.
"""
import torch
import torch.nn.functional as F
from torch import nn


class GroupedQueryAttention(nn.Module):
    """Attributes: q_proj: Linear(d, n_heads*hd, bias=False), k_proj and v_proj: Linear(d, n_kv_heads*hd, bias=False),
    o_proj: Linear(n_heads*hd, d, bias=False). Query head h uses kv head h // (n_heads // n_kv_heads)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x, causal: bool = True):
        """x: (B, T, D) -> (B, T, D)."""
        # >>> SOLUTION
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, hd)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, T, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)  # (B, H, T, hd): head h -> kv head h // rep
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # (B, H, T, hd)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))
        # <<< SOLUTION


def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch, bytes_per_value=2) -> int:
    """Memory of the KV cache (keys AND values) for a whole model."""
    # >>> SOLUTION
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_value
    # <<< SOLUTION
