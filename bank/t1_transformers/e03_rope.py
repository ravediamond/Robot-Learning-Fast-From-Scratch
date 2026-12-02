"""E03: rotary position embeddings (RoPE), "rotate-half" convention (LLaMA / Mistral / HF).

Reported in the twist list "Positional Embeddings (rotary, learnt, static)" (Mistral). Budget: 20 min.

Convention: head_dim = 2m. Channel i (i < m) is paired with channel i + m. Pair i rotates by angle
pos * theta_i with theta_i = base ** (-2i / head_dim).
"""
import torch


def rope_cache(max_T: int, head_dim: int, base: float = 10000.0):
    """Returns cos, sin, each (max_T, head_dim // 2)."""
    raise NotImplementedError("TODO")


def apply_rope(x, cos, sin, offset: int = 0):
    """x: (B, H, T, head_dim). Rotates position t of x by the angle of absolute position offset + t.
    offset is what a KV-cached decode step passes (the number of tokens already in the cache)."""
    raise NotImplementedError("TODO")
