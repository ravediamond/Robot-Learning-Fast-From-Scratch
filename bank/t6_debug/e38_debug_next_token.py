"""E38 (debug): next-token training pieces with 4 planted one-line bugs.

Reported: Mistral loops are transformer-heavy; "fix the broken script" with attention bugs is the classic.
Budget: 20 min. Fix each line and add `# BUG: ...`.
"""
import math

import torch


def make_batch(tokens):
    """tokens: (B, T+1) -> inputs (B, T), targets (B, T): predict token t+1 from tokens <= t."""
    x = tokens[:, :-1]
    y = tokens[:, 1:]  #@bug y = tokens[:, :-1]
    return x, y


def causal_attention(q, k, v):
    """q, k, v: (B, H, T, hd) -> (B, H, T, hd)."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  #@bug scores = q @ k.transpose(-2, -1) / q.shape[-1]
    mask = torch.ones(T, T, dtype=torch.bool).tril()  #@bug mask = torch.ones(T, T, dtype=torch.bool).tril(diagonal=-1)
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1) @ v  #@bug return scores.softmax(dim=-2) @ v
