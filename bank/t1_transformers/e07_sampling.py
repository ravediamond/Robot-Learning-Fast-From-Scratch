"""E07: temperature, top-k and top-p (nucleus) sampling from logits.

Reported: part of the Mistral "basic inference loop"; standard follow-up to E06. Budget: 15 min.
Filtered-out logits become -inf. Work on (B, V) logits.
"""
import torch


def top_k_filter(logits, k: int):
    """Keep the k largest logits per row (ties at the threshold may all be kept)."""
    raise NotImplementedError("TODO")


def top_p_filter(logits, p: float):
    """Keep the smallest set of tokens (highest prob first) whose cumulative probability is >= p.
    The most likely token is always kept."""
    raise NotImplementedError("TODO")


def sample(logits, temperature: float = 1.0, top_k=None, top_p=None, generator=None):
    """Returns (B,) token ids. temperature == 0 means greedy (argmax). Temperature divides LOGITS,
    and is applied before the filters."""
    raise NotImplementedError("TODO")
