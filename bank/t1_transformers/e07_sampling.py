"""E07: temperature, top-k and top-p (nucleus) sampling from logits.

Reported: part of the Mistral "basic inference loop"; standard follow-up to E06. Budget: 15 min.
Filtered-out logits become -inf. Work on (B, V) logits.
"""
import torch


def top_k_filter(logits, k: int):
    """Keep the k largest logits per row (ties at the threshold may all be kept)."""
    # >>> SOLUTION
    kth = logits.topk(k, dim=-1).values[..., -1:]  # (B, 1)
    return logits.masked_fill(logits < kth, float("-inf"))
    # <<< SOLUTION


def top_p_filter(logits, p: float):
    """Keep the smallest set of tokens (highest prob first) whose cumulative probability is >= p.
    The most likely token is always kept."""
    # >>> SOLUTION
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    cum = sorted_logits.softmax(-1).cumsum(-1)
    remove = cum - sorted_logits.softmax(-1) >= p  # mass BEFORE this token already reaches p
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    # <<< SOLUTION


def sample(logits, temperature: float = 1.0, top_k=None, top_p=None, generator=None):
    """Returns (B,) token ids. temperature == 0 means greedy (argmax). Temperature divides LOGITS,
    and is applied before the filters."""
    # >>> SOLUTION
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1)
    # <<< SOLUTION
