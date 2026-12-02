"""E03: cross-entropy from scratch: stable log-softmax, ignore_index, label smoothing.

Reported: standard LLM-fundamentals content (Mistral quiz); token-level losses in every VLA. Budget: 15 min.
No F.cross_entropy, no F.log_softmax, no torch.logsumexp: write the max trick yourself.
Must match F.cross_entropy(logits, targets, ignore_index=..., label_smoothing=...) with reduction="mean".
"""
import torch


def log_softmax(x, dim: int = -1):
    # >>> SOLUTION
    m = x.max(dim, keepdim=True).values
    shifted = x - m
    return shifted - shifted.exp().sum(dim, keepdim=True).log()
    # <<< SOLUTION


def cross_entropy(logits, targets, ignore_index: int = -100, label_smoothing: float = 0.0):
    """logits: (N, C) or (B, T, C); targets: (N,) or (B, T) long.
    Smoothed target distribution: (1 - eps) on the true class + eps / C on every class.
    Mean over non-ignored positions."""
    # >>> SOLUTION
    C = logits.shape[-1]
    logp = log_softmax(logits.reshape(-1, C), -1)  # (N, C)
    t = targets.reshape(-1)
    keep = t != ignore_index
    logp, t = logp[keep], t[keep]
    nll = -logp.gather(1, t[:, None]).squeeze(1)  # (n,)
    smooth = -logp.mean(-1)  # cross-entropy against the uniform distribution
    loss = (1 - label_smoothing) * nll + label_smoothing * smooth
    return loss.mean()
    # <<< SOLUTION
