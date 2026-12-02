"""E20: ACT pieces: the CVAE loss (reparameterisation, KL to a standard normal, masked L1 + beta KL) and temporal
ensembling at inference.

Inferred (ACT is the most common LeRobot baseline; "ELBO" and "VAE" are fundamentals-quiz staples; research report
rank 14: chunking with temporal ensembling). Budget: 30 min.

CVAE part: logvar = log(sigma^2) everywhere.

Ensembling part: at every control step t the policy predicts a full chunk (chunk, A) whose row 0 is for step t, row 1
for t+1, etc. The executed action at step t is the weighted average of every stored prediction made for step t, with
weight w_i = exp(-k * i) where i = 0 is the OLDEST prediction (ACT convention: older predictions weigh more when
k > 0). Predictions for steps already executed must be dropped (memory stays O(chunk)).
"""
import math
from collections import deque

import torch


class TemporalEnsembler:
    def __init__(self, chunk: int, k: float = 0.01):
        self.chunk, self.k = chunk, k
        self.reset()

    def reset(self) -> None:
        # >>> SOLUTION
        self.t = 0
        self.buf = deque()  # (step the chunk was predicted at, chunk tensor)
        # <<< SOLUTION

    def step(self, chunk_pred) -> torch.Tensor:
        """chunk_pred: (chunk, A), predicted at the current step. Returns the action (A,) to execute now,
        then advances the internal clock by one."""
        # >>> SOLUTION
        self.buf.append((self.t, chunk_pred))
        while self.buf and self.buf[0][0] <= self.t - self.chunk:  # chunk no longer covers step t
            self.buf.popleft()
        preds = torch.stack([c[self.t - s] for s, c in self.buf])  # oldest first, (n, A)
        w = torch.tensor([math.exp(-self.k * i) for i in range(len(preds))], dtype=preds.dtype)
        self.t += 1
        return (w[:, None] * preds).sum(0) / w.sum()
        # <<< SOLUTION

def reparameterize(mu, logvar, generator=None):
    """z = mu + sigma * eps, eps ~ N(0, I). Gradients must flow to mu and logvar."""
    # >>> SOLUTION
    eps = torch.randn(mu.shape, generator=generator, dtype=mu.dtype)
    return mu + torch.exp(0.5 * logvar) * eps
    # <<< SOLUTION


def kl_standard_normal(mu, logvar):
    """KL(N(mu, sigma^2) || N(0, I)), summed over the latent dim, mean over the batch. mu, logvar: (B, Z)."""
    # >>> SOLUTION
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)).mean()
    # <<< SOLUTION


def act_loss(pred, target, pad, mu, logvar, beta: float = 10.0):
    """Masked L1 over non-padded chunk steps (mean over kept elements) + beta * KL. pad: (B, chunk) True = padded.
    Returns (total, l1, kl)."""
    # >>> SOLUTION
    keep = (~pad).unsqueeze(-1).float()
    l1 = ((pred - target).abs() * keep).sum() / (keep.sum() * pred.shape[-1]).clamp(min=1)
    kl = kl_standard_normal(mu, logvar)
    return l1 + beta * kl, l1, kl
    # <<< SOLUTION
