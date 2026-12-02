"""E17: episode-level split and a normaliser module whose statistics travel with the checkpoint.

Inferred (research report ranks 8 and 10): "unnormalized actions" and "leaking" are the planted bugs reported
for ML-debugging rounds; LeRobot policies store stats as buffers. Budget: 20 min.
"""
import numpy as np
import torch
from torch import nn


def split_by_episode(episode_index, val_frac: float, seed: int = 0):
    """Returns (train_mask, val_mask) bool arrays over frames. Whole episodes go to one side. The number of val
    episodes is max(1, round(val_frac * n_episodes)); which ones: a seeded permutation of the unique ids."""
    # >>> SOLUTION
    ep = np.asarray(episode_index)
    ids = np.unique(ep)
    n_val = max(1, round(val_frac * len(ids)))
    val_ids = np.random.default_rng(seed).permutation(ids)[:n_val]
    val = np.isin(ep, val_ids)
    return ~val, val
    # <<< SOLUTION


class Normalizer(nn.Module):
    """mode "mean_std": (x - mean) / (std + eps). mode "min_max": map [min, max] to [-1, 1], a constant feature
    maps to 0. Statistics are BUFFERS (saved in state_dict, moved by .to(), not trained). fit() on train data only."""

    def __init__(self, dim: int, mode: str = "mean_std", eps: float = 1e-8):
        super().__init__()
        assert mode in ("mean_std", "min_max")
        self.mode, self.eps = mode, eps
        # >>> SOLUTION
        self.register_buffer("a", torch.zeros(dim))  # mean or min
        self.register_buffer("b", torch.ones(dim))  # std or max
        # <<< SOLUTION

    @torch.no_grad()
    def fit(self, x):
        """x: (N, dim)."""
        # >>> SOLUTION
        x = torch.as_tensor(x, dtype=torch.float32)
        if self.mode == "mean_std":
            self.a.copy_(x.mean(0))
            self.b.copy_(x.std(0, unbiased=False))
        else:
            self.a.copy_(x.min(0).values)
            self.b.copy_(x.max(0).values)
        return self
        # <<< SOLUTION

    def normalize(self, x):
        # >>> SOLUTION
        if self.mode == "mean_std":
            return (x - self.a) / (self.b + self.eps)
        rng = self.b - self.a
        safe = torch.where(rng > self.eps, rng, torch.ones_like(rng))
        out = 2 * (x - self.a) / safe - 1
        return torch.where(rng > self.eps, out, torch.zeros_like(out))
        # <<< SOLUTION

    def unnormalize(self, y):
        # >>> SOLUTION
        if self.mode == "mean_std":
            return y * (self.b + self.eps) + self.a
        return (y + 1) / 2 * (self.b - self.a) + self.a
        # <<< SOLUTION
