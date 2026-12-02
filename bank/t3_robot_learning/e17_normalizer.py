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
    raise NotImplementedError("TODO")


class Normalizer(nn.Module):
    """mode "mean_std": (x - mean) / (std + eps). mode "min_max": map [min, max] to [-1, 1], a constant feature
    maps to 0. Statistics are BUFFERS (saved in state_dict, moved by .to(), not trained). fit() on train data only."""

    def __init__(self, dim: int, mode: str = "mean_std", eps: float = 1e-8):
        super().__init__()
        assert mode in ("mean_std", "min_max")
        self.mode, self.eps = mode, eps
        raise NotImplementedError("TODO")

    @torch.no_grad()
    def fit(self, x):
        """x: (N, dim)."""
        raise NotImplementedError("TODO")

    def normalize(self, x):
        raise NotImplementedError("TODO")

    def unnormalize(self, y):
        raise NotImplementedError("TODO")
