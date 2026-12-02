"""E14: streaming mean/variance in one pass (Welford / Chan merge), stable with a huge offset.

Reported family: "numerical coding on tensors" (GDM "mathy" rounds). Streaming stats are what LeRobot-style
normalisation needs over a dataset that does not fit in memory. (The log-sum-exp stability trick is in E08.)
Budget: 15 min. numpy only.
"""
import numpy as np


class RunningStats:
    """Per-feature mean and population variance over batches of shape (N, D), one pass, never storing the data.
    update() merges a whole batch with Chan's parallel formula (no Python loop over rows)."""

    def __init__(self, dim: int):
        # >>> SOLUTION
        self.n = 0
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)  # sum of squared deviations from the mean
        # <<< SOLUTION

    def update(self, batch) -> None:
        # >>> SOLUTION
        batch = np.asarray(batch, float)
        nb = batch.shape[0]
        if nb == 0:
            return
        mb = batch.mean(0)
        m2b = ((batch - mb) ** 2).sum(0)
        n = self.n + nb
        delta = mb - self.mean
        self.mean = self.mean + delta * nb / n
        self.m2 = self.m2 + m2b + delta**2 * self.n * nb / n
        self.n = n
        # <<< SOLUTION

    @property
    def var(self):
        # >>> SOLUTION
        return self.m2 / max(self.n, 1)
        # <<< SOLUTION

    @property
    def std(self):
        return np.sqrt(self.var)
