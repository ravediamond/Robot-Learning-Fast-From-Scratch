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
        raise NotImplementedError("TODO")

    def update(self, batch) -> None:
        raise NotImplementedError("TODO")

    @property
    def var(self):
        raise NotImplementedError("TODO")

    @property
    def std(self):
        return np.sqrt(self.var)
