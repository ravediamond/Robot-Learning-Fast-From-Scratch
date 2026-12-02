"""E11: paired comparisons on the same starts: exact McNemar, bootstrap by episode (paired), Holm correction.

Inferred (research report: "A/B between checkpoints", "statistical stopping rules"). Budget: 25 min.
Paired design = both policies run from the same marked start i. a[i], b[i] in {0, 1}.
"""
import math

import numpy as np


def mcnemar_exact(a, b) -> float:
    """Discordant pairs: n10 (a won, b lost), n01 (a lost, b won). Exact two-sided p-value:
    min(1, 2 * P(X <= min(n10, n01))) with X ~ Binomial(n10 + n01, 0.5). No discordant pairs -> 1.0."""
    raise NotImplementedError("TODO")


def paired_bootstrap_ci(a, b, n_boot: int = 5000, conf: float = 0.95, seed: int = 0):
    """Resample START indices (the same index for a and b), percentile CI of mean(b) - mean(a). The resampled unit is
    the episode (never the frame). Vectorised: no Python loop over n_boot."""
    raise NotImplementedError("TODO")


def holm(pvals, alpha: float = 0.05):
    """Holm-Bonferroni step-down. Returns a list of bools (reject?) in the input order."""
    raise NotImplementedError("TODO")
