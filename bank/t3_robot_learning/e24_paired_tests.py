"""E24: paired comparisons on the same starts: exact McNemar, bootstrap by episode (paired), Holm correction.

Inferred (research report: "A/B between checkpoints", "statistical stopping rules"). Budget: 25 min.
Paired design = both policies run from the same marked start i. a[i], b[i] in {0, 1}.
"""
import math

import numpy as np


def mcnemar_exact(a, b) -> float:
    """Discordant pairs: n10 (a won, b lost), n01 (a lost, b won). Exact two-sided p-value:
    min(1, 2 * P(X <= min(n10, n01))) with X ~ Binomial(n10 + n01, 0.5). No discordant pairs -> 1.0."""
    # >>> SOLUTION
    a, b = np.asarray(a), np.asarray(b)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
    # <<< SOLUTION


def paired_bootstrap_ci(a, b, n_boot: int = 5000, conf: float = 0.95, seed: int = 0):
    """Resample START indices (the same index for a and b), percentile CI of mean(b) - mean(a). The resampled unit is
    the episode (never the frame). Vectorised: no Python loop over n_boot."""
    # >>> SOLUTION
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    alpha = 1 - conf
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))
    # <<< SOLUTION


def holm(pvals, alpha: float = 0.05):
    """Holm-Bonferroni step-down. Returns a list of bools (reject?) in the input order."""
    # >>> SOLUTION
    order = np.argsort(pvals)
    m = len(pvals)
    reject = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject
    # <<< SOLUTION
