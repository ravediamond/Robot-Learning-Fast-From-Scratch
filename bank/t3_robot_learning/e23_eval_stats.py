"""E23: statistics for real-robot evaluation: Wilson interval, Fisher's exact test, trials needed.
(Bootstrap by episode is in E24.)

Inferred, but your strongest differentiator (research report rank 11; PI JD: "evaluation frameworks").
Budget: 30 min. Use math / numpy; scipy.stats only for norm.ppf.
"""
import math

import numpy as np
from scipy.stats import norm


def wilson_interval(k: int, n: int, conf: float = 0.95):
    """Wilson score interval for k successes out of n. Returns (low, high)."""
    # >>> SOLUTION
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)
    # <<< SOLUTION


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two independent policies (different starts): k1/n1 vs k2/n2. Condition on the total successes;
    p-value = sum of hypergeometric probabilities of all tables at most as likely as the observed one
    (use a relative tolerance of 1e-7 for 'as likely')."""
    # >>> SOLUTION
    K, N = k1 + k2, n1 + n2
    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, K - x) / math.comb(N, K)
    obs = pmf(k1)
    lo, hi = max(0, K - n2), min(K, n1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= obs * (1 + 1e-7)))
    # <<< SOLUTION


def trials_needed(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-policy trials to detect p1 vs p2 with a two-sided two-proportion z-test (normal approximation):
    n = (z_{1-a/2} sqrt(2 pbar (1 - pbar)) + z_{power} sqrt(p1 q1 + p2 q2))^2 / (p1 - p2)^2, rounded up."""
    # >>> SOLUTION
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)
    # <<< SOLUTION
