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
    raise NotImplementedError("TODO")


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two independent policies (different starts): k1/n1 vs k2/n2. Condition on the total successes;
    p-value = sum of hypergeometric probabilities of all tables at most as likely as the observed one
    (use a relative tolerance of 1e-7 for 'as likely')."""
    raise NotImplementedError("TODO")


def trials_needed(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-policy trials to detect p1 vs p2 with a two-sided two-proportion z-test (normal approximation):
    n = (z_{1-a/2} sqrt(2 pbar (1 - pbar)) + z_{power} sqrt(p1 q1 + p2 q2))^2 / (p1 - p2)^2, rounded up."""
    raise NotImplementedError("TODO")
