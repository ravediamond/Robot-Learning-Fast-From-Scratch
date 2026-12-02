import numpy as np
from scipy.stats import binomtest, fisher_exact

from e10_eval_stats import fisher_exact_two_sided, trials_needed, wilson_interval


def test_wilson_matches_scipy():
    for k, n in [(0, 10), (3, 10), (9, 10), (10, 10), (45, 50), (17, 20)]:
        ref = binomtest(k, n).proportion_ci(0.95, method="wilson")
        lo, hi = wilson_interval(k, n)
        assert abs(lo - ref.low) < 1e-6 and abs(hi - ref.high) < 1e-6


def test_wilson_story():
    lo, hi = wilson_interval(9, 10)
    assert lo < 0.6  # "9/10" is compatible with a 60% policy


def test_fisher_matches_scipy():
    for k1, n1, k2, n2 in [(3, 10, 9, 10), (5, 20, 5, 20), (0, 15, 6, 15), (18, 20, 12, 20), (1, 3, 2, 30)]:
        ref = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue
        assert abs(fisher_exact_two_sided(k1, n1, k2, n2) - ref) < 1e-9


def test_trials_needed():
    assert trials_needed(0.5, 0.8) == 39
    assert trials_needed(0.5, 0.6) > 350
