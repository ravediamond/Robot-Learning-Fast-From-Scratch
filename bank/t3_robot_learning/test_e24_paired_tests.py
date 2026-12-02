import ast
import inspect

import numpy as np
from scipy.stats import binomtest

import e24_paired_tests
from e24_paired_tests import holm, mcnemar_exact, paired_bootstrap_ci


def test_mcnemar_matches_binomtest():
    a = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0])
    b = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1])
    n10, n01 = 1, 7
    ref = binomtest(n10, n10 + n01, 0.5).pvalue
    assert abs(mcnemar_exact(a, b) - ref) < 1e-12
    assert mcnemar_exact(a, a) == 1.0


def test_paired_bootstrap_narrower_than_unpaired_when_correlated():
    rng = np.random.default_rng(0)
    easy = rng.random(60) < 0.5  # start difficulty drives both policies
    a = (easy | (rng.random(60) < 0.1)).astype(int)
    b = (easy | (rng.random(60) < 0.3)).astype(int)
    lo, hi = paired_bootstrap_ci(a, b, 4000)
    d = (b - a).mean()
    assert lo <= d <= hi
    ua = a[rng.integers(0, 60, (4000, 60))].mean(1)
    ub = b[rng.integers(0, 60, (4000, 60))].mean(1)
    uw = np.quantile(ub - ua, 0.975) - np.quantile(ub - ua, 0.025)
    assert hi - lo < uw


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.005]) == [True, False, False, True]
    assert holm([0.001, 0.012, 0.02]) == [True, True, True]
    assert holm([0.2, 0.001]) == [False, True]


def test_bootstrap_vectorised():
    tree = ast.parse(inspect.getsource(e24_paired_tests.paired_bootstrap_ci))
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
