import ast
import inspect

import numpy as np

import e12_timestamp_sync
from e12_timestamp_sync import align_nearest, intersect_all, merge_intervals


def test_align_basic():
    ref = np.array([0.0, 0.033, 0.066, 0.1, 0.5])
    cam = np.array([0.001, 0.034, 0.07, 0.2])
    assert align_nearest(ref, cam, tol=0.01).tolist() == [0, 1, 2, -1, -1]


def test_align_edges_and_ties():
    cam = np.array([1.0, 2.0])
    assert align_nearest([0.95, 1.5, 2.04], cam, tol=0.5).tolist() == [0, 0, 1]


def test_align_matches_bruteforce():
    rng = np.random.default_rng(0)
    ref = np.sort(rng.uniform(0, 10, 500))
    cam = np.sort(rng.uniform(0, 10, 300))
    got = align_nearest(ref, cam, 0.02)
    for r, g in zip(ref, got):
        d = np.abs(cam - r)
        k = int(np.argmin(d))
        assert g == (k if d[k] <= 0.02 else -1)


def test_vectorised():
    tree = ast.parse(inspect.getsource(e12_timestamp_sync.align_nearest))
    assert any(isinstance(n, ast.Attribute) and n.attr == "searchsorted" for n in ast.walk(tree))
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))


def test_merge():
    assert merge_intervals([(5, 6), (1, 3), (2, 4), (4, 4.5)]) == [(1, 4.5), (5, 6)]
    assert merge_intervals([]) == []


def test_intersect():
    a = [(0, 10)]
    b = [(1, 3), (5, 8)]
    c = [(2, 6), (7, 7)]
    assert intersect_all([a, b, c]) == [(2, 3), (5, 6)]
