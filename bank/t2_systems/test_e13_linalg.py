import ast
import inspect

import numpy as np
import pytest

import e13_linalg
from e13_linalg import SingularMatrixError, invert_inplace, lstsq_qr


def test_inverse_random():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 20):
        A = rng.normal(size=(n, n))
        orig = A.copy()
        out = invert_inplace(A)
        assert out is A
        assert np.allclose(orig @ A, np.eye(n), atol=1e-8)


def test_needs_pivoting():
    A = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, -3.0, 8.0]])
    orig = A.copy()
    invert_inplace(A)
    assert np.allclose(orig @ A, np.eye(3), atol=1e-10)


def test_singular():
    with pytest.raises(SingularMatrixError):
        invert_inplace(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_no_numpy_shortcuts():
    tree = ast.parse(inspect.getsource(e13_linalg))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"inv", "solve", "lstsq", "pinv"}


def test_lstsq():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(50, 4))
    x_true = np.array([1.0, -2.0, 0.5, 3.0])
    b = A @ x_true + 0.01 * rng.normal(size=50)
    x = lstsq_qr(A, b)
    ref = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(x, ref, atol=1e-10)
