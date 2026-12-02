"""E13: invert a matrix in place (Gauss-Jordan with partial pivoting) and solve least squares.

Reported: Skild AI CoderPad ("debug and optimize ... inverting a matrix in place", then complexity).
Budget: 35 min. No np.linalg.inv / solve / lstsq / pinv. np.linalg.qr is allowed for lstsq.
"""
import numpy as np


class SingularMatrixError(ValueError):
    pass


def invert_inplace(A: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """A: (n, n) float array. Overwrites A with its inverse and returns it. Extra memory: O(n) at most
    (no augmented [A | I] matrix). Raise SingularMatrixError if a pivot is below eps in absolute value.
    Complexity to state out loud: O(n^3) time, O(n) extra space."""
    raise NotImplementedError("TODO")


def lstsq_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimise ||A x - b||, A: (m, n) with m >= n and full column rank. Use reduced QR and back-substitution
    (write the back-substitution loop yourself). Why not the normal equations: they square the condition number."""
    raise NotImplementedError("TODO")
