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
    # >>> SOLUTION
    n = A.shape[0]
    swaps = []
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) < eps:
            raise SingularMatrixError(f"pivot {k}")
        if p != k:
            A[[k, p]] = A[[p, k]]
        swaps.append(p)
        piv = A[k, k]
        A[k, k] = 1.0
        A[k] /= piv
        for i in range(n):
            if i != k:
                f = A[i, k]
                A[i, k] = 0.0
                A[i] -= f * A[k]
    for k in reversed(range(n)):  # undo the row swaps as column swaps, in reverse order
        p = swaps[k]
        if p != k:
            A[:, [k, p]] = A[:, [p, k]]
    return A
    # <<< SOLUTION


def lstsq_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimise ||A x - b||, A: (m, n) with m >= n and full column rank. Use reduced QR and back-substitution
    (write the back-substitution loop yourself). Why not the normal equations: they square the condition number."""
    # >>> SOLUTION
    Q, R = np.linalg.qr(A)  # (m, n), (n, n)
    y = Q.T @ b
    n = R.shape[0]
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - R[i, i + 1 :] @ x[i + 1 :]) / R[i, i]
    return x
    # <<< SOLUTION
