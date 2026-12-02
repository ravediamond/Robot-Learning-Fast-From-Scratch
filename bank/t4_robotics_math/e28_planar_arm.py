"""E28: planar N-link arm: forward kinematics, Jacobian, damped least-squares IK.

Reported as quiz content (GDM robotics quiz: kinematics); research report rank 12 ("forward kinematics of a
planar arm"). Budget: 30 min. numpy. Joint i angle is relative to link i-1.
"""
import numpy as np


def fk(q, lengths):
    """Returns (points (N+1, 2): base then each joint/end-effector position, phi: end-effector orientation)."""
    # >>> SOLUTION
    angles = np.cumsum(q)
    steps = np.stack([np.asarray(lengths) * np.cos(angles), np.asarray(lengths) * np.sin(angles)], 1)
    return np.vstack([[0.0, 0.0], np.cumsum(steps, 0)]), float(angles[-1])
    # <<< SOLUTION


def jacobian(q, lengths):
    """(2, N): d(end-effector xy) / dq, analytic (each joint sees the arm beyond it)."""
    # >>> SOLUTION
    pts, _ = fk(q, lengths)
    ee = pts[-1]
    J = np.zeros((2, len(q)))
    for i in range(len(q)):
        r = ee - pts[i]  # from joint i to the end effector
        J[:, i] = [-r[1], r[0]]  # z x r
    return J
    # <<< SOLUTION


def ik_dls(target, q0, lengths, damping: float = 0.05, iters: int = 300, tol: float = 1e-4, max_step: float = 0.2):
    """Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 e, e = target - ee, with e clamped to norm max_step
    per iteration (big errors near a singularity otherwise give huge, oscillating steps). Returns (q, converged)."""
    # >>> SOLUTION
    q = np.array(q0, float)
    for _ in range(iters):
        e = np.asarray(target) - fk(q, lengths)[0][-1]
        if np.linalg.norm(e) < tol:
            return q, True
        e = e * min(1.0, max_step / np.linalg.norm(e))
        J = jacobian(q, lengths)
        q = q + J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(2), e)
    return q, np.linalg.norm(np.asarray(target) - fk(q, lengths)[0][-1]) < tol
    # <<< SOLUTION
