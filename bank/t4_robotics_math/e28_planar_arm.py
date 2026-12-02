"""E28: planar N-link arm: forward kinematics, Jacobian, damped least-squares IK.

Reported as quiz content (GDM robotics quiz: kinematics); research report rank 12 ("forward kinematics of a
planar arm"). Budget: 30 min. numpy. Joint i angle is relative to link i-1.
"""
import numpy as np


def fk(q, lengths):
    """Returns (points (N+1, 2): base then each joint/end-effector position, phi: end-effector orientation)."""
    raise NotImplementedError("TODO")


def jacobian(q, lengths):
    """(2, N): d(end-effector xy) / dq, analytic (each joint sees the arm beyond it)."""
    raise NotImplementedError("TODO")


def ik_dls(target, q0, lengths, damping: float = 0.05, iters: int = 300, tol: float = 1e-4, max_step: float = 0.2):
    """Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 e, e = target - ee, with e clamped to norm max_step
    per iteration (big errors near a singularity otherwise give huge, oscillating steps). Returns (q, converged)."""
    raise NotImplementedError("TODO")
