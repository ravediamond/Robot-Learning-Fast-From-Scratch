"""E27: rigid transforms (SE(3), 4x4) and the pinhole camera.

Inferred (research report rank 12: "SE(3) composition, pinhole camera projection"; GDM teleop design involves
camera placement). Budget: 25 min. numpy.

Naming: T_a_b maps points expressed in frame b into frame a: p_a = T_a_b @ p_b.
"""
import numpy as np


def make_T(R, t):
    raise NotImplementedError("TODO")


def invert_T(T):
    """Closed form (R^T, -R^T t), no np.linalg.inv."""
    raise NotImplementedError("TODO")


def transform(T, pts):
    """pts: (N, 3) -> (N, 3)."""
    raise NotImplementedError("TODO")


def project(pts_cam, K):
    """pts_cam: (N, 3) in the camera frame (z forward). Returns (uv (N, 2), in_front (N,) bool z > 0).
    uv for points behind the camera can be anything finite... use nan."""
    raise NotImplementedError("TODO")


def backproject(uv, depth, K):
    """uv: (N, 2) pixels, depth: (N,) = z in the camera frame (NOT the distance to the camera). -> (N, 3)."""
    raise NotImplementedError("TODO")


def world_to_pixel(pts_world, T_world_cam, K):
    """T_world_cam is the camera pose in the world (camera -> world). Returns (uv, in_front)."""
    raise NotImplementedError("TODO")
