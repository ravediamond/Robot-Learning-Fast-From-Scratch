"""E27: rigid transforms (SE(3), 4x4) and the pinhole camera.

Inferred (research report rank 12: "SE(3) composition, pinhole camera projection"; GDM teleop design involves
camera placement). Budget: 25 min. numpy.

Naming: T_a_b maps points expressed in frame b into frame a: p_a = T_a_b @ p_b.
"""
import numpy as np


def make_T(R, t):
    # >>> SOLUTION
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T
    # <<< SOLUTION


def invert_T(T):
    """Closed form (R^T, -R^T t), no np.linalg.inv."""
    # >>> SOLUTION
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)
    # <<< SOLUTION


def transform(T, pts):
    """pts: (N, 3) -> (N, 3)."""
    # >>> SOLUTION
    return pts @ T[:3, :3].T + T[:3, 3]
    # <<< SOLUTION


def project(pts_cam, K):
    """pts_cam: (N, 3) in the camera frame (z forward). Returns (uv (N, 2), in_front (N,) bool z > 0).
    uv for points behind the camera can be anything finite... use nan."""
    # >>> SOLUTION
    z = pts_cam[:, 2]
    in_front = z > 0
    uvw = pts_cam @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    uv[~in_front] = np.nan
    return uv, in_front
    # <<< SOLUTION


def backproject(uv, depth, K):
    """uv: (N, 2) pixels, depth: (N,) = z in the camera frame (NOT the distance to the camera). -> (N, 3)."""
    # >>> SOLUTION
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (uv[:, 0] - cx) / fx * depth
    y = (uv[:, 1] - cy) / fy * depth
    return np.stack([x, y, depth], 1)
    # <<< SOLUTION


def world_to_pixel(pts_world, T_world_cam, K):
    """T_world_cam is the camera pose in the world (camera -> world). Returns (uv, in_front)."""
    # >>> SOLUTION
    return project(transform(invert_T(T_world_cam), pts_world), K)
    # <<< SOLUTION
