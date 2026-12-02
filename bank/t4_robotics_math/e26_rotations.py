"""E26: rotations: quaternions (w, x, y, z), matrix conversions, slerp, the 6D representation.

Reported as quiz content (GDM robotics quiz: kinematics); recommended "verbally and in code" by the research
report (rank 12). Budget: 35 min. Batched torch, last dim = 4 for quaternions. Unit quaternions assumed.
"""
import torch


def quat_mul(q, r):
    """Hamilton product q * r (apply r first, then q)."""
    # >>> SOLUTION
    w1, x1, y1, z1 = q.unbind(-1)
    w2, x2, y2, z2 = r.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)
    # <<< SOLUTION


def quat_rotate(q, v):
    """Rotate vectors v (..., 3) by q (..., 4): q * (0, v) * conj(q)."""
    # >>> SOLUTION
    conj = q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)
    p = torch.cat([torch.zeros_like(v[..., :1]), v], -1)
    return quat_mul(quat_mul(q, p), conj)[..., 1:]
    # <<< SOLUTION


def quat_to_matrix(q):
    """(..., 4) -> (..., 3, 3)."""
    # >>> SOLUTION
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).view(*q.shape[:-1], 3, 3)
    # <<< SOLUTION


def matrix_to_quat(R):
    """(..., 3, 3) -> (..., 4) with w >= 0. Robust for every rotation (including 180 degrees): pick the largest
    of (trace, R00, R11, R22) branch (Shepperd's method)."""
    # >>> SOLUTION
    batch = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    out = torch.empty(R.shape[0], 4, dtype=R.dtype)
    for i, m in enumerate(R):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        k = int(torch.argmax(torch.stack([tr, m[0, 0], m[1, 1], m[2, 2]])))
        if k == 0:
            s = torch.sqrt(1 + tr) * 2
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif k == 1:
            s = torch.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif k == 2:
            s = torch.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = torch.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        q = torch.stack(q)
        out[i] = q if q[0] >= 0 else -q
    return out.view(*batch, 4)
    # <<< SOLUTION


def slerp(q0, q1, t: float):
    """Shortest-path spherical interpolation. If the dot product is negative, flip q1. Near-parallel (dot > 0.9995):
    normalised lerp."""
    # >>> SOLUTION
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    s = torch.sin(theta)
    slerped = (torch.sin((1 - t) * theta) * q0 + torch.sin(t * theta) * q1) / s.clamp(min=1e-12)
    lerped = (1 - t) * q0 + t * q1
    lerped = lerped / lerped.norm(dim=-1, keepdim=True)
    return torch.where(dot > 0.9995, lerped, slerped)
    # <<< SOLUTION


def rot6d_to_matrix(d6):
    """Zhou et al. 2019: d6 = two 3-vectors (..., 6) -> Gram-Schmidt -> columns b1, b2, b3 = b1 x b2.
    Returns (..., 3, 3) with b1, b2, b3 as COLUMNS. Why networks use it: continuous, unlike quaternions/Euler."""
    # >>> SOLUTION
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = a2 / a2.norm(dim=-1, keepdim=True)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)
    # <<< SOLUTION
