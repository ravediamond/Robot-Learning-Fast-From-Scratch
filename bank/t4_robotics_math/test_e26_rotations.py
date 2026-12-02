import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from e26_rotations import matrix_to_quat, quat_mul, quat_rotate, quat_to_matrix, rot6d_to_matrix, slerp


def _rand(n, seed=0):
    xyzw = Rotation.random(n, random_state=seed).as_quat()
    return torch.tensor(np.concatenate([xyzw[:, 3:], xyzw[:, :3]], 1), dtype=torch.float64)


def _to_scipy(q):
    q = q.numpy()
    return Rotation.from_quat(np.concatenate([q[:, 1:], q[:, :1]], 1))


def test_mul_matches_composition():
    q, r = _rand(20, 0), _rand(20, 1)
    expected = (_to_scipy(q) * _to_scipy(r)).as_matrix()
    assert np.allclose(quat_to_matrix(quat_mul(q, r)).numpy(), expected, atol=1e-10)


def test_rotate_and_matrix():
    q = _rand(10, 2)
    v = torch.randn(10, 3, dtype=torch.float64)
    expected = _to_scipy(q).apply(v.numpy())
    assert np.allclose(quat_rotate(q, v).numpy(), expected, atol=1e-10)
    assert np.allclose(quat_to_matrix(q).numpy(), _to_scipy(q).as_matrix(), atol=1e-10)


def test_matrix_to_quat_roundtrip_including_180():
    q = _rand(50, 3)
    q = torch.where(q[:, :1] < 0, -q, q)
    flips = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    q = torch.cat([q, flips])
    back = matrix_to_quat(quat_to_matrix(q))
    assert torch.allclose(quat_to_matrix(back), quat_to_matrix(q), atol=1e-10)
    assert (back[:, 0] >= 0).all()


def test_slerp_matches_scipy():
    q0, q1 = _rand(1, 4), _rand(1, 5)
    s = Slerp([0, 1], Rotation.concatenate([_to_scipy(q0), _to_scipy(q1)]))
    for t in (0.0, 0.3, 0.5, 1.0):
        ours = quat_to_matrix(slerp(q0, q1, t))[0].numpy()
        assert np.allclose(ours, s([t]).as_matrix()[0], atol=1e-8)


def test_slerp_shortest_path():
    q0 = torch.tensor([[1.0, 0, 0, 0]], dtype=torch.float64)
    q1 = -_rand(1, 6)  # same rotation as _rand, opposite sign
    mid = slerp(q0, q1, 0.5)
    assert torch.allclose(quat_to_matrix(slerp(q0, -q1, 0.5)), quat_to_matrix(mid), atol=1e-10)


def test_rot6d():
    R = rot6d_to_matrix(torch.randn(8, 6, dtype=torch.float64))
    eye = torch.eye(3, dtype=torch.float64).expand(8, 3, 3)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R), torch.ones(8, dtype=torch.float64), atol=1e-10)
    Rt = quat_to_matrix(_rand(4, 7))
    d6 = torch.cat([Rt[..., 0], Rt[..., 1]], -1)
    assert torch.allclose(rot6d_to_matrix(d6), Rt, atol=1e-10)
