import numpy as np

from e28_planar_arm import fk, ik_dls, jacobian

L = [1.0, 0.8, 0.5]


def test_fk_simple():
    pts, phi = fk([0.0, 0.0, 0.0], L)
    assert np.allclose(pts[-1], [2.3, 0]) and phi == 0
    pts, phi = fk([np.pi / 2, -np.pi / 2, 0.0], L)
    assert np.allclose(pts[1], [0, 1]) and np.allclose(pts[-1], [1.3, 1.0]) and np.isclose(phi, 0)
    assert pts.shape == (4, 2)


def test_jacobian_finite_differences():
    q = np.array([0.3, -0.7, 1.1])
    J = jacobian(q, L)
    eps = 1e-6
    num = np.zeros((2, 3))
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        num[:, i] = (fk(q + d, L)[0][-1] - fk(q - d, L)[0][-1]) / (2 * eps)
    assert np.allclose(J, num, atol=1e-6)


def test_ik_reaches_and_handles_unreachable():
    target = np.array([1.2, 0.9])
    q, ok = ik_dls(target, [0.1, 0.1, 0.1], L)
    assert ok and np.allclose(fk(q, L)[0][-1], target, atol=1e-4)
    q, ok = ik_dls(np.array([5.0, 0.0]), [0.1, 0.1, 0.1], L, damping=0.5)  # heavier damping near the singularity
    assert not ok and np.isfinite(q).all()
    assert np.linalg.norm(fk(q, L)[0][-1] - [2.3, 0.0]) < 0.05  # stretched toward it, no blow-up
