import numpy as np
from scipy.spatial.transform import Rotation

from e27_se3_camera import backproject, invert_T, make_T, project, transform, world_to_pixel

K = np.array([[500.0, 0, 320], [0, 510.0, 240], [0, 0, 1]])


def test_invert_and_compose():
    R = Rotation.random(random_state=0).as_matrix()
    T = make_T(R, np.array([0.1, -0.2, 0.3]))
    assert np.allclose(invert_T(T) @ T, np.eye(4))
    pts = np.random.default_rng(0).normal(size=(5, 3))
    T2 = make_T(Rotation.random(random_state=1).as_matrix(), np.array([1.0, 0, 0]))
    assert np.allclose(transform(T @ T2, pts), transform(T, transform(T2, pts)))


def test_project_backproject_roundtrip():
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-1, 1, (20, 2)), rng.uniform(0.5, 3, 20)]
    uv, front = project(pts, K)
    assert front.all()
    assert np.allclose(backproject(uv, pts[:, 2], K), pts)
    assert np.allclose(project(np.array([[0.0, 0.0, 2.0]]), K)[0], [[320, 240]])


def test_behind_camera():
    uv, front = project(np.array([[0.0, 0.0, -1.0], [0.1, 0.0, 1.0]]), K)
    assert front.tolist() == [False, True] and np.isnan(uv[0]).all()


def test_world_to_pixel():
    # camera 2 m above the origin looking straight down: camera z = world -z, camera x = world x
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    T_world_cam = make_T(R, np.array([0.0, 0.0, 2.0]))
    uv, front = world_to_pixel(np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]), T_world_cam, K)
    assert front.all()
    assert np.allclose(uv[0], [320, 240]) and np.allclose(uv[1], [320 + 500 * 0.1, 240])
