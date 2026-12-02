import numpy as np

from e29_kalman import KalmanCV


def test_single_step_values():
    kf = KalmanCV(accel_std=1.0, meas_std=1.0, P0=1.0)
    kf.predict(1.0)
    assert np.allclose(kf.P, [[2.25, 1.5], [1.5, 2.0]])
    kf.update(2.0)
    K = np.array([2.25, 1.5]) / 3.25
    assert np.allclose(kf.x, K * 2.0)


def test_tracks_better_than_raw_measurements():
    rng = np.random.default_rng(0)
    dt, n = 0.1, 300
    true_pos = 1.0 + 2.0 * dt * np.arange(n)
    z = true_pos + rng.normal(0, 0.5, n)
    kf = KalmanCV(accel_std=0.1, meas_std=0.5)
    est = []
    for k in range(n):
        if k:
            kf.predict(dt)
        kf.update(z[k])
        est.append(kf.x.copy())
    est = np.array(est)
    raw_err = np.sqrt(np.mean((z[100:] - true_pos[100:]) ** 2))
    kf_err = np.sqrt(np.mean((est[100:, 0] - true_pos[100:]) ** 2))
    assert kf_err < 0.5 * raw_err
    assert abs(est[-1, 1] - 2.0) < 0.2
    assert np.allclose(kf.P, kf.P.T) and np.all(np.linalg.eigvalsh(kf.P) > 0)


def test_predict_only_grows_uncertainty():
    kf = KalmanCV(1.0, 1.0)
    tr = np.trace(kf.P)
    kf.predict(0.5)
    assert np.trace(kf.P) > tr
