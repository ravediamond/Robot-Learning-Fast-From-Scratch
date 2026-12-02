import numpy as np

from e30_pid import PID, simulate_first_order


def test_p_only_has_steady_state_error_pi_does_not():
    ys = simulate_first_order(PID(2.0, 0.0, 0.0, 0.01), 1.0, tau=0.5, steps=2000)
    assert abs(ys[-1] - 2.0 / 3.0) < 1e-3  # kp / (1 + kp)
    ys = simulate_first_order(PID(2.0, 4.0, 0.0, 0.01), 1.0, tau=0.5, steps=3000)
    assert abs(ys[-1] - 1.0) < 1e-3


def test_no_derivative_kick():
    pid = PID(0.0, 0.0, 1.0, 0.1)
    pid.step(0.0, 0.0)
    assert pid.step(10.0, 0.0) == 0.0  # setpoint jumped, measurement did not
    assert np.isclose(pid.step(10.0, 1.0), -10.0)


def test_anti_windup():
    pid = PID(1.0, 10.0, 0.0, 0.01, u_min=-1.0, u_max=1.0)
    for _ in range(500):
        u = pid.step(100.0, 0.0)  # saturated for a long time
    assert u == 1.0 and pid.integral < 0.2  # without anti-windup it would be ~500
    for _ in range(3):
        u = pid.step(0.0, 0.5)  # setpoint drops: the output must react at once, not stay pinned at +1
    assert u < 0


def test_delay_causes_overshoot():
    fast = simulate_first_order(PID(4.0, 2.0, 0.0, 0.01), 1.0, tau=0.2, steps=800, delay=0)
    slow = simulate_first_order(PID(4.0, 2.0, 0.0, 0.01), 1.0, tau=0.2, steps=800, delay=15)
    assert max(slow) > max(fast) + 0.05
