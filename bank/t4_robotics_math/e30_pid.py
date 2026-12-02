"""E30: discrete PID with output limits, anti-windup and derivative on measurement; a delayed plant.

Reported as quiz content (GDM robotics quiz: "control"); Wandercraft runs robotics technicals. Budget: 25 min.
"""


class PID:
    """u = kp e + ki * integral(e) - kd * d(measurement)/dt, clamped to [u_min, u_max].
    Anti-windup (conditional integration): do not accumulate the integral on a step where the output saturates
    in the direction the error pushes. Derivative on measurement: no "kick" when the setpoint jumps.
    The first call has no previous measurement: derivative term 0."""

    def __init__(self, kp, ki, kd, dt, u_min=-float("inf"), u_max=float("inf")):
        self.kp, self.ki, self.kd, self.dt, self.u_min, self.u_max = kp, ki, kd, dt, u_min, u_max
        self.reset()

    def reset(self):
        # >>> SOLUTION
        self.integral = 0.0
        self.prev_meas = None
        # <<< SOLUTION

    def step(self, setpoint: float, meas: float) -> float:
        # >>> SOLUTION
        e = setpoint - meas
        d = 0.0 if self.prev_meas is None else -(meas - self.prev_meas) / self.dt
        self.prev_meas = meas
        trial_i = self.integral + e * self.dt
        u = self.kp * e + self.ki * trial_i + self.kd * d
        u_sat = min(max(u, self.u_min), self.u_max)
        saturating = (u > self.u_max and e > 0) or (u < self.u_min and e < 0)
        if not saturating:
            self.integral = trial_i
        return u_sat
        # <<< SOLUTION


def simulate_first_order(pid: PID, setpoint: float, tau: float, steps: int, delay: int = 0, y0: float = 0.0):
    """Plant: y' = (u_delayed - y) / tau, Euler with pid.dt. u_delayed = the command from `delay` steps ago
    (0 before any command exists). Returns the list of y after each step."""
    # >>> SOLUTION
    y, ys, history = y0, [], []
    for _ in range(steps):
        history.append(pid.step(setpoint, y))
        u = history[-1 - delay] if len(history) > delay else 0.0
        y = y + pid.dt * (u - y) / tau
        ys.append(y)
    return ys
    # <<< SOLUTION
