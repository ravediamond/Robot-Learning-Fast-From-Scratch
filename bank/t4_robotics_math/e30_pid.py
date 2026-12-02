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
        raise NotImplementedError("TODO")

    def step(self, setpoint: float, meas: float) -> float:
        raise NotImplementedError("TODO")


def simulate_first_order(pid: PID, setpoint: float, tau: float, steps: int, delay: int = 0, y0: float = 0.0):
    """Plant: y' = (u_delayed - y) / tau, Euler with pid.dt. u_delayed = the command from `delay` steps ago
    (0 before any command exists). Returns the list of y after each step."""
    raise NotImplementedError("TODO")
