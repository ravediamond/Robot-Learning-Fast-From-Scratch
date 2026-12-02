"""E29: linear Kalman filter (constant-velocity model) for a noisy position sensor.

Reported as quiz content (GDM robotics quiz: "filtering"). Budget: 25 min. numpy.
State x = [position, velocity]. Measurement z = position + noise.
"""
import numpy as np


class KalmanCV:
    """Process noise from a random acceleration with std accel_std:
    Q = accel_std^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]. R = meas_std^2."""

    def __init__(self, accel_std: float, meas_std: float, x0=(0.0, 0.0), P0=10.0):
        self.accel_std, self.R = accel_std, meas_std**2
        self.x = np.array(x0, float)
        self.P = np.eye(2) * P0

    def predict(self, dt: float) -> None:
        raise NotImplementedError("TODO")

    def update(self, z: float) -> None:
        """Joseph form for the covariance update (keeps P symmetric positive definite)."""
        raise NotImplementedError("TODO")
