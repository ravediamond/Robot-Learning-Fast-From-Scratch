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
        # >>> SOLUTION
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.accel_std**2 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        # <<< SOLUTION

    def update(self, z: float) -> None:
        """Joseph form for the covariance update (keeps P symmetric positive definite)."""
        # >>> SOLUTION
        H = np.array([[1.0, 0.0]])
        y = z - (H @ self.x)[0]
        S = (H @ self.P @ H.T)[0, 0] + self.R
        K = (self.P @ H.T / S)[:, 0]  # (2,)
        self.x = self.x + K * y
        I_KH = np.eye(2) - np.outer(K, H[0])
        self.P = I_KH @ self.P @ I_KH.T + self.R * np.outer(K, K)
        # <<< SOLUTION
