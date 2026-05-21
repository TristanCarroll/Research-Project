"""Kalman filter for smoothing position estimates from BLE positioning models.

Implements a constant-velocity Kalman filter that takes noisy per-timestep
(x, y) position predictions and produces smoothed trajectory estimates.
The filter assumes the target moves with approximately constant velocity
between timesteps, with process noise accounting for acceleration.

State vector: [x, y, vx, vy]
Measurement vector: [x, y]
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class KalmanConfig:
    """Configuration for the position Kalman filter.

    Attributes:
        process_noise_std: Standard deviation of process noise (acceleration)
            in m/s². Higher values make the filter more responsive to
            measurements but less smooth. Lower values produce smoother
            trajectories but may lag behind sudden direction changes.
        measurement_noise_std: Standard deviation of measurement noise in
            meters. Should reflect the expected positioning error of the
            model being filtered.
        initial_velocity: Initial velocity assumption [vx, vy] in m/s.
            Defaults to [0, 0] (stationary start).
    """

    process_noise_std: float = 1.0
    measurement_noise_std: float = 3.0
    initial_velocity: Optional[List[float]] = None


def apply_kalman_filter(
    positions: np.ndarray,
    timestamps: np.ndarray,
    config: KalmanConfig = None,
) -> np.ndarray:
    """Apply a constant-velocity Kalman filter to a sequence of position estimates.

    Uses a linear Kalman filter with state [x, y, vx, vy] and measurement [x, y].
    The time step between measurements is computed from the timestamps, allowing
    for non-uniform sampling intervals.

    Handles NaN values in the input by performing prediction-only steps
    (no measurement update) for those timesteps.

    Args:
        positions: Array of shape (n, 2) with noisy (x, y) position estimates.
            May contain NaN values for timesteps where no prediction was available.
        timestamps: Array of shape (n,) with timestamps in seconds.
        config: Kalman filter configuration. Uses defaults if None.

    Returns:
        Array of shape (n, 2) with smoothed (x, y) position estimates.
    """
    if config is None:
        config = KalmanConfig()

    n = len(positions)
    if n == 0:
        return np.empty((0, 2))

    if n == 1:
        return positions.copy()

    # Initialize state: [x, y, vx, vy]
    # Find first valid measurement for initialization
    first_valid_idx = 0
    for i in range(n):
        if not np.isnan(positions[i, 0]):
            first_valid_idx = i
            break

    initial_pos = positions[first_valid_idx]
    if config.initial_velocity is not None:
        initial_vel = np.array(config.initial_velocity, dtype=np.float64)
    else:
        initial_vel = np.array([0.0, 0.0])

    # State vector: [x, y, vx, vy]
    x = np.array([initial_pos[0], initial_pos[1], initial_vel[0], initial_vel[1]])

    # State covariance — start with moderate uncertainty
    P = np.diag([1.0, 1.0, 5.0, 5.0])

    # Measurement matrix: we observe [x, y] from state [x, y, vx, vy]
    H = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])

    # Measurement noise covariance
    R = np.eye(2) * (config.measurement_noise_std ** 2)

    # Output array
    filtered = np.zeros((n, 2))

    # For timesteps before the first valid measurement, just copy NaN or initial
    for i in range(first_valid_idx):
        filtered[i] = initial_pos

    # Process from first valid index
    filtered[first_valid_idx] = initial_pos

    for i in range(first_valid_idx + 1, n):
        # Compute dt from timestamps
        dt = timestamps[i] - timestamps[i - 1]
        if dt <= 0:
            dt = 0.5  # fallback for zero/negative dt

        # State transition matrix (constant velocity model)
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        # Process noise covariance (discrete white noise acceleration model)
        q = config.process_noise_std ** 2
        Q = np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2],
        ]) * q

        # --- Predict ---
        x = F @ x
        P = F @ P @ F.T + Q

        # --- Update (if measurement is valid) ---
        z = positions[i]
        if not np.isnan(z[0]) and not np.isnan(z[1]):
            # Innovation
            y_innov = z - H @ x
            # Innovation covariance
            S = H @ P @ H.T + R
            # Kalman gain
            K = P @ H.T @ np.linalg.inv(S)
            # State update
            x = x + K @ y_innov
            # Covariance update (Joseph form for numerical stability)
            I_KH = np.eye(4) - K @ H
            P = I_KH @ P @ I_KH.T + K @ R @ K.T

        # Store filtered position
        filtered[i] = x[:2]

    return filtered


def calibrate_measurement_noise(
    predictions: np.ndarray,
    actual: np.ndarray,
) -> float:
    """Estimate measurement noise standard deviation from prediction errors.

    Computes the RMS error of predictions vs actual positions to use as
    the measurement noise parameter for the Kalman filter.

    Args:
        predictions: Array of shape (n, 2) with model predictions.
        actual: Array of shape (n, 2) with ground truth positions.

    Returns:
        Estimated measurement noise standard deviation in meters.
    """
    # Filter out NaN predictions
    valid_mask = ~np.isnan(predictions[:, 0])
    if not np.any(valid_mask):
        return 3.0  # default fallback

    valid_pred = predictions[valid_mask]
    valid_actual = actual[valid_mask]

    errors = np.sqrt(np.sum((valid_pred - valid_actual) ** 2, axis=1))
    return float(np.std(errors))
