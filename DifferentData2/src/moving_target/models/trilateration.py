"""Trilateration-based position estimation using RSSI measurements.

Implements two approaches:
1. Weighted centroid: inverse-distance-squared weighting of sensor positions
2. Least-squares: nonlinear optimization minimizing distance residuals

Both methods convert RSSI to distance using the log-distance path loss model
and exclude sensors reporting the missing RSSI sentinel value (-100.0 dBm).
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from ..feature_engineer import StaticFeatureVector, TimestepFeature

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration and result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TrilaterationConfig:
    """Configuration for trilateration positioning.

    Attributes:
        path_loss_exponent: Environment-dependent path loss exponent (n).
            Typical indoor values range from 2.0 to 4.0.
        rssi_at_1m: Reference RSSI measured at 1 meter distance in dBm.
            Typical BLE values range from -59 to -65 dBm.
        min_sensors: Minimum number of valid sensors required to compute
            a position estimate. Timesteps with fewer valid sensors are skipped.
        missing_rssi: Sentinel value indicating a sensor has no reading.
    """

    path_loss_exponent: float = 2.5
    rssi_at_1m: float = -60.0
    min_sensors: int = 3
    missing_rssi: float = -100.0


@dataclass
class TrilaterationResult:
    """Result from trilateration prediction over a trajectory.

    Attributes:
        predicted_positions: Array of shape (n_valid, 2) with estimated (x, y)
            positions for each valid timestep.
        actual_positions: Array of shape (n_valid, 2) with ground truth (x, y)
            positions corresponding to each prediction.
        skipped_count: Number of timesteps skipped due to insufficient valid
            sensors (fewer than min_sensors).
        valid_mask: Boolean array of shape (n_total,) indicating which
            timesteps produced valid predictions.
    """

    predicted_positions: np.ndarray  # shape: (n_valid, 2)
    actual_positions: np.ndarray  # shape: (n_valid, 2)
    skipped_count: int
    valid_mask: np.ndarray  # shape: (n_total,) boolean


# ---------------------------------------------------------------------------
# Core trilateration functions
# ---------------------------------------------------------------------------


def rssi_to_distance(
    rssi: float, rssi_at_1m: float = -60.0, path_loss_exponent: float = 2.5
) -> float:
    """Convert RSSI to estimated distance using log-distance path loss model.

    Uses the formula: d = 10^((rssi_at_1m - rssi) / (10 * n))

    Args:
        rssi: Measured RSSI value in dBm.
        rssi_at_1m: Reference RSSI at 1 meter distance in dBm.
        path_loss_exponent: Path loss exponent (n) for the environment.

    Returns:
        Estimated distance in meters. Always positive.
    """
    exponent = (rssi_at_1m - rssi) / (10.0 * path_loss_exponent)
    return 10.0 ** exponent


def weighted_centroid(
    sensor_positions: np.ndarray,
    distances: np.ndarray,
) -> np.ndarray:
    """Compute position as inverse-distance-squared weighted centroid.

    Each sensor position is weighted by 1/d_i^2, giving closer sensors
    (shorter estimated distance) more influence on the result.

    Args:
        sensor_positions: Array of shape (n_sensors, 2) with (x, y) positions
            of the sensors to include in the calculation.
        distances: Array of shape (n_sensors,) with estimated distances from
            each sensor to the target.

    Returns:
        Array of shape (2,) with the estimated (x, y) position.

    Raises:
        ValueError: If sensor_positions and distances have mismatched lengths,
            or if all distances are zero.
    """
    if len(sensor_positions) != len(distances):
        raise ValueError(
            f"sensor_positions length ({len(sensor_positions)}) must match "
            f"distances length ({len(distances)})"
        )

    # Compute inverse-square weights: weight_i = 1 / d_i^2
    # Clamp distances to a small minimum to avoid division by zero
    clamped_distances = np.maximum(distances, 1e-6)
    weights = 1.0 / (clamped_distances ** 2)

    # Weighted centroid: sum(w_i * pos_i) / sum(w_i)
    total_weight = np.sum(weights)
    position = np.sum(weights[:, np.newaxis] * sensor_positions, axis=0) / total_weight

    return position


# ---------------------------------------------------------------------------
# Prediction functions
# ---------------------------------------------------------------------------


def predict_weighted_centroid(
    timestep_features: List[TimestepFeature],
    sensor_positions: np.ndarray,
    config: TrilaterationConfig = None,
) -> TrilaterationResult:
    """Predict positions for all timesteps using weighted centroid trilateration.

    For each timestep, converts valid RSSI readings to distances, then computes
    the inverse-distance-squared weighted centroid of the corresponding sensor
    positions. Timesteps with fewer than min_sensors valid readings are skipped.

    Args:
        timestep_features: List of TimestepFeature objects with RSSI vectors.
        sensor_positions: Array of shape (12, 2) with (x, y) positions of each
            sensor in SENSOR_ORDER.
        config: Trilateration configuration. Uses defaults if None.

    Returns:
        TrilaterationResult with predicted and actual positions for valid
        timesteps, plus skip count and validity mask.
    """
    if config is None:
        config = TrilaterationConfig()

    n_timesteps = len(timestep_features)
    predicted = []
    actual = []
    valid_mask = np.zeros(n_timesteps, dtype=bool)

    for i, ts in enumerate(timestep_features):
        rssi_vector = ts.rssi_vector

        # Identify valid sensors (not missing)
        valid_indices = np.where(rssi_vector != config.missing_rssi)[0]

        if len(valid_indices) < config.min_sensors:
            continue

        # Convert RSSI to distances for valid sensors
        distances = np.array([
            rssi_to_distance(rssi_vector[j], config.rssi_at_1m, config.path_loss_exponent)
            for j in valid_indices
        ])

        # Get positions of valid sensors
        valid_positions = sensor_positions[valid_indices]

        # Compute weighted centroid
        position = weighted_centroid(valid_positions, distances)

        predicted.append(position)
        actual.append([ts.x_true, ts.y_true])
        valid_mask[i] = True

    skipped_count = n_timesteps - len(predicted)

    if len(predicted) == 0:
        return TrilaterationResult(
            predicted_positions=np.empty((0, 2)),
            actual_positions=np.empty((0, 2)),
            skipped_count=skipped_count,
            valid_mask=valid_mask,
        )

    return TrilaterationResult(
        predicted_positions=np.array(predicted),
        actual_positions=np.array(actual),
        skipped_count=skipped_count,
        valid_mask=valid_mask,
    )


def predict_least_squares(
    timestep_features: List[TimestepFeature],
    sensor_positions: np.ndarray,
    room_center: np.ndarray = None,
    config: TrilaterationConfig = None,
) -> TrilaterationResult:
    """Predict positions using nonlinear least-squares trilateration.

    For each timestep, minimizes the sum of squared differences between
    geometric distances (from estimated position to sensors) and RSSI-derived
    distances. Uses the room center as the initial guess for the solver.

    Falls back to weighted centroid for a timestep if the solver fails to
    converge.

    Args:
        timestep_features: List of TimestepFeature objects with RSSI vectors.
        sensor_positions: Array of shape (12, 2) with (x, y) positions of each
            sensor in SENSOR_ORDER.
        room_center: Array of shape (2,) with (x, y) room center coordinates
            used as initial guess. If None, computed as mean of sensor positions.
        config: Trilateration configuration. Uses defaults if None.

    Returns:
        TrilaterationResult with predicted and actual positions for valid
        timesteps, plus skip count and validity mask.
    """
    if config is None:
        config = TrilaterationConfig()

    if room_center is None:
        room_center = np.mean(sensor_positions, axis=0)

    n_timesteps = len(timestep_features)
    predicted = []
    actual = []
    valid_mask = np.zeros(n_timesteps, dtype=bool)

    for i, ts in enumerate(timestep_features):
        rssi_vector = ts.rssi_vector

        # Identify valid sensors (not missing)
        valid_indices = np.where(rssi_vector != config.missing_rssi)[0]

        if len(valid_indices) < config.min_sensors:
            continue

        # Convert RSSI to distances for valid sensors
        target_distances = np.array([
            rssi_to_distance(rssi_vector[j], config.rssi_at_1m, config.path_loss_exponent)
            for j in valid_indices
        ])

        # Get positions of valid sensors
        valid_positions = sensor_positions[valid_indices]

        # Define residual function for least_squares
        def residuals(pos):
            """Difference between geometric distance and RSSI-derived distance."""
            geometric_distances = np.sqrt(
                np.sum((valid_positions - pos) ** 2, axis=1)
            )
            return geometric_distances - target_distances

        # Run least-squares optimization
        result = least_squares(
            residuals,
            x0=room_center,
            method="lm",
        )

        if result.success:
            position = result.x
        else:
            # Fall back to weighted centroid on convergence failure
            position = weighted_centroid(valid_positions, target_distances)

        predicted.append(position)
        actual.append([ts.x_true, ts.y_true])
        valid_mask[i] = True

    skipped_count = n_timesteps - len(predicted)

    if len(predicted) == 0:
        return TrilaterationResult(
            predicted_positions=np.empty((0, 2)),
            actual_positions=np.empty((0, 2)),
            skipped_count=skipped_count,
            valid_mask=valid_mask,
        )

    return TrilaterationResult(
        predicted_positions=np.array(predicted),
        actual_positions=np.array(actual),
        skipped_count=skipped_count,
        valid_mask=valid_mask,
    )


# ---------------------------------------------------------------------------
# Path loss calibration
# ---------------------------------------------------------------------------


def calibrate_path_loss(
    static_features: List[StaticFeatureVector],
    sensor_positions: np.ndarray,
    sensor_order: List[str],
    missing_rssi: float = -100.0,
) -> Tuple[float, float]:
    """Calibrate path loss parameters using static calibration data.

    Uses the known positions of calibration points and sensor positions to
    find the optimal path_loss_exponent and rssi_at_1m that minimize the
    mean positioning error across all calibration points.

    Args:
        static_features: List of StaticFeatureVector from hst/ data with
            known (x, y) positions and mean RSSI per sensor.
        sensor_positions: Array of shape (12, 2) with sensor (x, y) positions
            in SENSOR_ORDER.
        sensor_order: List of sensor MAC addresses in canonical order.
        missing_rssi: Sentinel value for missing sensors.

    Returns:
        Tuple of (optimal_path_loss_exponent, optimal_rssi_at_1m).
    """
    from ..config import SENSOR_ORDER as _SENSOR_ORDER

    # Collect (true_distance, rssi) pairs from all calibration points
    distance_rssi_pairs: List[Tuple[float, float]] = []

    for sf in static_features:
        true_pos = np.array([sf.x, sf.y])
        for sensor_idx, mac in enumerate(sensor_order):
            rssi = sf.features[sensor_idx]
            if rssi == missing_rssi:
                continue
            sensor_pos = sensor_positions[sensor_idx]
            true_distance = np.sqrt(np.sum((true_pos - sensor_pos) ** 2))
            if true_distance > 0.1:  # skip if too close (unreliable)
                distance_rssi_pairs.append((true_distance, rssi))

    if len(distance_rssi_pairs) < 10:
        logger.warning(
            "Insufficient data for path loss calibration (%d pairs). "
            "Using defaults.",
            len(distance_rssi_pairs),
        )
        return 2.5, -60.0

    distances = np.array([p[0] for p in distance_rssi_pairs])
    rssi_values = np.array([p[1] for p in distance_rssi_pairs])

    # Fit the log-distance model: RSSI = RSSI_1m - 10 * n * log10(d)
    # Rearranged: RSSI = RSSI_1m - 10*n*log10(d)
    # This is a linear regression: RSSI = a + b * log10(d)
    # where a = RSSI_1m, b = -10*n
    log_distances = np.log10(distances)

    # Least squares fit
    A = np.column_stack([np.ones_like(log_distances), log_distances])
    result = np.linalg.lstsq(A, rssi_values, rcond=None)
    coeffs = result[0]

    rssi_at_1m = float(coeffs[0])
    path_loss_exponent = float(-coeffs[1] / 10.0)

    # Clamp to reasonable ranges
    rssi_at_1m = np.clip(rssi_at_1m, -80.0, -40.0)
    path_loss_exponent = np.clip(path_loss_exponent, 1.5, 5.0)

    logger.info(
        "Calibrated path loss: n=%.3f, RSSI_1m=%.1f dBm (from %d pairs)",
        path_loss_exponent,
        rssi_at_1m,
        len(distance_rssi_pairs),
    )

    return path_loss_exponent, rssi_at_1m
