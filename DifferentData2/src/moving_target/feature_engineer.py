"""Feature engineering module for the moving target positioning pipeline.

Transforms raw RSSI readings from static calibration (hst/) and trajectory
(trk/) data into feature vectors suitable for trilateration, XGBoost, and
LSTM models. Maintains a canonical sensor ordering for consistent 12-element
feature vectors.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import SENSOR_ORDER
from .data_parser import StaticPoint, Trajectory


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class StaticFeatureVector:
    """Feature vector for a static calibration point.

    Attributes:
        x: X-coordinate of the calibration position in meters.
        y: Y-coordinate of the calibration position in meters.
        features: Numpy array of shape (12,) containing mean RSSI per sensor
            in canonical SENSOR_ORDER. Missing sensors use -100.0 dBm.
    """

    x: float
    y: float
    features: np.ndarray  # shape: (12,)


@dataclass
class TimestepFeature:
    """Feature vector for a single aggregated timestep in a trajectory.

    Attributes:
        timestamp: Representative timestamp for this time window (latest in window).
        x_true: Ground truth x-coordinate at this timestep.
        y_true: Ground truth y-coordinate at this timestep.
        rssi_vector: Numpy array of shape (12,) containing one RSSI value per
            sensor in canonical SENSOR_ORDER. Missing sensors use -100.0 dBm.
    """

    timestamp: float
    x_true: float
    y_true: float
    rssi_vector: np.ndarray  # shape: (12,)


@dataclass
class SequenceFeature:
    """Sliding window of timestep features for LSTM input.

    Attributes:
        timestamps: Numpy array of shape (seq_len,) with timestamps for each
            timestep in the window.
        x_true: Ground truth x-coordinate of the LAST timestep in the window.
        y_true: Ground truth y-coordinate of the LAST timestep in the window.
        rssi_sequence: Numpy array of shape (seq_len, 12) containing the
            stacked RSSI vectors for the window.
    """

    timestamps: np.ndarray  # shape: (seq_len,)
    x_true: float
    y_true: float
    rssi_sequence: np.ndarray  # shape: (seq_len, 12)


# ---------------------------------------------------------------------------
# Static feature building (Task 3.1)
# ---------------------------------------------------------------------------


def build_static_features(
    static_data: Dict[Tuple[float, float], List[StaticPoint]],
    sensor_order: List[str] = SENSOR_ORDER,
    missing_rssi: float = -100.0,
) -> List[StaticFeatureVector]:
    """Aggregate RSSI readings per position into mean RSSI per sensor.

    For each unique (x, y) position, collects all RSSI readings from all
    sensor files at that position, groups them by sensor MAC address, computes
    the mean RSSI for each sensor, and produces a 12-element feature vector
    in canonical sensor order.

    Args:
        static_data: Dictionary mapping (x, y) position tuples to lists of
            StaticPoint objects (as returned by parse_hst_directory).
        sensor_order: Canonical list of sensor MAC addresses defining feature
            vector element ordering.
        missing_rssi: Default RSSI value for sensors with no readings at a
            given position. Defaults to -100.0 dBm.

    Returns:
        List of StaticFeatureVector objects, one per unique (x, y) position.
    """
    # Build a lookup from sensor MAC to its index in the feature vector
    sensor_index: Dict[str, int] = {
        mac: idx for idx, mac in enumerate(sensor_order)
    }
    n_sensors = len(sensor_order)

    results: List[StaticFeatureVector] = []

    for (x, y), points in static_data.items():
        # Collect all RSSI values per sensor MAC for this position
        rssi_by_sensor: Dict[str, List[int]] = {}

        for point in points:
            for reading in point.readings:
                mac = reading.sensor_mac
                if mac in sensor_index:
                    if mac not in rssi_by_sensor:
                        rssi_by_sensor[mac] = []
                    rssi_by_sensor[mac].append(reading.rssi)

        # Build the feature vector: mean RSSI per sensor, or missing_rssi
        features = np.full(n_sensors, missing_rssi, dtype=np.float64)
        for mac, rssi_values in rssi_by_sensor.items():
            idx = sensor_index[mac]
            features[idx] = np.mean(rssi_values)

        results.append(StaticFeatureVector(x=x, y=y, features=features))

    return results


# ---------------------------------------------------------------------------
# Timestep aggregation (Task 3.2)
# ---------------------------------------------------------------------------


def build_timestep_features(
    trajectory: Trajectory,
    sensor_order: List[str] = SENSOR_ORDER,
    time_window: float = 0.5,
    missing_rssi: float = -100.0,
) -> List[TimestepFeature]:
    """Aggregate trajectory readings into per-timestep feature vectors.

    Groups trajectory points into time windows of the specified duration.
    Within each window, takes the latest RSSI reading per sensor MAC to
    build a 12-element feature vector. The ground truth position is taken
    from the latest point in the window.

    Args:
        trajectory: A Trajectory object with time-ordered points.
        sensor_order: Canonical list of sensor MAC addresses defining feature
            vector element ordering.
        time_window: Duration of each time window in seconds. Defaults to 0.5s.
        missing_rssi: Default RSSI value for sensors with no readings in a
            window. Defaults to -100.0 dBm.

    Returns:
        List of TimestepFeature objects in chronological order (monotonically
        increasing timestamps).
    """
    if not trajectory.points:
        return []

    sensor_index: Dict[str, int] = {
        mac: idx for idx, mac in enumerate(sensor_order)
    }
    n_sensors = len(sensor_order)

    # Points are already sorted by timestamp (guaranteed by data_parser)
    points = trajectory.points

    results: List[TimestepFeature] = []

    # Determine window boundaries starting from the first point's timestamp
    window_start = points[0].timestamp
    window_end = window_start + time_window

    # Collect points for the current window
    current_window_points = []

    i = 0
    while i < len(points):
        point = points[i]

        if point.timestamp < window_end:
            # Point belongs to current window
            current_window_points.append(point)
            i += 1
        else:
            # Current window is complete — process it
            if current_window_points:
                feature = _aggregate_window(
                    current_window_points, sensor_index, n_sensors, missing_rssi
                )
                results.append(feature)

            # Advance to next window
            window_start = window_end
            window_end = window_start + time_window
            current_window_points = []
            # Don't increment i — re-check this point against the new window

    # Process the final window if it has points
    if current_window_points:
        feature = _aggregate_window(
            current_window_points, sensor_index, n_sensors, missing_rssi
        )
        results.append(feature)

    return results


def _aggregate_window(
    window_points: list,
    sensor_index: Dict[str, int],
    n_sensors: int,
    missing_rssi: float,
) -> TimestepFeature:
    """Aggregate points within a single time window into a TimestepFeature.

    Takes the latest reading per sensor MAC and uses the latest point's
    position as ground truth.

    Args:
        window_points: List of TrajectoryPoints within this time window,
            ordered by timestamp.
        sensor_index: Mapping from sensor MAC to feature vector index.
        n_sensors: Number of sensors (12).
        missing_rssi: Default value for missing sensors.

    Returns:
        A single TimestepFeature for this window.
    """
    # Build RSSI vector: take the latest reading per sensor
    # Since points are time-ordered, iterate in reverse to find latest per sensor
    rssi_vector = np.full(n_sensors, missing_rssi, dtype=np.float64)
    seen_sensors: set = set()

    for point in reversed(window_points):
        mac = point.sensor_mac
        if mac in sensor_index and mac not in seen_sensors:
            rssi_vector[sensor_index[mac]] = float(point.rssi)
            seen_sensors.add(mac)

    # Ground truth = position of the latest point in the window
    latest_point = window_points[-1]

    return TimestepFeature(
        timestamp=latest_point.timestamp,
        x_true=latest_point.x,
        y_true=latest_point.y,
        rssi_vector=rssi_vector,
    )


# ---------------------------------------------------------------------------
# Sliding window builder (Task 3.3)
# ---------------------------------------------------------------------------


def build_sequence_features(
    timestep_features: List[TimestepFeature],
    sequence_length: int = 10,
) -> List[SequenceFeature]:
    """Create sliding window sequences from timestep features for LSTM input.

    Each sequence contains `sequence_length` consecutive timestep RSSI vectors
    stacked into a (seq_len, 12) array. The target position is the ground truth
    of the last timestep in the window.

    Args:
        timestep_features: List of TimestepFeature objects in chronological order.
        sequence_length: Number of consecutive timesteps per window. Defaults to 10.

    Returns:
        List of SequenceFeature objects. Length is N - sequence_length + 1 where
        N is the number of input timestep features. Returns an empty list if
        N < sequence_length.
    """
    n = len(timestep_features)

    if n < sequence_length:
        return []

    results: List[SequenceFeature] = []

    for start_idx in range(n - sequence_length + 1):
        end_idx = start_idx + sequence_length
        window = timestep_features[start_idx:end_idx]

        # Stack RSSI vectors into (seq_len, 12) array
        rssi_sequence = np.stack(
            [ts.rssi_vector for ts in window], axis=0
        )

        # Collect timestamps
        timestamps = np.array(
            [ts.timestamp for ts in window], dtype=np.float64
        )

        # Target = last timestep's position
        last_ts = window[-1]

        results.append(
            SequenceFeature(
                timestamps=timestamps,
                x_true=last_ts.x_true,
                y_true=last_ts.y_true,
                rssi_sequence=rssi_sequence,
            )
        )

    return results
