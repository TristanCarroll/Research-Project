"""Feature engineering module for BLE fingerprinting RSSI data.

Transforms parsed RSSI records into feature vectors suitable for
XGBoost model training and prediction. Computes per-beacon-channel
mean RSSI values and constructs ordered feature vectors based on
the selected antenna configuration.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import AntennaConfig, VALID_CHANNELS, get_beacons_for_config
from .data_parser import RSSIRecord, ReferencePointData


@dataclass
class FeatureVector:
    """A feature vector for a single reference point.

    Attributes:
        x: X-coordinate of the reference point in meters.
        y: Y-coordinate of the reference point in meters.
        features: Numpy array of mean RSSI values, ordered by beacon
            ascending then channel ascending. Shape: (n_features,)
            where n_features is 12 for monopole/FS-LWA or 24 for combined.
    """

    x: int
    y: int
    features: np.ndarray


def get_feature_names(antenna_config: AntennaConfig) -> List[str]:
    """Return ordered list of feature names for the given antenna configuration.

    Feature names follow the pattern '{beacon_id}_ch{channel}', ordered by
    beacon identifier ascending (P1-P8 or subset) then channel ascending
    (37, 38, 39).

    Args:
        antenna_config: The antenna system configuration.

    Returns:
        Ordered list of feature name strings.
        Length is 12 for MONOPOLE/FS_LWA, 24 for COMBINED.

    Examples:
        >>> get_feature_names(AntennaConfig.FS_LWA)
        ['P1_ch37', 'P1_ch38', 'P1_ch39', 'P2_ch37', ..., 'P4_ch39']
    """
    beacons = get_beacons_for_config(antenna_config)
    return [
        f"{beacon}_ch{channel}"
        for beacon in beacons
        for channel in VALID_CHANNELS
    ]


def compute_beacon_channel_mean(
    records: List[RSSIRecord],
    beacon_id: str,
    channel: int,
) -> Optional[float]:
    """Compute the arithmetic mean RSSI for a specific beacon-channel pair.

    Filters the provided records to those matching the given beacon_id and
    channel, then computes the arithmetic mean rounded to 2 decimal places.

    Args:
        records: List of RSSI records to filter and aggregate.
        beacon_id: The beacon identifier to filter by (e.g., 'P1').
        channel: The BLE advertising channel to filter by (37, 38, or 39).

    Returns:
        The arithmetic mean RSSI rounded to 2 decimal places, or None if
        no matching records exist for the given beacon-channel pair.
    """
    matching_rssi = [
        record.rssi
        for record in records
        if record.beacon_id == beacon_id and record.channel == channel
    ]

    if not matching_rssi:
        return None

    mean_value = sum(matching_rssi) / len(matching_rssi)
    return round(mean_value, 2)


def engineer_features(
    point_data: ReferencePointData,
    antenna_config: AntennaConfig,
    missing_default: float = -100.0,
) -> FeatureVector:
    """Transform RSSI records into a feature vector for the given antenna config.

    Computes the mean RSSI for each beacon-channel combination defined by the
    antenna configuration. Missing beacon-channel pairs (those with no readings)
    are imputed with the specified default value.

    The feature vector is ordered by beacon identifier ascending, then by
    channel ascending (37, 38, 39).

    Args:
        point_data: Parsed RSSI records for a single reference point.
        antenna_config: The antenna system configuration determining which
            beacons to include.
        missing_default: Default RSSI value (in dBm) to use when a
            beacon-channel pair has no readings. Must be in range
            [-120, 0]. Defaults to -100.0.

    Returns:
        A FeatureVector containing the reference point coordinates and
        the computed feature array. Feature vector length is 12 for
        MONOPOLE/FS_LWA or 24 for COMBINED.
    """
    beacons = get_beacons_for_config(antenna_config)
    features: List[float] = []

    for beacon in beacons:
        for channel in VALID_CHANNELS:
            mean_rssi = compute_beacon_channel_mean(
                point_data.records, beacon, channel
            )
            if mean_rssi is not None:
                features.append(mean_rssi)
            else:
                features.append(missing_default)

    return FeatureVector(
        x=point_data.x,
        y=point_data.y,
        features=np.array(features, dtype=np.float64),
    )
