"""Configuration constants and dataclasses for the BLE fingerprinting pipeline."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List


class AntennaConfig(Enum):
    """Antenna system configuration for BLE beacon selection."""

    MONOPOLE = "monopole"  # P5, P6, P7, P8
    FS_LWA = "fs_lwa"  # P1, P2, P3, P4
    COMBINED = "combined"  # P1-P8


@dataclass
class HyperParams:
    """XGBoost hyperparameters with sensible defaults."""

    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8


@dataclass
class PipelineConfig:
    """Pipeline configuration for data paths and processing parameters."""

    data_dir: Path
    output_dir: Path
    model_dir: Path
    hyperparams: HyperParams = field(default_factory=HyperParams)
    missing_rssi_default: float = -100.0
    plot_dpi: int = 150


# Valid beacon identifiers (P1 through P8)
VALID_BEACONS: List[str] = [f"P{i}" for i in range(1, 9)]

# Valid BLE advertising channels
VALID_CHANNELS: List[int] = [37, 38, 39]

# Beacons for the monopole antenna system
MONOPOLE_BEACONS: List[str] = ["P5", "P6", "P7", "P8"]

# Beacons for the FS-LWA (Frequency-Scanned Leaky Wave Antenna) system
FS_LWA_BEACONS: List[str] = ["P1", "P2", "P3", "P4"]

# Test days (days after calibration)
TEST_DAYS: List[int] = [1, 8, 15, 22, 29, 51, 86, 94]

# Test days that include "with furniture" variants
FURNITURE_DAYS: List[int] = [15, 22, 29, 51, 94]


def get_beacons_for_config(antenna_config: AntennaConfig) -> List[str]:
    """Return the list of beacon identifiers for a given antenna configuration.

    Args:
        antenna_config: The antenna system configuration to get beacons for.

    Returns:
        Ordered list of beacon identifiers for the specified configuration.
    """
    if antenna_config == AntennaConfig.MONOPOLE:
        return MONOPOLE_BEACONS
    elif antenna_config == AntennaConfig.FS_LWA:
        return FS_LWA_BEACONS
    elif antenna_config == AntennaConfig.COMBINED:
        return VALID_BEACONS
    else:
        raise ValueError(f"Unknown antenna configuration: {antenna_config}")
