"""Shared test fixtures for BLE Fingerprinting tests."""

import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest


# --- Sample RSSI Records ---


@pytest.fixture
def sample_rssi_lines() -> List[str]:
    """Sample valid semicolon-delimited RSSI data lines."""
    return [
        "01700578241618;P8;37;-32",
        "01700578241620;P3;37;-38",
        "01700578241625;P7;37;-40",
        "01700578241625;P6;37;-37",
        "01700578241628;P5;37;-34",
        "01700578241629;P1;37;-50",
        "01700578241629;P4;37;-34",
        "01700578241629;P2;37;-34",
    ]


@pytest.fixture
def sample_malformed_lines() -> List[str]:
    """Sample malformed RSSI data lines that should be skipped."""
    return [
        "01700578241618;P8;37",           # Only 3 fields
        "01700578241618;P9;37;-32",       # Invalid beacon P9
        "01700578241618;P1;40;-32",       # Invalid channel 40
        "01700578241618;P1;37;5",         # RSSI > 0
        "01700578241618;P1;37;-200",      # RSSI < -127
        "",                                # Empty line
        ";;;",                             # Empty fields
        "timestamp;beacon;channel;rssi",   # Non-numeric values
    ]


@pytest.fixture
def sample_reference_point_data() -> dict:
    """Sample reference point data with known coordinates and RSSI records.

    Represents a single reference point at (x=-1, y=-2) with RSSI readings
    from all 8 beacons on channel 37.
    """
    return {
        "x": -1,
        "y": -2,
        "records": [
            {"timestamp": "01700578241618", "beacon_id": "P1", "channel": 37, "rssi": -50},
            {"timestamp": "01700578241619", "beacon_id": "P2", "channel": 37, "rssi": -34},
            {"timestamp": "01700578241620", "beacon_id": "P3", "channel": 37, "rssi": -38},
            {"timestamp": "01700578241621", "beacon_id": "P4", "channel": 37, "rssi": -34},
            {"timestamp": "01700578241622", "beacon_id": "P5", "channel": 37, "rssi": -34},
            {"timestamp": "01700578241623", "beacon_id": "P6", "channel": 37, "rssi": -37},
            {"timestamp": "01700578241624", "beacon_id": "P7", "channel": 37, "rssi": -40},
            {"timestamp": "01700578241625", "beacon_id": "P8", "channel": 37, "rssi": -32},
            {"timestamp": "01700578241918", "beacon_id": "P1", "channel": 38, "rssi": -52},
            {"timestamp": "01700578241919", "beacon_id": "P2", "channel": 38, "rssi": -36},
            {"timestamp": "01700578241920", "beacon_id": "P3", "channel": 38, "rssi": -40},
            {"timestamp": "01700578241921", "beacon_id": "P4", "channel": 38, "rssi": -36},
            {"timestamp": "01700578241922", "beacon_id": "P5", "channel": 38, "rssi": -36},
            {"timestamp": "01700578241923", "beacon_id": "P6", "channel": 38, "rssi": -39},
            {"timestamp": "01700578241924", "beacon_id": "P7", "channel": 38, "rssi": -42},
            {"timestamp": "01700578241925", "beacon_id": "P8", "channel": 38, "rssi": -34},
            {"timestamp": "01700578242218", "beacon_id": "P1", "channel": 39, "rssi": -48},
            {"timestamp": "01700578242219", "beacon_id": "P2", "channel": 39, "rssi": -32},
            {"timestamp": "01700578242220", "beacon_id": "P3", "channel": 39, "rssi": -36},
            {"timestamp": "01700578242221", "beacon_id": "P4", "channel": 39, "rssi": -32},
            {"timestamp": "01700578242222", "beacon_id": "P5", "channel": 39, "rssi": -32},
            {"timestamp": "01700578242223", "beacon_id": "P6", "channel": 39, "rssi": -35},
            {"timestamp": "01700578242224", "beacon_id": "P7", "channel": 39, "rssi": -38},
            {"timestamp": "01700578242225", "beacon_id": "P8", "channel": 39, "rssi": -30},
        ],
    }


# --- Temporary Directories ---


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary directory for test data files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for output files (models, plots)."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def tmp_model_dir(tmp_path: Path) -> Path:
    """Temporary directory for model persistence."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


# --- Sample Calibration Files ---


@pytest.fixture
def sample_calibration_dir(tmp_data_dir: Path) -> Path:
    """Temporary directory with sample calibration files.

    Creates 5 calibration files at reference points forming a small grid.
    Each file contains RSSI readings from all 8 beacons on all 3 channels.
    """
    calibration_dir = tmp_data_dir / "Calibration_21112023"
    calibration_dir.mkdir()

    reference_points = [(-1, -2), (-1, -1), (0, 0), (1, 1), (1, 2)]
    beacons = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
    channels = [37, 38, 39]

    rng = np.random.default_rng(42)

    for x, y in reference_points:
        filename = f"Calibration_x_{x}_y_{y}_21112023.txt"
        filepath = calibration_dir / filename

        lines = []
        base_timestamp = 1700578241618
        for sample_idx in range(10):  # 10 samples per point
            for beacon in beacons:
                for channel in channels:
                    rssi = int(rng.integers(-80, -20))
                    timestamp = f"0{base_timestamp + sample_idx * 300 + channels.index(channel) * 100}"
                    lines.append(f"{timestamp};{beacon};{channel};{rssi}")

        filepath.write_text("\n".join(lines) + "\n")

    return calibration_dir


# --- Sample Test Day Files ---


@pytest.fixture
def sample_test_day_dir(tmp_data_dir: Path) -> Path:
    """Temporary directory with a minimal set of test day files.

    Creates 5 test files for day 1 (standard variant) to test parsing logic.
    Note: Real test directories have 130 files; this fixture is for unit tests
    that don't require the full 130-file validation.
    """
    test_dir = tmp_data_dir / "Test_day_1"
    test_dir.mkdir()

    reference_points = [(-1, -2), (-1, -1), (0, 0), (1, 1), (1, 2)]
    beacons = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
    channels = [37, 38, 39]

    rng = np.random.default_rng(123)

    for x, y in reference_points:
        filename = f"Test_D1_x_{x}_y_{y}_22112023.txt"
        filepath = test_dir / filename

        lines = []
        base_timestamp = 1700578241618
        for sample_idx in range(3):  # 3 samples per point (fewer than calibration)
            for beacon in beacons:
                for channel in channels:
                    rssi = int(rng.integers(-80, -20))
                    timestamp = f"0{base_timestamp + sample_idx * 300 + channels.index(channel) * 100}"
                    lines.append(f"{timestamp};{beacon};{channel};{rssi}")

        filepath.write_text("\n".join(lines) + "\n")

    return test_dir


# --- Feature Vector Fixtures ---


@pytest.fixture
def sample_feature_vectors() -> dict:
    """Sample feature vectors for different antenna configurations.

    Returns a dict with 'combined' (24 features), 'monopole' (12 features),
    and 'fs_lwa' (12 features) numpy arrays.
    """
    rng = np.random.default_rng(99)
    return {
        "combined": rng.uniform(-80, -20, size=24),
        "monopole": rng.uniform(-80, -20, size=12),
        "fs_lwa": rng.uniform(-80, -20, size=12),
    }


@pytest.fixture
def sample_training_data() -> dict:
    """Sample training data with features and coordinates for 5 reference points."""
    rng = np.random.default_rng(77)
    n_points = 5
    return {
        "features_combined": rng.uniform(-80, -20, size=(n_points, 24)),
        "features_monopole": rng.uniform(-80, -20, size=(n_points, 12)),
        "features_fs_lwa": rng.uniform(-80, -20, size=(n_points, 12)),
        "coords_x": np.array([-1.0, -1.0, 0.0, 1.0, 1.0]),
        "coords_y": np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
    }
