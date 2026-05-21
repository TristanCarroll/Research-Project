"""Data parser for the TETAM BLE positioning dataset.

Parses .mbd files from hst/ (static calibration) and trk/ (trajectory)
directories into structured data objects for the positioning pipeline.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trajectory (TRK) data classes
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryPoint:
    """A single measurement in a trajectory from trk/ data.

    Each line in a *_all_sensors.mbd file produces one TrajectoryPoint,
    containing the RSSI reading from one sensor along with the ground truth
    position at that moment.
    """

    timestamp: float
    sensor_mac: str
    beacon_mac: str
    rssi: int
    x: float
    y: float
    z: float


@dataclass
class Trajectory:
    """A complete trajectory with all sensor readings and ground truth.

    Contains all TrajectoryPoints from a single *_all_sensors.mbd file,
    ordered by timestamp.
    """

    name: str
    points: List[TrajectoryPoint]


@dataclass
class RSSIReading:
    """A single RSSI measurement from one sensor at one timestamp."""

    timestamp: float
    sensor_mac: str
    beacon_mac: str
    rssi: int


@dataclass
class StaticPoint:
    """A single calibration point from hst/ data.

    Represents all RSSI readings collected at a specific (x, y, z) position
    from a specific sensor file.
    """

    x: float
    y: float
    z: float
    sensor_name: str
    readings: List[RSSIReading]


# ---------------------------------------------------------------------------
# HST (static calibration) parsing
# ---------------------------------------------------------------------------

# Regex to extract sensor name and coordinates from filename.
# Matches: {sensor_name}_{x}_{y}_{z}.mbd
# sensor_name can contain letters and digits (e.g., sensor10, sensor42)
_HST_FILENAME_PATTERN = re.compile(
    r"^(?P<sensor>[a-zA-Z]+\d+)_(?P<x>-?\d+\.?\d*)_(?P<y>-?\d+\.?\d*)_(?P<z>-?\d+\.?\d*)\.mbd$"
)


def parse_hst_file(filepath: Path) -> Optional[StaticPoint]:
    """Parse a single HST .mbd file.

    Extracts the position from the filename and RSSI readings from the content.

    Args:
        filepath: Path to a single .mbd file in an hst/set_N/ directory.

    Returns:
        A StaticPoint with position and readings, or None if the filename
        does not match the expected pattern.
    """
    filename = filepath.name
    match = _HST_FILENAME_PATTERN.match(filename)
    if match is None:
        logger.warning("Skipping file with unexpected name format: %s", filepath)
        return None

    sensor_name = match.group("sensor")
    x = float(match.group("x"))
    y = float(match.group("y"))
    z = float(match.group("z"))

    readings: List[RSSIReading] = []

    try:
        content = filepath.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Cannot read file %s: %s", filepath, e)
        return StaticPoint(x=x, y=y, z=z, sensor_name=sensor_name, readings=[])

    for line_num, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        parts = line.split(",")
        if len(parts) != 4:
            logger.warning(
                "Malformed line in %s:%d — expected 4 fields, got %d: %r",
                filepath,
                line_num,
                len(parts),
                line,
            )
            continue

        try:
            timestamp = float(parts[0])
            sensor_mac = parts[1].strip()
            beacon_mac = parts[2].strip()
            rssi = int(parts[3])
        except (ValueError, IndexError) as e:
            logger.warning(
                "Malformed line in %s:%d — parse error: %s: %r",
                filepath,
                line_num,
                e,
                line,
            )
            continue

        readings.append(
            RSSIReading(
                timestamp=timestamp,
                sensor_mac=sensor_mac,
                beacon_mac=beacon_mac,
                rssi=rssi,
            )
        )

    return StaticPoint(x=x, y=y, z=z, sensor_name=sensor_name, readings=readings)


def parse_hst_directory(hst_set_dir: Path) -> Dict[Tuple[float, float], List[StaticPoint]]:
    """Parse all .mbd files in an hst/set_N/ directory.

    Groups results by (x, y) position. Multiple sensor files at the same
    position are collected together under the same key.

    Args:
        hst_set_dir: Path to a set directory (e.g., hst/set_1/).

    Returns:
        Dictionary mapping (x, y) position tuples to lists of StaticPoint
        objects (one per sensor file at that position).

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    if not hst_set_dir.exists():
        raise FileNotFoundError(
            f"HST set directory not found: {hst_set_dir}"
        )

    if not hst_set_dir.is_dir():
        raise ValueError(
            f"Expected a directory, got a file: {hst_set_dir}"
        )

    mbd_files = sorted(hst_set_dir.glob("*.mbd"))
    if not mbd_files:
        logger.warning("No .mbd files found in %s", hst_set_dir)
        return {}

    grouped: Dict[Tuple[float, float], List[StaticPoint]] = {}

    for filepath in mbd_files:
        point = parse_hst_file(filepath)
        if point is None:
            continue

        key = (point.x, point.y)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(point)

    logger.info(
        "Parsed %d files from %s into %d unique (x, y) positions",
        len(mbd_files),
        hst_set_dir,
        len(grouped),
    )

    return grouped


# ---------------------------------------------------------------------------
# TRK (trajectory) parsing
# ---------------------------------------------------------------------------


def parse_trk_combined_file(filepath: Path) -> Optional[Trajectory]:
    """Parse a *_all_sensors.mbd trajectory file.

    Each line contains 14+ comma-separated fields:
        timestamp, sensor_mac, beacon_mac, rssi, x, y, z, ...orientation

    Only the first 7 fields are extracted; orientation data is ignored.

    Args:
        filepath: Path to a *_all_sensors.mbd file in the trk/ directory.

    Returns:
        A Trajectory with time-ordered points, or None if the file contains
        zero valid lines (logs a warning in that case).
    """
    # Derive trajectory name from filename (strip _all_sensors.mbd suffix)
    name = filepath.stem
    if name.endswith("_all_sensors"):
        name = name[: -len("_all_sensors")]

    try:
        content = filepath.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Cannot read trajectory file %s: %s", filepath, e)
        return None

    points: List[TrajectoryPoint] = []

    for line_num, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        parts = line.split(",")
        if len(parts) < 7:
            logger.warning(
                "Malformed line in %s:%d — expected at least 7 fields, got %d: %r",
                filepath,
                line_num,
                len(parts),
                line,
            )
            continue

        try:
            timestamp = float(parts[0])
            sensor_mac = parts[1].strip()
            beacon_mac = parts[2].strip()
            rssi = int(parts[3])
            x = float(parts[4])
            y = float(parts[5])
            z = float(parts[6])
        except (ValueError, IndexError) as e:
            logger.warning(
                "Malformed line in %s:%d — parse error: %s: %r",
                filepath,
                line_num,
                e,
                line,
            )
            continue

        points.append(
            TrajectoryPoint(
                timestamp=timestamp,
                sensor_mac=sensor_mac,
                beacon_mac=beacon_mac,
                rssi=rssi,
                x=x,
                y=y,
                z=z,
            )
        )

    if not points:
        logger.warning(
            "Trajectory file %s contains zero valid lines — skipping.", filepath
        )
        return None

    # Sort by timestamp to ensure time-ordered output
    points.sort(key=lambda p: p.timestamp)

    return Trajectory(name=name, points=points)


def discover_trajectories(trk_dir: Path) -> List[Path]:
    """Find all *_all_sensors.mbd files in the trk/ directory.

    Args:
        trk_dir: Path to the trk/ directory within the dataset.

    Returns:
        Sorted list of paths to *_all_sensors.mbd files.

    Raises:
        FileNotFoundError: If the trk/ directory does not exist.
    """
    if not trk_dir.exists():
        raise FileNotFoundError(
            f"TRK directory not found: {trk_dir}. "
            f"Expected the TETAM dataset trk/ directory."
        )

    if not trk_dir.is_dir():
        raise ValueError(
            f"Expected a directory, got a file: {trk_dir}"
        )

    mbd_files = sorted(trk_dir.glob("*_all_sensors.mbd"))

    if not mbd_files:
        logger.warning("No *_all_sensors.mbd files found in %s", trk_dir)

    logger.info(
        "Discovered %d trajectory files in %s", len(mbd_files), trk_dir
    )

    return mbd_files
