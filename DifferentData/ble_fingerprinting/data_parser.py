"""Data parser module for BLE fingerprinting RSSI data files.

Parses calibration and test data files containing semicolon-delimited
RSSI measurements from BLE beacons across advertising channels.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .config import VALID_BEACONS, VALID_CHANNELS

logger = logging.getLogger(__name__)


@dataclass
class RSSIRecord:
    """A single RSSI measurement from a BLE beacon.

    Attributes:
        timestamp: Numeric string representing millisecond epoch.
        beacon_id: Beacon identifier (P1 through P8).
        channel: BLE advertising channel (37, 38, or 39).
        rssi: Received signal strength in dBm (range: -127 to 0).
    """

    timestamp: str
    beacon_id: str
    channel: int
    rssi: int


@dataclass
class ReferencePointData:
    """Parsed RSSI records for a single reference point.

    Attributes:
        x: X-coordinate of the reference point in meters.
        y: Y-coordinate of the reference point in meters.
        records: List of all valid RSSI records parsed from the file.
    """

    x: int
    y: int
    records: List[RSSIRecord]


@dataclass
class TestDayData:
    """Parsed RSSI records for a complete test day.

    Attributes:
        day: Number of days after calibration.
        variant: Either "standard" or "with_furniture".
        points: List of reference point data for this test day.
    """

    day: int
    variant: str  # "standard" or "with_furniture"
    points: List[ReferencePointData]


# Regex patterns for filename parsing
_CALIBRATION_PATTERN = re.compile(
    r"Calibration_x_(-?\d+)_y_(-?\d+)_\d+\.txt$"
)
_TEST_PATTERN = re.compile(
    r"Test_D(\d+)_x_(-?\d+)_y_(-?\d+)_(\d+)(?:_WF)?\.txt$"
)


def parse_row(line: str, filename: str = "", row_number: int = 0) -> Optional[RSSIRecord]:
    """Parse a single semicolon-delimited RSSI data row.

    Expected format: {timestamp};{beacon_id};{channel};{RSSI}

    Args:
        line: Raw line from a data file.
        filename: Name of the source file (for logging warnings).
        row_number: 1-based row number in the file (for logging warnings).

    Returns:
        An RSSIRecord if the row is valid, or None if malformed.
    """
    line = line.strip()
    if not line:
        return None

    parts = line.split(";")

    # Must have exactly 4 fields
    if len(parts) != 4:
        logger.warning(
            "Malformed row in %s at line %d: expected 4 fields, got %d",
            filename,
            row_number,
            len(parts),
        )
        return None

    timestamp, beacon_id, channel_str, rssi_str = parts

    # Validate timestamp is a numeric string
    if not timestamp.strip().isdigit():
        logger.warning(
            "Malformed row in %s at line %d: invalid timestamp '%s'",
            filename,
            row_number,
            timestamp,
        )
        return None

    # Validate beacon_id
    beacon_id = beacon_id.strip()
    if beacon_id not in VALID_BEACONS:
        logger.warning(
            "Malformed row in %s at line %d: invalid beacon_id '%s'",
            filename,
            row_number,
            beacon_id,
        )
        return None

    # Validate channel
    try:
        channel = int(channel_str.strip())
    except ValueError:
        logger.warning(
            "Malformed row in %s at line %d: invalid channel '%s'",
            filename,
            row_number,
            channel_str,
        )
        return None

    if channel not in VALID_CHANNELS:
        logger.warning(
            "Malformed row in %s at line %d: channel %d not in valid set {37, 38, 39}",
            filename,
            row_number,
            channel,
        )
        return None

    # Validate RSSI
    try:
        rssi = int(rssi_str.strip())
    except ValueError:
        logger.warning(
            "Malformed row in %s at line %d: invalid RSSI '%s'",
            filename,
            row_number,
            rssi_str,
        )
        return None

    if rssi < -127 or rssi > 0:
        logger.warning(
            "Malformed row in %s at line %d: RSSI %d outside valid range [-127, 0]",
            filename,
            row_number,
            rssi,
        )
        return None

    return RSSIRecord(
        timestamp=timestamp.strip(),
        beacon_id=beacon_id,
        channel=channel,
        rssi=rssi,
    )


def extract_calibration_coords(filename: str) -> Tuple[int, int]:
    """Extract (x, y) coordinates from a calibration filename.

    Expected pattern: Calibration_x_{x}_y_{y}_21112023.txt

    Args:
        filename: The filename (not full path) to parse.

    Returns:
        Tuple of (x, y) integer coordinates.

    Raises:
        ValueError: If the filename does not match the expected pattern.
    """
    match = _CALIBRATION_PATTERN.search(filename)
    if not match:
        raise ValueError(
            f"Filename '{filename}' does not match calibration pattern "
            f"'Calibration_x_{{x}}_y_{{y}}_{{date}}.txt'"
        )
    return int(match.group(1)), int(match.group(2))


def parse_calibration_dir(dir_path: Path) -> List[ReferencePointData]:
    """Parse all calibration files from a directory.

    Reads all files matching the pattern `Calibration_x_{x}_y_{y}_*.txt`,
    extracts coordinates from filenames, and parses all valid rows.

    Args:
        dir_path: Path to the directory containing calibration data files.

    Returns:
        List of ReferencePointData objects, one per calibration file.

    Raises:
        FileNotFoundError: If the directory does not exist or contains no
            files matching the expected calibration filename pattern.
    """
    if not dir_path.exists():
        raise FileNotFoundError(
            f"Calibration directory does not exist: {dir_path}"
        )

    # Find all files matching the calibration pattern using glob
    matching_files = sorted(dir_path.glob("Calibration_x_*_y_*.txt"))

    if not matching_files:
        raise FileNotFoundError(
            f"No valid calibration files found in directory: {dir_path}"
        )

    results: List[ReferencePointData] = []

    for file_path in matching_files:
        filename = file_path.name

        # Verify the filename matches the full regex pattern
        if not _CALIBRATION_PATTERN.search(filename):
            continue

        # Extract coordinates from filename
        x, y = extract_calibration_coords(filename)

        # Parse all rows in the file
        records: List[RSSIRecord] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for row_number, line in enumerate(f, start=1):
                record = parse_row(line, filename=filename, row_number=row_number)
                if record is not None:
                    records.append(record)

        results.append(ReferencePointData(x=x, y=y, records=records))

    # If no files matched the full regex after glob filtering
    if not results:
        raise FileNotFoundError(
            f"No valid calibration files found in directory: {dir_path}"
        )

    return results


def extract_test_metadata(filename: str) -> Tuple[int, int, int, str]:
    """Extract metadata from a test filename.

    Expected patterns:
        - Standard: Test_D{day}_x_{x}_y_{y}_{date}.txt
        - With furniture: Test_D{day}_x_{x}_y_{y}_{date}_WF.txt

    Args:
        filename: The filename (not full path) to parse.

    Returns:
        Tuple of (day, x, y, variant) where variant is "standard" or "with_furniture".

    Raises:
        ValueError: If the filename does not match the expected pattern.
    """
    match = _TEST_PATTERN.search(filename)
    if not match:
        raise ValueError(
            f"Filename '{filename}' does not match test pattern "
            f"'Test_D{{day}}_x_{{x}}_y_{{y}}_{{date}}[_WF].txt'"
        )

    day = int(match.group(1))
    x = int(match.group(2))
    y = int(match.group(3))

    # Determine variant based on _WF suffix
    variant = "with_furniture" if "_WF" in filename else "standard"

    return day, x, y, variant


def parse_test_dir(dir_path: Path) -> TestDayData:
    """Parse all test files from a single test day directory.

    Reads all 130 test files matching the expected filename pattern,
    extracts metadata (day, coordinates, variant) from each filename,
    and parses all RSSI data rows.

    Args:
        dir_path: Path to a test day directory containing 130 test files.

    Returns:
        A TestDayData object containing the day number, variant tag,
        and parsed reference point data for all 130 points.

    Raises:
        FileNotFoundError: If dir_path does not exist.
        ValueError: If fewer than 130 matching test files are found.
    """
    if not dir_path.exists():
        raise FileNotFoundError(
            f"Test data directory does not exist: {dir_path}"
        )

    # Find all files matching the test filename pattern
    matching_files = [
        f for f in dir_path.iterdir()
        if f.is_file() and _TEST_PATTERN.search(f.name)
    ]

    if len(matching_files) < 130:
        raise ValueError(
            f"Expected 130 test files in '{dir_path}', "
            f"but found {len(matching_files)}"
        )

    # Determine day and variant from the first file
    first_file = sorted(matching_files)[0]
    first_day, _, _, first_variant = extract_test_metadata(first_file.name)

    points: List[ReferencePointData] = []

    for file_path in sorted(matching_files):
        day, x, y, variant = extract_test_metadata(file_path.name)

        # Parse all rows in the file
        records: List[RSSIRecord] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for row_number, line in enumerate(f, start=1):
                record = parse_row(line, file_path.name, row_number)
                if record is not None:
                    records.append(record)

        points.append(ReferencePointData(x=x, y=y, records=records))

    return TestDayData(day=first_day, variant=first_variant, points=points)
