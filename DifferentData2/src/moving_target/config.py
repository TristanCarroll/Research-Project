"""Configuration parser for the TETAM BLE positioning dataset.

Parses sensor positions from tetam.dev and room parameters from tetam.par,
providing centralized configuration for the positioning pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import json


@dataclass
class SensorPosition:
    """A single sensor's MAC address, human-readable name, and 3D position."""

    mac: str
    name: str
    x: float
    y: float
    z: float


@dataclass
class RoomParams:
    """Room boundary limits extracted from tetam.par."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class PipelineConfig:
    """Full pipeline configuration including sensor layout, room params, and hyperparameters."""

    dataset_dir: Path
    output_dir: Path
    model_dir: Path
    sensors: Dict[str, SensorPosition]
    room: RoomParams
    beacon_mac: str = "e78f135624ce"
    missing_rssi: float = -100.0
    time_window_sec: float = 0.45
    lstm_sequence_length: int = 15
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 8
    xgb_learning_rate: float = 0.05
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_epochs: int = 300
    lstm_batch_size: int = 32
    lstm_learning_rate: float = 0.001
    lstm_early_stopping_patience: int = 20
    plot_dpi: int = 150


# Canonical sensor ordering sorted by sensor name for consistent feature vectors.
# Order: sensor10, sensor11, sensor12, sensor20, sensor21, sensor22,
#         sensor30, sensor31, sensor32, sensor40, sensor41, sensor42
SENSOR_ORDER: List[str] = [
    "b827eb4521b4",  # sensor10
    "000000000101",  # sensor11
    "000000000102",  # sensor12
    "b827eb917e19",  # sensor20
    "000000000201",  # sensor21
    "000000000202",  # sensor22
    "b827ebf7d096",  # sensor30
    "000000000301",  # sensor31
    "000000000302",  # sensor32
    "b827ebfd7811",  # sensor40
    "000000000401",  # sensor41
    "000000000402",  # sensor42
]


def _parse_tetam_dev(dev_path: Path) -> Dict[str, SensorPosition]:
    """Parse tetam.dev to extract sensor MAC -> position mapping.

    The file format is:
        Dongles:{json_dict}
        Beacons:{json_dict}

    The Dongles JSON maps MAC addresses to [position_array, color_int, name].

    Args:
        dev_path: Path to the tetam.dev file.

    Returns:
        Dictionary mapping MAC address to SensorPosition.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is malformed or cannot be parsed.
    """
    if not dev_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {dev_path}. "
            f"Expected the TETAM dataset cnf/tetam.dev file."
        )

    try:
        content = dev_path.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"Cannot read {dev_path}: {e}") from e

    # Find the Dongles line and extract JSON after the prefix
    dongles_json = None
    for line in content.splitlines():
        if line.startswith("Dongles:"):
            dongles_json = line[len("Dongles:"):]
            break

    if dongles_json is None:
        raise ValueError(
            f"Malformed tetam.dev at {dev_path}: "
            f"no line starting with 'Dongles:' found."
        )

    try:
        dongles_data = json.loads(dongles_json)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Malformed JSON in tetam.dev at {dev_path} after 'Dongles:' prefix: {e}"
        ) from e

    sensors: Dict[str, SensorPosition] = {}
    for mac, entry in dongles_data.items():
        if not isinstance(entry, list) or len(entry) < 3:
            raise ValueError(
                f"Malformed sensor entry for MAC '{mac}' in {dev_path}: "
                f"expected [position, color, name], got {entry}"
            )
        position = entry[0]
        name = entry[2]

        if not isinstance(position, list) or len(position) != 3:
            raise ValueError(
                f"Malformed position for sensor '{name}' (MAC: {mac}) in {dev_path}: "
                f"expected [x, y, z], got {position}"
            )

        sensors[mac] = SensorPosition(
            mac=mac,
            name=str(name),
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
        )

    if len(sensors) != 12:
        raise ValueError(
            f"Expected 12 sensors in {dev_path}, found {len(sensors)}. "
            f"Sensor names: {[s.name for s in sensors.values()]}"
        )

    return sensors


def _parse_tetam_par(par_path: Path) -> RoomParams:
    """Parse tetam.par to extract room boundary limits.

    The file contains a single JSON object with a "limits" key
    containing [x_min, y_min, x_max, y_max].

    Args:
        par_path: Path to the tetam.par file.

    Returns:
        RoomParams with the room boundary limits.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is malformed or cannot be parsed.
    """
    if not par_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {par_path}. "
            f"Expected the TETAM dataset cnf/tetam.par file."
        )

    try:
        content = par_path.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"Cannot read {par_path}: {e}") from e

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Malformed JSON in tetam.par at {par_path}: {e}"
        ) from e

    if "limits" not in data:
        raise ValueError(
            f"Missing 'limits' key in tetam.par at {par_path}. "
            f"Available keys: {list(data.keys())}"
        )

    limits = data["limits"]
    if not isinstance(limits, list) or len(limits) != 4:
        raise ValueError(
            f"Malformed 'limits' in tetam.par at {par_path}: "
            f"expected [x_min, y_min, x_max, y_max], got {limits}"
        )

    return RoomParams(
        x_min=float(limits[0]),
        y_min=float(limits[1]),
        x_max=float(limits[2]),
        y_max=float(limits[3]),
    )


def load_config(
    dataset_dir: Path,
    output_dir: Path = Path("./output"),
    model_dir: Path = Path("./models"),
) -> PipelineConfig:
    """Parse tetam.dev and tetam.par, return fully populated pipeline config.

    Args:
        dataset_dir: Path to the TETAM dataset root directory
                     (containing the cnf/ subdirectory).
        output_dir: Directory for output plots and results.
        model_dir: Directory for saved model files.

    Returns:
        A PipelineConfig with sensor positions, room params, and defaults.

    Raises:
        FileNotFoundError: If configuration files are missing.
        ValueError: If configuration files are malformed.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)

    cnf_dir = dataset_dir / "cnf"
    dev_path = cnf_dir / "tetam.dev"
    par_path = cnf_dir / "tetam.par"

    sensors = _parse_tetam_dev(dev_path)
    room = _parse_tetam_par(par_path)

    return PipelineConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        model_dir=model_dir,
        sensors=sensors,
        room=room,
    )
