# Design Document: Moving Target Position Estimation

## Overview

This system estimates the position of a moving BLE beacon target using RSSI measurements from 12 fixed sensors in a ~20.7m × 17.6m room. It implements and compares three positioning approaches: traditional trilateration/weighted centroid, XGBoost per-timestep regression, and a temporal sequence model (LSTM). The system trains on static calibration data from the TETAM dataset (`hst/`) and evaluates on trajectory data (`trk/`) containing 9 different movement patterns with ground truth positions.

The pipeline parses `.mbd` files, engineers features from RSSI readings, trains/applies each model, and produces comparative metrics (mean/median/90th percentile Euclidean error) along with trajectory visualizations and CDF plots.

## Architecture

```mermaid
graph TD
    subgraph Data Layer
        A[Config Parser] --> B[HST Parser - Static Data]
        A --> C[TRK Parser - Trajectory Data]
    end

    subgraph Feature Engineering
        B --> D[Static Feature Builder]
        C --> E[Timestep Aggregator]
        E --> F[Sliding Window Builder]
    end

    subgraph Models
        D --> G[Trilateration Model]
        D --> H[XGBoost Model]
        D --> I[LSTM Model]
        E --> G
        E --> H
        F --> I
    end

    subgraph Evaluation
        G --> J[Metrics Calculator]
        H --> J
        I --> J
        J --> K[Comparison Report]
        J --> L[Visualizer]
    end

    L --> M[Trajectory Plots]
    L --> N[CDF Plots]
    L --> O[Error Heatmaps]
    K --> P[Summary Table]
```

## Main Processing Flow

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant CFG as Config Parser
    participant HST as HST Parser
    participant TRK as TRK Parser
    participant FE as Feature Engineer
    participant TRI as Trilateration
    participant XGB as XGBoost Model
    participant LSTM as LSTM Model
    participant EVAL as Evaluator
    participant VIZ as Visualizer

    P->>CFG: load sensor positions & room params
    P->>HST: parse set_1 (training) & set_2 (validation)
    HST-->>FE: static RSSI records per position
    FE-->>XGB: feature matrix (n_positions × 12 sensors)
    FE-->>LSTM: feature matrix for pre-training
    P->>XGB: train(features, coords_x, coords_y)
    P->>LSTM: train(sequences, coords)

    P->>TRK: parse trajectory files
    TRK-->>FE: time-ordered RSSI records with ground truth
    FE-->>TRI: per-timestep RSSI vector
    FE-->>XGB: per-timestep feature vector
    FE-->>LSTM: sliding window sequences

    TRI-->>EVAL: predicted positions
    XGB-->>EVAL: predicted positions
    LSTM-->>EVAL: predicted positions
    EVAL-->>VIZ: metrics + predictions
    VIZ-->>P: plots saved to output/
```

## Components and Interfaces

### Component 1: Config Parser (`config.py`)

**Purpose**: Load sensor positions, room parameters, and pipeline configuration from the `cnf/` directory and provide centralized constants.

```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

@dataclass
class SensorPosition:
    mac: str
    name: str
    x: float
    y: float
    z: float

@dataclass
class RoomParams:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

@dataclass
class PipelineConfig:
    dataset_dir: Path
    output_dir: Path
    model_dir: Path
    sensors: Dict[str, SensorPosition]
    room: RoomParams
    beacon_mac: str = "e78f135624ce"
    missing_rssi: float = -100.0
    time_window_sec: float = 0.5
    lstm_sequence_length: int = 10
    xgb_n_estimators: int = 200
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_epochs: int = 100
    lstm_batch_size: int = 32
    lstm_learning_rate: float = 0.001
    plot_dpi: int = 150

def load_config(dataset_dir: Path, output_dir: Path, model_dir: Path) -> PipelineConfig:
    """Parse tetam.dev and tetam.par, return fully populated config."""
    ...
```

**Responsibilities**:
- Parse `tetam.dev` JSON to extract sensor MAC → position mapping
- Parse `tetam.par` JSON to extract room boundaries
- Provide ordered sensor list (consistent ordering for feature vectors)
- Centralize all hyperparameters and path configuration

### Component 2: Data Parser (`data_parser.py`)

**Purpose**: Parse `.mbd` files from both `hst/` (static calibration) and `trk/` (trajectory) directories into structured data objects.

```python
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

@dataclass
class RSSIReading:
    timestamp: float
    sensor_mac: str
    beacon_mac: str
    rssi: int

@dataclass
class StaticPoint:
    """A single calibration point from hst/ data."""
    x: float
    y: float
    z: float
    sensor_name: str
    readings: List[RSSIReading]

@dataclass
class TrajectoryPoint:
    """A single measurement in a trajectory from trk/ data."""
    timestamp: float
    sensor_mac: str
    beacon_mac: str
    rssi: int
    x: float
    y: float
    z: float

@dataclass
class Trajectory:
    """A complete trajectory with all sensor readings and ground truth."""
    name: str
    points: List[TrajectoryPoint]

def parse_hst_directory(hst_dir: Path, sensor_positions: Dict[str, SensorPosition]) -> List[StaticPoint]:
    """Parse all .mbd files in an hst/set_N directory.
    
    File naming: {sensor}_{x}_{y}_{z}.mbd
    Each line: timestamp,sensor_mac,beacon_mac,RSSI
    Groups readings by (x,y,z) position across all sensors.
    """
    ...

def parse_trk_combined_file(filepath: Path) -> Trajectory:
    """Parse a *_all_sensors.mbd trajectory file.
    
    Each line: timestamp,sensor_mac,beacon_mac,RSSI,x,y,z,...orientation
    Returns time-ordered list of TrajectoryPoints.
    """
    ...

def discover_trajectories(trk_dir: Path) -> List[Path]:
    """Find all *_all_sensors.mbd files in trk/ directory."""
    ...
```

**Responsibilities**:
- Parse hst `.mbd` files: extract position from filename, readings from content
- Parse trk combined `.mbd` files: extract RSSI + ground truth position per line
- Group static readings by position (across all 12 sensors for same position)
- Discover available trajectory files

### Component 3: Feature Engineer (`feature_engineer.py`)

**Purpose**: Transform raw RSSI readings into feature vectors suitable for each model type.

```python
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np

SENSOR_ORDER: List[str]  # Canonical ordering of 12 sensors

@dataclass
class StaticFeatureVector:
    """Feature vector for a static calibration point."""
    x: float
    y: float
    features: np.ndarray  # shape: (12,) mean RSSI per sensor

@dataclass
class TimestepFeature:
    """Feature vector for a single timestep in trajectory."""
    timestamp: float
    x_true: float
    y_true: float
    rssi_vector: np.ndarray  # shape: (12,) RSSI per sensor
    
@dataclass
class SequenceFeature:
    """Sliding window of timestep features for LSTM."""
    timestamps: np.ndarray  # shape: (seq_len,)
    x_true: float  # ground truth for the LAST timestep
    y_true: float
    rssi_sequence: np.ndarray  # shape: (seq_len, 12)

def build_static_features(
    static_points: List[StaticPoint],
    sensor_order: List[str],
    missing_rssi: float = -100.0,
) -> List[StaticFeatureVector]:
    """Aggregate RSSI readings per position into mean RSSI per sensor.
    
    For each unique (x,y) position, compute mean RSSI from each sensor.
    If a sensor has no readings for that position, use missing_rssi.
    """
    ...

def build_timestep_features(
    trajectory: Trajectory,
    sensor_order: List[str],
    time_window: float = 0.5,
    missing_rssi: float = -100.0,
) -> List[TimestepFeature]:
    """Aggregate trajectory readings into per-timestep feature vectors.
    
    Groups readings into time windows (~0.45s natural interval).
    Within each window, takes one RSSI per sensor (latest reading).
    Returns ordered list of timestep features.
    """
    ...

def build_sequence_features(
    timestep_features: List[TimestepFeature],
    sequence_length: int = 10,
) -> List[SequenceFeature]:
    """Create sliding window sequences from timestep features.
    
    Each sequence contains `sequence_length` consecutive timestep vectors.
    Target is the position at the last timestep in the window.
    """
    ...
```

**Responsibilities**:
- Maintain canonical sensor ordering for consistent feature vectors
- Aggregate static data: mean RSSI per sensor per position
- Aggregate trajectory data: group by time window, one RSSI per sensor
- Build sliding windows for LSTM input
- Handle missing sensors with configurable default value

### Component 4: Trilateration Model (`models/trilateration.py`)

**Purpose**: Estimate position using RSSI-to-distance conversion and weighted centroid calculation. No training required.

```python
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class TrilaterationConfig:
    path_loss_exponent: float = 2.5
    rssi_at_1m: float = -60.0
    min_sensors: int = 3

@dataclass
class TrilaterationResult:
    predicted_positions: np.ndarray  # shape: (n_timesteps, 2)
    actual_positions: np.ndarray     # shape: (n_timesteps, 2)

def rssi_to_distance(rssi: float, rssi_at_1m: float, path_loss_exponent: float) -> float:
    """Convert RSSI to estimated distance using log-distance path loss model.
    
    d = 10^((rssi_at_1m - rssi) / (10 * n))
    """
    ...

def weighted_centroid(
    sensor_positions: np.ndarray,  # shape: (n_sensors, 2)
    distances: np.ndarray,          # shape: (n_sensors,)
) -> np.ndarray:
    """Compute position as inverse-distance-weighted centroid of sensors.
    
    weight_i = 1 / distance_i^2
    position = sum(weight_i * sensor_i) / sum(weight_i)
    """
    ...

def predict_trilateration(
    timestep_features: List[TimestepFeature],
    sensor_positions: np.ndarray,  # shape: (12, 2)
    config: TrilaterationConfig,
) -> TrilaterationResult:
    """Predict positions for all timesteps using weighted centroid."""
    ...
```

**Responsibilities**:
- Convert RSSI to distance using log-distance path loss model
- Compute weighted centroid from sensor positions and estimated distances
- Handle missing RSSI values (exclude sensor from calculation)
- Optionally calibrate path loss parameters using static data

### Component 5: XGBoost Model (`models/xgboost_model.py`)

**Purpose**: Train XGBoost regressors on static data and predict positions per-timestep.

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import xgboost as xgb

@dataclass
class XGBoostConfig:
    n_estimators: int = 200
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8

@dataclass
class XGBoostResult:
    model_x: xgb.XGBRegressor
    model_y: xgb.XGBRegressor
    training_duration: float
    validation_error: float  # mean error on set_2

def train_xgboost(
    train_features: np.ndarray,   # shape: (n_train, 12)
    train_x: np.ndarray,          # shape: (n_train,)
    train_y: np.ndarray,          # shape: (n_train,)
    val_features: np.ndarray,     # shape: (n_val, 12)
    val_x: np.ndarray,
    val_y: np.ndarray,
    config: XGBoostConfig,
) -> XGBoostResult:
    """Train separate XGBoost regressors for x and y coordinates."""
    ...

def predict_xgboost(
    timestep_features: List[TimestepFeature],
    model_x: xgb.XGBRegressor,
    model_y: xgb.XGBRegressor,
) -> np.ndarray:
    """Predict positions for trajectory timesteps. Returns shape (n, 2)."""
    ...

def save_xgboost(result: XGBoostResult, model_dir: Path) -> None:
    ...

def load_xgboost(model_dir: Path) -> XGBoostResult:
    ...
```

**Responsibilities**:
- Train separate x/y regressors on static calibration features
- Validate on set_2 static data
- Predict per-timestep positions on trajectory data
- Save/load trained models

### Component 6: LSTM Model (`models/lstm_model.py`)

**Purpose**: Train a sequence model that leverages temporal continuity of RSSI readings to predict position.

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn

@dataclass
class LSTMConfig:
    input_size: int = 12       # 12 sensors
    hidden_size: int = 64
    num_layers: int = 2
    output_size: int = 2       # x, y
    dropout: float = 0.2
    sequence_length: int = 10
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001

class PositionLSTM(nn.Module):
    """LSTM network for position estimation from RSSI sequences."""
    
    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, config.output_size),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x shape: (batch, seq_len, 12) -> output shape: (batch, 2)"""
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]  # Take last timestep
        return self.fc(last_hidden)

@dataclass
class LSTMResult:
    model: PositionLSTM
    training_duration: float
    train_loss_history: list
    val_loss_history: list

def train_lstm(
    train_sequences: np.ndarray,   # shape: (n_train, seq_len, 12)
    train_targets: np.ndarray,     # shape: (n_train, 2)
    val_sequences: np.ndarray,     # shape: (n_val, seq_len, 12)
    val_targets: np.ndarray,       # shape: (n_val, 2)
    config: LSTMConfig,
) -> LSTMResult:
    """Train LSTM model on sequence data.
    
    Training data comes from trajectory data (trk/) split into
    train/val trajectories, NOT from static hst/ data.
    Static data can optionally be used for pre-training.
    """
    ...

def predict_lstm(
    sequences: np.ndarray,  # shape: (n, seq_len, 12)
    model: PositionLSTM,
) -> np.ndarray:
    """Predict positions from sequences. Returns shape (n, 2)."""
    ...

def save_lstm(result: LSTMResult, model_dir: Path) -> None:
    ...

def load_lstm(model_dir: Path, config: LSTMConfig) -> LSTMResult:
    ...
```

**Responsibilities**:
- Define LSTM architecture for sequence-to-position regression
- Train on sliding window sequences from trajectory data
- Use trajectory train/test split (e.g., 7 trajectories train, 2 test)
- Track training/validation loss history
- Save/load PyTorch model state

### Component 7: Evaluator (`evaluator.py`)

**Purpose**: Compute positioning error metrics and build comparison tables.

```python
from dataclasses import dataclass
from typing import Dict, List
import numpy as np

@dataclass
class ModelMetrics:
    model_name: str
    trajectory_name: str
    mean_error: float       # meters
    median_error: float     # meters
    p90_error: float        # 90th percentile, meters
    max_error: float        # meters
    errors: np.ndarray      # all individual errors

@dataclass
class ComparisonResult:
    metrics: Dict[str, List[ModelMetrics]]  # model_name -> per-trajectory metrics
    summary: Dict[str, Dict[str, float]]    # model_name -> {mean, median, p90}

def compute_euclidean_errors(
    predicted: np.ndarray,  # shape: (n, 2)
    actual: np.ndarray,     # shape: (n, 2)
) -> np.ndarray:
    """Compute per-point Euclidean distance errors."""
    ...

def compute_metrics(
    predicted: np.ndarray,
    actual: np.ndarray,
    model_name: str,
    trajectory_name: str,
) -> ModelMetrics:
    """Compute full metrics for one model on one trajectory."""
    ...

def build_comparison(
    all_metrics: Dict[str, List[ModelMetrics]],
) -> ComparisonResult:
    """Aggregate metrics across trajectories for comparison."""
    ...
```

**Responsibilities**:
- Compute Euclidean distance errors between predicted and actual positions
- Calculate mean, median, 90th percentile, and max error
- Aggregate metrics per model across all trajectories
- Build comparison summary table

### Component 8: Visualizer (`visualizer.py`)

**Purpose**: Generate comparison plots and trajectory visualizations.

```python
from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt

def plot_trajectory_comparison(
    predictions: Dict[str, np.ndarray],  # model_name -> (n, 2)
    actual: np.ndarray,                   # (n, 2)
    sensor_positions: np.ndarray,         # (12, 2)
    trajectory_name: str,
    output_path: Path,
    room_limits: tuple,
    dpi: int = 150,
) -> None:
    """Plot predicted vs actual trajectory for all models on one plot."""
    ...

def plot_cdf_comparison(
    all_metrics: Dict[str, List[ModelMetrics]],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Plot CDF of positioning error for all models."""
    ...

def plot_error_over_time(
    errors_by_model: Dict[str, np.ndarray],
    timestamps: np.ndarray,
    trajectory_name: str,
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Plot error magnitude over time for each model."""
    ...

def plot_summary_bar_chart(
    comparison: ComparisonResult,
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Bar chart comparing mean/median/p90 across models."""
    ...
```

**Responsibilities**:
- Plot predicted vs actual trajectories with sensor positions marked
- Generate CDF curves for positioning error comparison
- Create error-over-time plots per trajectory
- Produce summary bar charts for overall comparison
- Consistent styling and room boundary visualization

### Component 9: Pipeline Orchestrator (`pipeline.py`)

**Purpose**: Wire all components together into an end-to-end pipeline.

```python
from pathlib import Path
import argparse

def run_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    model_dir: Path,
    retrain: bool = True,
) -> None:
    """Execute the full pipeline:
    1. Load config and parse data
    2. Build features for static and trajectory data
    3. Train/load models (trilateration needs no training)
    4. Predict on all trajectories with all models
    5. Compute metrics and comparisons
    6. Generate visualizations and summary
    """
    ...

def main() -> None:
    """CLI entry point with argparse."""
    ...
```

**Responsibilities**:
- Orchestrate the full pipeline from data loading to visualization
- Support selective stage execution (train-only, predict-only, etc.)
- Handle model persistence (train once, predict many times)
- CLI interface with configurable paths and hyperparameters

## Data Models

### Model 1: Static Calibration Data

```python
@dataclass
class CalibrationDataset:
    """Complete static calibration dataset from one hst/set_N."""
    positions: List[StaticFeatureVector]
    # After feature engineering:
    feature_matrix: np.ndarray   # shape: (n_positions, 12)
    coords_x: np.ndarray         # shape: (n_positions,)
    coords_y: np.ndarray         # shape: (n_positions,)
```

**Validation Rules**:
- Each position must have at least 1 sensor with valid RSSI readings
- RSSI values must be in range [-120, 0] dBm
- Coordinates must be within room boundaries
- Feature matrix must have exactly 12 columns (one per sensor)

### Model 2: Trajectory Dataset

```python
@dataclass
class TrajectoryDataset:
    """Processed trajectory ready for model evaluation."""
    name: str
    timestep_features: List[TimestepFeature]
    sequence_features: List[SequenceFeature]
    # Convenience arrays:
    actual_positions: np.ndarray  # shape: (n_timesteps, 2)
    timestamps: np.ndarray        # shape: (n_timesteps,)
```

**Validation Rules**:
- Timestamps must be monotonically increasing
- Ground truth positions must be within room boundaries
- Each timestep must have at least 3 sensors reporting
- Sequence features length = len(timestep_features) - sequence_length + 1

### Model 3: Sensor Configuration

```python
# Canonical sensor ordering (alphabetical by MAC for consistency)
SENSOR_ORDER = [
    "b827eb4521b4",   # sensor10
    "000000000101",   # sensor11
    "000000000102",   # sensor12
    "b827eb917e19",   # sensor20
    "000000000201",   # sensor21
    "000000000202",   # sensor22
    "b827ebf7d096",   # sensor30
    "000000000301",   # sensor31
    "000000000302",   # sensor32
    "b827ebfd7811",   # sensor40
    "000000000401",   # sensor41
    "000000000402",   # sensor42
]
```

## Error Handling

### Error Scenario 1: Missing Sensor Data

**Condition**: A sensor has no RSSI reading within a time window
**Response**: Use configurable default value (-100.0 dBm) for that sensor's feature slot
**Recovery**: Continue processing; trilateration excludes sensors with default values from calculation

### Error Scenario 2: Corrupt .mbd File

**Condition**: A line in an .mbd file cannot be parsed (wrong number of fields, non-numeric values)
**Response**: Log a warning with filename and line number, skip the corrupt line
**Recovery**: Continue parsing remaining lines; fail only if zero valid lines remain

### Error Scenario 3: Insufficient Training Data

**Condition**: Fewer than 10 valid calibration positions after parsing
**Response**: Raise ValueError with descriptive message about minimum data requirements
**Recovery**: User must verify dataset path and file integrity

### Error Scenario 4: LSTM Training Divergence

**Condition**: Validation loss increases for 10 consecutive epochs
**Response**: Apply early stopping, restore best model weights
**Recovery**: Return the best model found during training

### Error Scenario 5: Empty Trajectory

**Condition**: A trajectory file produces zero valid timestep features after aggregation
**Response**: Log warning, skip this trajectory in evaluation
**Recovery**: Continue with remaining trajectories

## Testing Strategy

### Unit Testing Approach

- Test each parser function with known .mbd file content
- Test feature engineering with synthetic RSSI data
- Test trilateration math with known sensor geometry
- Test metric computation with known error arrays
- Use pytest with fixtures for sample data

### Property-Based Testing Approach

**Property Test Library**: hypothesis

- Feature vector dimensions are always consistent (12 sensors)
- Euclidean error is always non-negative
- Weighted centroid always falls within convex hull of sensors
- RSSI-to-distance is monotonically decreasing (stronger signal = closer)
- Sliding window output length = input length - window_size + 1

### Integration Testing Approach

- End-to-end test with a small subset of real data (1 position, 1 short trajectory)
- Verify pipeline produces expected output files
- Verify model save/load round-trip preserves predictions

## Performance Considerations

- Static dataset is small (~78 positions × 12 sensors) — fits in memory easily
- Trajectory data is also small (seconds of data per trajectory) — no streaming needed
- XGBoost training is fast (<1 second for this dataset size)
- LSTM training may take 1-5 minutes depending on epochs and hardware
- All data can be loaded into memory at once; no need for data loaders with disk I/O
- NumPy vectorization for distance calculations and error metrics

## Dependencies

- **numpy** >= 1.24: Array operations, linear algebra
- **pandas** >= 2.0: Data manipulation and aggregation
- **xgboost** >= 2.0: Gradient boosted tree models
- **torch** >= 2.0: LSTM model (PyTorch)
- **scikit-learn** >= 1.3: Train/test splitting, preprocessing utilities
- **matplotlib** >= 3.7: Visualization and plotting
- **pytest** >= 7.0: Testing framework
- **hypothesis** >= 6.0: Property-based testing

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Feature vector dimensionality invariant

For any valid static calibration point or trajectory timestep, the resulting feature vector shall always have exactly 12 elements (one per sensor), regardless of how many sensors actually reported readings or the order in which readings arrived.

**Validates: Requirements 4.1, 4.3, 4.4, 5.3**

### Property 2: RSSI-to-distance monotonicity

For any two RSSI values where rssi_a > rssi_b (stronger signal), the estimated distance from rssi_a shall be strictly less than the estimated distance from rssi_b, given the same path loss parameters.

**Validates: Requirements 7.1**

### Property 3: Weighted centroid within sensor convex hull

For any set of sensor positions and positive weights, the weighted centroid position shall lie within the convex hull of the sensor positions used in the calculation.

**Validates: Requirements 7.2**

### Property 4: Euclidean error non-negativity and correctness

For any predicted position and actual position, the computed Euclidean error shall be non-negative (>= 0), and shall equal zero if and only if the predicted and actual positions are identical.

**Validates: Requirements 11.1, 11.2**

### Property 5: Sliding window output length

For any sequence of N timestep features and window size W where N >= W, the number of output sequences shall equal exactly N - W + 1.

**Validates: Requirements 6.1**

### Property 6: Timestamp ordering preservation

For any trajectory with monotonically increasing input timestamps, after time-window aggregation, the resulting timestep features shall maintain monotonically increasing timestamps.

**Validates: Requirements 5.4, 3.3**

### Property 7: Model save/load round-trip

For any trained XGBoost or LSTM model, saving to disk and loading back shall produce predictions identical (within floating-point tolerance) to the original model on the same input data.

**Validates: Requirements 9.4, 10.6**

### Property 8: LSTM input/output shape consistency

For any valid input tensor of shape (batch, seq_len, 12) where batch > 0 and seq_len > 0, the LSTM model shall produce output of shape (batch, 2).

**Validates: Requirements 10.7**

### Property 9: HST filename position extraction

For any valid `.mbd` filename matching the pattern `{sensor}_{x}_{y}_{z}.mbd`, parsing the filename shall extract the correct floating-point x, y, z coordinates.

**Validates: Requirements 2.1**
