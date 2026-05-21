# Design Document: BLE Fingerprinting XGBoost

## Overview

This system implements an indoor location prediction pipeline using BLE (Bluetooth Low Energy) RSSI fingerprinting with XGBoost regression. The pipeline ingests raw RSSI measurements from 8 BLE beacons across 3 advertising channels, engineers feature vectors from mean signal strengths, trains separate XGBoost regressors for x and y coordinate prediction, and evaluates temporal degradation of positioning accuracy over 94 days post-calibration.

The system supports three antenna configurations (monopole-only, FS-LWA-only, combined) and compares standard conditions against environments with furniture changes. Results are presented through statistical summaries and publication-quality visualizations.

### Key Design Decisions

1. **Separate x/y models**: XGBoost regressors are trained independently for each axis rather than using multi-output regression, allowing per-axis hyperparameter tuning and simpler model persistence.
2. **Mean RSSI aggregation**: Raw samples are reduced to per-beacon-channel means before training, producing compact fingerprint vectors (12 or 24 features depending on configuration).
3. **Modular pipeline**: Each stage (parsing → feature engineering → training → prediction → evaluation → visualization) is an independent module with well-defined interfaces, enabling isolated testing and reuse.

## Architecture

```mermaid
graph TD
    A[Raw Data Files] --> B[Data Parser]
    B --> C[Parsed Records]
    C --> D[Feature Engineer]
    D --> E[Feature Vectors + Labels]
    E --> F[XGBoost Trainer]
    F --> G[Trained Models]
    E --> H[Location Predictor]
    G --> H
    H --> I[Predictions + Errors]
    I --> J[Evaluator]
    J --> K[Summary Tables]
    J --> L[Visualizations]
```

### Package Structure

```
ble_fingerprinting/
├── __init__.py
├── config.py              # Constants, paths, hyperparameter defaults
├── data_parser.py         # Calibration and test file parsing
├── feature_engineer.py    # RSSI aggregation and feature vector construction
├── trainer.py             # XGBoost model training and persistence
├── predictor.py           # Location prediction from trained models
├── evaluator.py           # Error metrics and statistical summaries
├── visualizer.py          # Plot generation (line, CDF, bar, scatter)
├── pipeline.py            # End-to-end orchestration
└── tests/
    ├── __init__.py
    ├── test_data_parser.py
    ├── test_feature_engineer.py
    ├── test_trainer.py
    ├── test_predictor.py
    ├── test_evaluator.py
    └── conftest.py        # Shared fixtures and generators
```

## Components and Interfaces

### 1. Config Module (`config.py`)

Centralizes all constants and configurable parameters.

```python
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

class AntennaConfig(Enum):
    MONOPOLE = "monopole"       # P5, P6, P7, P8
    FS_LWA = "fs_lwa"          # P1, P2, P3, P4
    COMBINED = "combined"       # P1-P8

@dataclass
class HyperParams:
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8

@dataclass
class PipelineConfig:
    data_dir: Path
    output_dir: Path
    model_dir: Path
    hyperparams: HyperParams = field(default_factory=HyperParams)
    missing_rssi_default: float = -100.0
    plot_dpi: int = 150

VALID_BEACONS = [f"P{i}" for i in range(1, 9)]
VALID_CHANNELS = [37, 38, 39]
MONOPOLE_BEACONS = ["P5", "P6", "P7", "P8"]
FS_LWA_BEACONS = ["P1", "P2", "P3", "P4"]
TEST_DAYS = [1, 8, 15, 22, 29, 51, 86, 94]
FURNITURE_DAYS = [15, 22, 29, 51, 94]
```

### 2. Data Parser (`data_parser.py`)

```python
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

@dataclass
class RSSIRecord:
    timestamp: str
    beacon_id: str
    channel: int
    rssi: int

@dataclass
class ReferencePointData:
    x: int
    y: int
    records: List[RSSIRecord]

@dataclass
class TestDayData:
    day: int
    variant: str  # "standard" or "with_furniture"
    points: List[ReferencePointData]

def parse_calibration_dir(dir_path: Path) -> List[ReferencePointData]:
    """Parse all calibration files from directory. Raises FileNotFoundError if no valid files."""
    ...

def parse_test_dir(dir_path: Path) -> TestDayData:
    """Parse all test files from a single test day directory. Raises ValueError if < 130 files."""
    ...

def parse_row(line: str) -> Optional[RSSIRecord]:
    """Parse a single semicolon-delimited row. Returns None if malformed."""
    ...

def extract_calibration_coords(filename: str) -> tuple[int, int]:
    """Extract (x, y) from calibration filename pattern."""
    ...

def extract_test_metadata(filename: str) -> tuple[int, int, int, str]:
    """Extract (day, x, y, variant) from test filename pattern."""
    ...
```

### 3. Feature Engineer (`feature_engineer.py`)

```python
import numpy as np
from typing import List

@dataclass
class FeatureVector:
    x: int
    y: int
    features: np.ndarray  # Shape: (n_features,) where n_features is 12 or 24

def engineer_features(
    point_data: ReferencePointData,
    antenna_config: AntennaConfig,
    missing_default: float = -100.0
) -> FeatureVector:
    """Transform RSSI records into a feature vector for the given antenna config."""
    ...

def compute_beacon_channel_mean(
    records: List[RSSIRecord],
    beacon_id: str,
    channel: int
) -> Optional[float]:
    """Compute mean RSSI for a specific beacon-channel pair. Returns None if no records."""
    ...

def get_feature_names(antenna_config: AntennaConfig) -> List[str]:
    """Return ordered list of feature names (e.g., 'P1_ch37', 'P1_ch38', ...)."""
    ...
```

### 4. XGBoost Trainer (`trainer.py`)

```python
from pathlib import Path
import xgboost as xgb
import numpy as np

@dataclass
class TrainingResult:
    model_x: xgb.XGBRegressor
    model_y: xgb.XGBRegressor
    training_duration_seconds: float
    in_sample_mean_error_meters: float
    antenna_config: AntennaConfig

def train_models(
    features: np.ndarray,       # Shape: (n_samples, n_features)
    coords_x: np.ndarray,      # Shape: (n_samples,)
    coords_y: np.ndarray,      # Shape: (n_samples,)
    antenna_config: AntennaConfig,
    hyperparams: HyperParams
) -> TrainingResult:
    """Train x and y XGBoost regressors. Raises ValueError if < 2 samples or wrong dimensions."""
    ...

def save_model(model: xgb.XGBRegressor, path: Path) -> None:
    """Persist trained model to disk using XGBoost native format."""
    ...

def load_model(path: Path) -> xgb.XGBRegressor:
    """Load persisted model from disk. Raises FileNotFoundError if missing."""
    ...

def validate_hyperparams(hyperparams: HyperParams) -> None:
    """Validate hyperparameters are within acceptable ranges. Raises ValueError if not."""
    ...
```

### 5. Location Predictor (`predictor.py`)

```python
import numpy as np

@dataclass
class PredictionResult:
    day: int
    variant: str
    antenna_config: AntennaConfig
    predicted_x: np.ndarray    # Shape: (n_samples,)
    predicted_y: np.ndarray    # Shape: (n_samples,)
    actual_x: np.ndarray       # Shape: (n_samples,)
    actual_y: np.ndarray       # Shape: (n_samples,)
    errors: np.ndarray         # Shape: (n_samples,) Euclidean distances in meters

def predict_locations(
    features: np.ndarray,
    actual_coords: np.ndarray,  # Shape: (n_samples, 2)
    model_x: xgb.XGBRegressor,
    model_y: xgb.XGBRegressor,
    day: int,
    variant: str,
    antenna_config: AntennaConfig
) -> PredictionResult:
    """Generate predictions and compute per-sample Euclidean errors."""
    ...

def compute_euclidean_error(
    predicted_x: float, predicted_y: float,
    actual_x: float, actual_y: float
) -> float:
    """Compute Euclidean distance between predicted and actual coordinates."""
    ...
```

### 6. Evaluator (`evaluator.py`)

```python
import numpy as np
from typing import Dict, List, Tuple

@dataclass
class DayMetrics:
    day: int
    antenna_config: AntennaConfig
    variant: str
    mean_error: float
    median_error: float
    p75_error: float
    cdf_pairs: List[Tuple[float, float]]  # (error_threshold, cumulative_probability)

def compute_metrics(results: List[PredictionResult]) -> List[DayMetrics]:
    """Compute summary metrics for all prediction results."""
    ...

def compute_cdf(errors: np.ndarray, n_points: int = 100) -> List[Tuple[float, float]]:
    """Compute CDF as (threshold, probability) pairs from error array."""
    ...

def build_summary_table(metrics: List[DayMetrics]) -> pd.DataFrame:
    """Build summary DataFrame with mean/median/p75 per day per config."""
    ...

def build_furniture_comparison(metrics: List[DayMetrics]) -> pd.DataFrame:
    """Build comparison DataFrame for standard vs with_furniture conditions."""
    ...
```

### 7. Visualizer (`visualizer.py`)

```python
from pathlib import Path
import matplotlib.pyplot as plt

def plot_temporal_degradation(
    metrics: List[DayMetrics],
    output_path: Path,
    dpi: int = 150
) -> None:
    """Line plot: mean error vs days since calibration, one series per antenna config."""
    ...

def plot_cdf(
    metrics: List[DayMetrics],
    output_path: Path,
    dpi: int = 150
) -> None:
    """CDF plot: error (x) vs cumulative probability (y), per config per day."""
    ...

def plot_furniture_comparison(
    metrics: List[DayMetrics],
    output_path: Path,
    dpi: int = 150
) -> None:
    """Bar chart: mean error standard vs with_furniture, grouped by day."""
    ...

def plot_scatter_predictions(
    results: List[PredictionResult],
    output_path: Path,
    dpi: int = 150
) -> None:
    """Scatter plot: predicted vs actual positions per antenna config."""
    ...
```

## Data Models

### Raw Data Format

Each data file contains semicolon-delimited rows:
```
{timestamp};{beacon_id};{channel};{RSSI}
```

Example: `01700578241618;P8;37;-32`

- **timestamp**: Numeric string (millisecond epoch)
- **beacon_id**: One of P1–P8
- **channel**: One of 37, 38, 39
- **RSSI**: Integer in range [-127, 0] dBm

### Feature Vector Structure

For the combined system (24 features), ordered by beacon ascending then channel ascending:

| Index | Feature Name |
|-------|-------------|
| 0     | P1_ch37     |
| 1     | P1_ch38     |
| 2     | P1_ch39     |
| 3     | P2_ch37     |
| ...   | ...         |
| 21    | P7_ch39     |
| 22    | P8_ch37     |
| 23    | P8_ch38     |
| 24    | P8_ch39     |

For monopole (12 features): P5_ch37 through P8_ch39
For FS-LWA (12 features): P1_ch37 through P4_ch39

### Calibration Data Flow

```mermaid
graph LR
    A[130 files x ~800 rows] -->|parse| B[130 ReferencePointData]
    B -->|aggregate means| C[130 FeatureVectors]
    C -->|split by config| D[3 training sets]
    D -->|train| E[6 XGBoost models]
```

Each calibration point has ~100 samples × 8 beacons × 3 channels ≈ 2400 rows per file, yielding ~800 rows per channel cycle.

### Test Data Flow

```mermaid
graph LR
    A[130 files x ~80 rows per day] -->|parse| B[130 ReferencePointData]
    B -->|aggregate means| C[130 FeatureVectors per day]
    C -->|predict| D[130 predictions per day per config]
    D -->|evaluate| E[Error metrics per day per config]
```

Each test point has ~10 samples × 8 beacons × 3 channels ≈ 240 rows per file.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Filename Parsing Round-Trip

*For any* valid integer pair (x, y) where x ∈ [-10, 10] and y ∈ [-10, 10], and any valid day number, constructing a calibration filename `Calibration_x_{x}_y_{y}_21112023.txt` or test filename `Test_D{day}_x_{x}_y_{y}_{date}.txt` (with or without `_WF` suffix) and then parsing it should recover the original (x, y) coordinates, day number, and variant tag.

**Validates: Requirements 1.2, 2.2, 2.3, 2.7**

### Property 2: Row Parsing Round-Trip

*For any* valid RSSI record (timestamp as numeric string, beacon_id ∈ {P1..P8}, channel ∈ {37, 38, 39}, RSSI ∈ [-127, 0]), formatting it as a semicolon-delimited string and then parsing it should recover the original fields exactly.

**Validates: Requirements 1.3, 2.4**

### Property 3: Invalid Rows Are Rejected

*For any* string that either does not contain exactly 4 semicolon-delimited fields, or contains a beacon_id not in {P1..P8}, or a channel not in {37, 38, 39}, or an RSSI outside [-127, 0], the parser should return None (skip the row) without raising an exception.

**Validates: Requirements 1.4, 2.5**

### Property 4: Feature Vector Ordering and Dimensionality

*For any* set of valid RSSI records covering all beacon-channel combinations and any antenna configuration, the resulting feature vector should have length equal to `len(beacons) × 3` and the feature at index `i` should correspond to the beacon-channel pair at position `i` in the canonical ordering (beacon ascending, then channel ascending).

**Validates: Requirements 3.2, 3.3, 3.4**

### Property 5: Missing Value Imputation

*For any* set of RSSI records where one or more beacon-channel combinations have zero readings, the resulting feature vector should contain the configured default value (e.g., -100 dBm) at the positions corresponding to those missing combinations, and all other positions should contain the computed mean of available readings.

**Validates: Requirements 3.5**

### Property 6: Mean RSSI Computation

*For any* non-empty list of RSSI integer values in [-127, 0], the computed mean for a beacon-channel pair should equal the arithmetic mean of those values rounded to two decimal places.

**Validates: Requirements 3.1**

### Property 7: Hyperparameter Validation

*For any* hyperparameter set where n_estimators ∉ [1, 10000], or max_depth ∉ [1, 20], or learning_rate ∉ [0.001, 1.0], or subsample ∉ [0.1, 1.0], the trainer should raise a ValueError. Conversely, for any hyperparameter set within all valid ranges, no validation error should be raised.

**Validates: Requirements 4.3**

### Property 8: Model Serialization Round-Trip

*For any* trained XGBoost model and any valid feature vector of matching dimensionality, saving the model to disk and reloading it should produce predictions identical to the original in-memory model (within floating-point epsilon).

**Validates: Requirements 4.4**

### Property 9: Euclidean Error Computation

*For any* two 2D coordinate pairs (predicted_x, predicted_y) and (actual_x, actual_y), the computed positioning error should equal √((predicted_x - actual_x)² + (predicted_y - actual_y)²), and should always be non-negative.

**Validates: Requirements 4.5, 5.2**

### Property 10: CDF Monotonicity and Bounds

*For any* non-empty array of positioning errors, the computed CDF should be monotonically non-decreasing, start at a value ≥ 0, and end at exactly 1.0. Additionally, for any error threshold t, the CDF value at t should equal the proportion of errors ≤ t.

**Validates: Requirements 6.5**

### Property 11: Dimension Mismatch Rejection

*For any* trained model expecting n features and any feature vector of length ≠ n, the predictor should raise an error indicating the dimensionality mismatch without producing a prediction.

**Validates: Requirements 5.6**

### Property 12: Antenna Configuration Feature Filtering

*For any* complete set of RSSI records covering all 8 beacons, selecting the monopole configuration should produce features using only P5–P8 data, and selecting FS-LWA should produce features using only P1–P4 data. The combined configuration should use all P1–P8 data. No data from excluded beacons should influence the output.

**Validates: Requirements 3.3, 3.4**

## Error Handling

| Scenario | Module | Behavior |
|----------|--------|----------|
| Directory does not exist | Data Parser | Raise `FileNotFoundError` with descriptive message |
| No matching files in directory | Data Parser | Raise `FileNotFoundError` indicating no valid files found |
| Fewer than 130 test files | Data Parser | Raise `ValueError` with found vs expected count |
| Malformed data row | Data Parser | Skip row, log warning with filename and 1-based row number |
| Missing beacon-channel data | Feature Engineer | Impute with configurable default (-100 dBm) |
| Fewer than 2 training samples | Trainer | Raise `ValueError` before training |
| Feature dimension mismatch (training) | Trainer | Raise `ValueError` with expected vs actual dimensions |
| Hyperparameters out of range | Trainer | Raise `ValueError` identifying the invalid parameter |
| Model file not found | Predictor | Log error, skip configuration, continue with others |
| Feature dimension mismatch (prediction) | Predictor | Raise `ValueError` with expected vs actual dimensions |
| No predictions for a test day | Evaluator | Skip day in output, log warning |
| Output directory missing | Visualizer | Create directory before saving |

All errors use Python's standard logging module at WARNING level for skipped rows and ERROR level for configuration failures. Critical failures that prevent pipeline continuation raise exceptions.

## Testing Strategy

### Unit Tests (pytest)

Unit tests cover specific examples, edge cases, and integration points:

- **Data Parser**: Parse known sample files, verify correct extraction. Test edge cases: empty files, files with all-invalid rows, filenames with negative coordinates.
- **Feature Engineer**: Verify feature vector construction with known RSSI values. Test single-reading edge case, all-missing edge case.
- **Trainer**: Verify model produces predictions after training with minimal valid data. Test validation errors for bad hyperparameters and insufficient data.
- **Predictor**: Verify error computation with known coordinate pairs. Test graceful handling of missing model files.
- **Evaluator**: Verify metric computation with known error arrays. Test empty input handling.
- **Visualizer**: Verify plot files are created, are valid PNGs, and have correct DPI.

### Property-Based Tests (Hypothesis)

Property-based tests validate universal correctness properties using the [Hypothesis](https://hypothesis.readthedocs.io/) library for Python.

**Configuration:**
- Minimum 100 examples per property test (`@settings(max_examples=100)`)
- Each test tagged with a comment referencing the design property
- Tag format: `# Feature: ble-fingerprinting-xgboost, Property {N}: {title}`

**Properties to implement:**
1. Filename parsing round-trip (Property 1)
2. Row parsing round-trip (Property 2)
3. Invalid rows are rejected (Property 3)
4. Feature vector ordering and dimensionality (Property 4)
5. Missing value imputation (Property 5)
6. Mean RSSI computation (Property 6)
7. Hyperparameter validation (Property 7)
8. Model serialization round-trip (Property 8)
9. Euclidean error computation (Property 9)
10. CDF monotonicity and bounds (Property 10)
11. Dimension mismatch rejection (Property 11)
12. Antenna configuration feature filtering (Property 12)

### Integration Tests

End-to-end pipeline tests using a small subset of real data:
- Parse → Engineer → Train → Predict → Evaluate full pipeline
- Verify output files are generated correctly
- Verify metrics are within reasonable bounds for known data

### Test Dependencies

```
pytest>=7.0
hypothesis>=6.0
pytest-cov>=4.0
```
