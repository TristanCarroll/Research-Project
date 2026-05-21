# Implementation Plan: BLE Fingerprinting XGBoost

## Overview

This plan implements an indoor location prediction pipeline using BLE RSSI fingerprinting with XGBoost regression. The implementation follows a modular pipeline architecture: parsing → feature engineering → training → prediction → evaluation → visualization. Each task builds incrementally on previous steps, with property-based tests validating correctness properties from the design.

## Tasks

- [x] 1. Set up project structure and dependencies
  - [x] 1.1 Create `pyproject.toml` with project metadata and dependencies
    - Define project name `ble_fingerprinting`, Python >=3.10
    - Add dependencies: pandas, numpy, xgboost, matplotlib, scikit-learn
    - Add dev dependencies: pytest, hypothesis, pytest-cov
    - Configure pytest settings (testpaths, markers)
    - _Requirements: All (project foundation)_

  - [x] 1.2 Create package structure with `__init__.py` files
    - Create `ble_fingerprinting/__init__.py` with package version
    - Create `ble_fingerprinting/tests/__init__.py`
    - Create `ble_fingerprinting/tests/conftest.py` with shared fixtures
    - _Requirements: All (project foundation)_

- [x] 2. Implement configuration module
  - [x] 2.1 Create `ble_fingerprinting/config.py` with constants and dataclasses
    - Implement `AntennaConfig` enum with MONOPOLE, FS_LWA, COMBINED values
    - Implement `HyperParams` dataclass with defaults (n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8)
    - Implement `PipelineConfig` dataclass with data_dir, output_dir, model_dir, hyperparams, missing_rssi_default, plot_dpi
    - Define constants: VALID_BEACONS, VALID_CHANNELS, MONOPOLE_BEACONS, FS_LWA_BEACONS, TEST_DAYS, FURNITURE_DAYS
    - _Requirements: 3.3, 3.4, 3.5, 4.3, 7.4_

- [x] 3. Implement data parser module
  - [x] 3.1 Create `ble_fingerprinting/data_parser.py` with data classes and row parsing
    - Implement `RSSIRecord`, `ReferencePointData`, and `TestDayData` dataclasses
    - Implement `parse_row(line: str) -> Optional[RSSIRecord]` that validates 4 semicolon-delimited fields, beacon_id in P1-P8, channel in {37,38,39}, RSSI in [-127,0]
    - Return None for malformed rows, log warning with filename and 1-based row number
    - _Requirements: 1.3, 1.4, 2.4, 2.5_

  - [x] 3.2 Implement calibration file parsing in `data_parser.py`
    - Implement `extract_calibration_coords(filename: str) -> tuple[int, int]` using regex on pattern `Calibration_x_{x}_y_{y}_21112023.txt`
    - Implement `parse_calibration_dir(dir_path: Path) -> List[ReferencePointData]` that reads all matching files, extracts coords from filenames, parses all rows
    - Raise `FileNotFoundError` if directory doesn't exist or no matching files found
    - _Requirements: 1.1, 1.2, 1.5, 1.6_

  - [x] 3.3 Implement test file parsing in `data_parser.py`
    - Implement `extract_test_metadata(filename: str) -> tuple[int, int, int, str]` extracting (day, x, y, variant) from patterns `Test_D{day}_x_{x}_y_{y}_{date}.txt` and `Test_D{day}_x_{x}_y_{y}_{date}_WF.txt`
    - Implement `parse_test_dir(dir_path: Path) -> TestDayData` that reads all 130 test files, extracts metadata, parses rows
    - Raise `ValueError` if fewer than 130 matching files found
    - Label each dataset with variant "standard" or "with_furniture" based on `_WF` suffix
    - _Requirements: 2.1, 2.2, 2.3, 2.6, 2.7, 2.8_

  - [ ]* 3.4 Write property tests for data parser
    - **Property 1: Filename Parsing Round-Trip** — For any valid (x, y) in [-10, 10] and day number, constructing and parsing calibration/test filenames recovers original coordinates, day, and variant
    - **Property 2: Row Parsing Round-Trip** — For any valid RSSIRecord, formatting as semicolon string and parsing recovers original fields
    - **Property 3: Invalid Rows Are Rejected** — For any string with wrong field count, invalid beacon_id, invalid channel, or RSSI outside [-127, 0], parse_row returns None
    - **Validates: Requirements 1.2, 1.3, 1.4, 2.2, 2.3, 2.4, 2.5, 2.7**

  - [ ]* 3.5 Write unit tests for data parser
    - Test parsing a known calibration file with expected output
    - Test negative coordinate extraction from filenames
    - Test malformed row skipping and warning logging
    - Test error raised for missing directory and empty directory
    - Test test file parsing with and without _WF suffix
    - _Requirements: 1.1–1.6, 2.1–2.8_

- [x] 4. Checkpoint - Ensure data parser tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement feature engineering module
  - [x] 5.1 Create `ble_fingerprinting/feature_engineer.py` with feature vector construction
    - Implement `FeatureVector` dataclass with x, y, and features (numpy array)
    - Implement `get_feature_names(antenna_config: AntennaConfig) -> List[str]` returning ordered feature names (e.g., 'P1_ch37')
    - Implement `compute_beacon_channel_mean(records, beacon_id, channel) -> Optional[float]` computing arithmetic mean rounded to 2 decimal places
    - Implement `engineer_features(point_data, antenna_config, missing_default) -> FeatureVector` that filters beacons by config, computes means, imputes missing with default, returns ordered feature vector
    - Feature vector length: 12 for monopole/FS-LWA, 24 for combined
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6_

  - [ ]* 5.2 Write property tests for feature engineer
    - **Property 4: Feature Vector Ordering and Dimensionality** — For any valid records covering all beacon-channel combos, vector length equals len(beacons) × 3 and ordering matches canonical sort
    - **Property 5: Missing Value Imputation** — For records with missing beacon-channel combos, those positions contain the configured default value
    - **Property 6: Mean RSSI Computation** — For any non-empty list of RSSI values in [-127, 0], computed mean equals arithmetic mean rounded to 2 decimal places
    - **Property 12: Antenna Configuration Feature Filtering** — Monopole uses only P5-P8, FS-LWA uses only P1-P4, combined uses all P1-P8
    - **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**

  - [ ]* 5.3 Write unit tests for feature engineer
    - Test feature vector with known RSSI values produces expected means
    - Test single-reading edge case (no error, uses that value)
    - Test all-missing edge case (all positions get default value)
    - Test correct feature ordering for each antenna config
    - _Requirements: 3.1–3.6_

- [x] 6. Implement XGBoost trainer module
  - [x] 6.1 Create `ble_fingerprinting/trainer.py` with model training and persistence
    - Implement `validate_hyperparams(hyperparams: HyperParams)` raising ValueError for out-of-range values
    - Implement `train_models(features, coords_x, coords_y, antenna_config, hyperparams) -> TrainingResult` training separate x/y XGBRegressor models
    - Validate: raise ValueError if fewer than 2 samples or feature dimensions don't match expected count (12 or 24)
    - Report training duration and in-sample mean Euclidean error
    - Implement `save_model(model, path)` and `load_model(path)` using XGBoost native format
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

  - [ ]* 6.2 Write property tests for trainer
    - **Property 7: Hyperparameter Validation** — For any hyperparams outside valid ranges, ValueError is raised; for valid ranges, no error
    - **Property 8: Model Serialization Round-Trip** — For any trained model and matching feature vector, save/reload produces identical predictions (within float epsilon)
    - **Validates: Requirements 4.3, 4.4**

  - [ ]* 6.3 Write unit tests for trainer
    - Test training with minimal valid data (2 samples) succeeds
    - Test ValueError raised for fewer than 2 samples
    - Test ValueError raised for wrong feature dimensions
    - Test model persistence and reload produces same predictions
    - Test training duration and in-sample error are reported
    - _Requirements: 4.1–4.6_

- [x] 7. Checkpoint - Ensure trainer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement location predictor module
  - [x] 8.1 Create `ble_fingerprinting/predictor.py` with prediction and error computation
    - Implement `compute_euclidean_error(predicted_x, predicted_y, actual_x, actual_y) -> float`
    - Implement `PredictionResult` dataclass with day, variant, antenna_config, predicted/actual arrays, and errors array
    - Implement `predict_locations(features, actual_coords, model_x, model_y, day, variant, antenna_config) -> PredictionResult`
    - Handle missing model files gracefully (log error, skip config, continue with others)
    - Raise ValueError if feature vector dimensionality doesn't match model expectation
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6_

  - [ ]* 8.2 Write property tests for predictor
    - **Property 9: Euclidean Error Computation** — For any two 2D coordinate pairs, error equals √((Δx)² + (Δy)²) and is always non-negative
    - **Property 11: Dimension Mismatch Rejection** — For any model expecting n features and vector of length ≠ n, predictor raises error
    - **Validates: Requirements 5.2, 5.6**

  - [ ]* 8.3 Write unit tests for predictor
    - Test prediction with known model and features produces expected coordinates
    - Test Euclidean error computation with known values (e.g., (0,0) to (3,4) = 5.0)
    - Test graceful handling when model file is missing
    - Test error raised for dimension mismatch
    - _Requirements: 5.1–5.6_

- [x] 9. Implement evaluator module
  - [x] 9.1 Create `ble_fingerprinting/evaluator.py` with metrics computation
    - Implement `DayMetrics` dataclass with day, antenna_config, variant, mean_error, median_error, p75_error, cdf_pairs
    - Implement `compute_cdf(errors, n_points=100) -> List[Tuple[float, float]]` computing CDF as (threshold, probability) pairs
    - Implement `compute_metrics(results: List[PredictionResult]) -> List[DayMetrics]` computing mean, median, 75th percentile per day per config
    - Implement `build_summary_table(metrics) -> pd.DataFrame` with mean/median/p75 per day per config
    - Implement `build_furniture_comparison(metrics) -> pd.DataFrame` comparing standard vs with_furniture for days 15, 22, 29, 51, 94
    - Skip test days with no predictions, log warning
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

  - [ ]* 9.2 Write property tests for evaluator
    - **Property 10: CDF Monotonicity and Bounds** — For any non-empty error array, CDF is monotonically non-decreasing, starts ≥ 0, ends at 1.0, and CDF(t) equals proportion of errors ≤ t
    - **Validates: Requirements 6.5**

  - [ ]* 9.3 Write unit tests for evaluator
    - Test metrics computation with known error arrays
    - Test CDF computation produces correct (threshold, probability) pairs
    - Test summary table structure and values
    - Test furniture comparison table for applicable days
    - Test skipping of missing test days with warning
    - _Requirements: 6.1–6.6_

- [x] 10. Implement visualizer module
  - [x] 10.1 Create `ble_fingerprinting/visualizer.py` with plot generation functions
    - Implement `plot_temporal_degradation(metrics, output_path, dpi)` — line plot of mean error vs days since calibration, one series per antenna config
    - Implement `plot_cdf(metrics, output_path, dpi)` — CDF plot with error on x-axis, cumulative probability on y-axis, per config per day
    - Implement `plot_furniture_comparison(metrics, output_path, dpi)` — bar chart comparing standard vs with_furniture grouped by day
    - Implement `plot_scatter_predictions(results, output_path, dpi)` — scatter plot of predicted vs actual positions per config
    - All plots include axis labels with units, descriptive title, and legend
    - Save as PNG at configured DPI (minimum 150)
    - Create output directory if it doesn't exist
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

  - [ ]* 10.2 Write unit tests for visualizer
    - Test that each plot function creates a PNG file at the specified path
    - Test that output directory is created if missing
    - Test that generated PNGs have correct DPI (≥150)
    - Test that plots contain expected elements (title, labels, legend)
    - _Requirements: 7.1–7.7_

- [x] 11. Checkpoint - Ensure all module tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement pipeline orchestration
  - [x] 12.1 Create `ble_fingerprinting/pipeline.py` with end-to-end orchestration
    - Implement `run_pipeline(config: PipelineConfig)` that orchestrates the full flow:
      1. Parse calibration data from `config.data_dir / "Calibration_21112023"`
      2. Engineer features for all three antenna configs
      3. Train models for each config, save to `config.model_dir`
      4. For each test day directory, parse test data, engineer features, predict locations
      5. Compute evaluation metrics across all days and configs
      6. Generate all visualizations to `config.output_dir`
      7. Print summary tables to console
    - Wire all modules together with proper error handling
    - Support running individual pipeline stages via CLI arguments
    - _Requirements: 1.1–7.7 (full pipeline integration)_

  - [x] 12.2 Create `main.py` entry point script at package root
    - Parse command-line arguments for data_dir, output_dir, model_dir, and optional hyperparameters
    - Construct `PipelineConfig` from arguments with sensible defaults
    - Call `run_pipeline(config)` and handle top-level exceptions with user-friendly messages
    - _Requirements: All (entry point)_

  - [ ]* 12.3 Write integration test for full pipeline
    - Create a small synthetic dataset (5 reference points, 3 beacons, 10 samples each)
    - Run full pipeline end-to-end on synthetic data
    - Verify model files are created, predictions are generated, plots are saved
    - Verify metrics are within reasonable bounds
    - _Requirements: All (integration validation)_

- [x] 13. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The pipeline processes 130 reference points across a 7m × 5m grid with coordinates ranging from approximately (-5, -6) to (5, 6)
- All modules use Python's standard `logging` module for warnings and errors
- XGBoost models are persisted using the native `.json` format for portability

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2"] },
    { "id": 1, "tasks": ["2.1"] },
    { "id": 2, "tasks": ["3.1"] },
    { "id": 3, "tasks": ["3.2", "3.3"] },
    { "id": 4, "tasks": ["3.4", "3.5"] },
    { "id": 5, "tasks": ["5.1"] },
    { "id": 6, "tasks": ["5.2", "5.3"] },
    { "id": 7, "tasks": ["6.1"] },
    { "id": 8, "tasks": ["6.2", "6.3"] },
    { "id": 9, "tasks": ["8.1"] },
    { "id": 10, "tasks": ["8.2", "8.3"] },
    { "id": 11, "tasks": ["9.1"] },
    { "id": 12, "tasks": ["9.2", "9.3"] },
    { "id": 13, "tasks": ["10.1"] },
    { "id": 14, "tasks": ["10.2"] },
    { "id": 15, "tasks": ["12.1"] },
    { "id": 16, "tasks": ["12.2", "12.3"] }
  ]
}
```
