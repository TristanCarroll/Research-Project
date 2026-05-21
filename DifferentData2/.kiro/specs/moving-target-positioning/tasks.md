# Implementation Plan: Moving Target Position Estimation

## Overview

This plan implements a BLE-based moving target positioning system that compares three approaches (trilateration, XGBoost, LSTM) on the TETAM dataset. The implementation is in Python using PyTorch for the LSTM component. Tasks build incrementally from project setup through data parsing, feature engineering, model implementation, evaluation, and visualization.

## Tasks

- [x] 1. Project setup and configuration
  - [x] 1.1 Create project structure and pyproject.toml
    - Create `pyproject.toml` with dependencies: numpy>=1.24, pandas>=2.0, xgboost>=2.0, torch>=2.0, scikit-learn>=1.3, matplotlib>=3.7, scipy>=1.10, pytest>=7.0, hypothesis>=6.0
    - Create directory structure: `src/moving_target/`, `src/moving_target/models/`, `tests/`, `output/`, `models/`
    - Create `src/moving_target/__init__.py` and `src/moving_target/models/__init__.py`
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

  - [x] 1.2 Implement Config Parser (`src/moving_target/config.py`)
    - Define `SensorPosition`, `RoomParams`, and `PipelineConfig` dataclasses
    - Implement `load_config()` that parses `cnf/tetam.dev` (JSON after "Dongles:" prefix) and `cnf/tetam.par` (JSON)
    - Extract 12 sensor MACs with (x, y, z) positions and names
    - Extract room limits from tetam.par
    - Define canonical `SENSOR_ORDER` list (sorted by sensor name for consistency)
    - Raise descriptive errors on missing/malformed files
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

  - [ ]* 1.3 Write unit tests for Config Parser
    - Test parsing of tetam.dev format with known sensor data
    - Test parsing of tetam.par format
    - Test error handling for missing files and malformed content
    - Test canonical sensor ordering consistency
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [x] 2. Data parsing
  - [x] 2.1 Implement HST Parser (`src/moving_target/data_parser.py` — static data)
    - Define `RSSIReading` and `StaticPoint` dataclasses
    - Implement `parse_hst_file()` to parse a single `.mbd` file (extract position from filename, readings from content)
    - Implement `parse_hst_directory()` to parse all `.mbd` files in a `set_N/` directory and group by (x, y) position
    - Handle malformed lines with warning + skip
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [x] 2.2 Implement TRK Parser (`src/moving_target/data_parser.py` — trajectory data)
    - Define `TrajectoryPoint` and `Trajectory` dataclasses
    - Implement `parse_trk_combined_file()` to parse `*_all_sensors.mbd` files (fields: timestamp, sensor_mac, beacon_mac, rssi, x, y, z, ...orientation)
    - Implement `discover_trajectories()` to find all `*_all_sensors.mbd` files in `trk/`
    - Return data ordered by timestamp
    - Skip empty trajectory files with warning
    - _Requirements: 3.1, 3.2, 3.3, 3.4_

  - [ ]* 2.3 Write property tests for data parsing
    - **Property 9: HST filename position extraction** — For any valid filename `{sensor}_{x}_{y}_{z}.mbd`, parsing extracts correct coordinates
    - **Validates: Requirements 2.1**
    - Also test: TRK line parsing extracts all fields correctly for any valid line format
    - _Requirements: 2.1, 3.1_

  - [ ]* 2.4 Write unit tests for data parsing
    - Test HST parsing with sample .mbd content
    - Test TRK parsing with sample trajectory content
    - Test grouping by position across multiple sensor files
    - Test malformed line handling
    - _Requirements: 2.2, 2.3, 2.4, 3.2, 3.3, 3.4_

- [x] 3. Feature engineering
  - [x] 3.1 Implement static feature builder (`src/moving_target/feature_engineer.py`)
    - Define `StaticFeatureVector`, `TimestepFeature`, `SequenceFeature` dataclasses
    - Implement `build_static_features()`: aggregate RSSI readings per position into mean RSSI per sensor, fill missing with -100.0
    - Maintain canonical sensor ordering from config
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [x] 3.2 Implement timestep aggregator
    - Implement `build_timestep_features()`: group trajectory readings into time windows (default 0.5s), take latest reading per sensor per window
    - Produce 12-element feature vector per window with ground truth position
    - Preserve monotonic timestamp ordering
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [x] 3.3 Implement sliding window builder
    - Implement `build_sequence_features()`: create sliding windows of configurable length from timestep features
    - Target = position of last timestep in window
    - Return empty list when input length < window size
    - _Requirements: 6.1, 6.2, 6.3_

  - [ ]* 3.4 Write property tests for feature engineering
    - **Property 1: Feature vector dimensionality invariant** — output always has exactly 12 elements regardless of input
    - **Validates: Requirements 4.1, 4.3, 4.4, 5.3**
    - **Property 5: Sliding window output length** — N timesteps with window W produces N-W+1 sequences
    - **Validates: Requirements 6.1**
    - **Property 6: Timestamp ordering preservation** — monotonic input timestamps produce monotonic output timestamps
    - **Validates: Requirements 5.4, 3.3**
    - _Requirements: 4.1, 4.3, 5.3, 5.4, 6.1_

- [x] 4. Checkpoint — Ensure data layer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Trilateration model
  - [x] 5.1 Implement weighted centroid trilateration (`src/moving_target/models/trilateration.py`)
    - Define `TrilaterationConfig` and `TrilaterationResult` dataclasses
    - Implement `rssi_to_distance()` using log-distance path loss model
    - Implement `weighted_centroid()` using inverse-square distance weighting
    - Implement `predict_weighted_centroid()` for all timesteps, excluding missing sensors and skipping timesteps with < 3 valid sensors
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [x] 5.2 Implement least-squares trilateration
    - Implement `predict_least_squares()` using scipy.optimize.least_squares
    - Use room center as initial guess
    - Exclude missing sensors from optimization
    - Fall back to weighted centroid on convergence failure
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

  - [ ]* 5.3 Write property tests for trilateration
    - **Property 2: RSSI-to-distance monotonicity** — stronger RSSI always produces shorter distance
    - **Validates: Requirements 7.1**
    - **Property 3: Weighted centroid within sensor convex hull** — result lies within convex hull of active sensors
    - **Validates: Requirements 7.2**
    - _Requirements: 7.1, 7.2_

  - [ ]* 5.4 Write unit tests for trilateration
    - Test RSSI-to-distance with known values
    - Test weighted centroid with symmetric sensor layout
    - Test missing sensor exclusion
    - Test least-squares fallback behavior
    - _Requirements: 7.3, 7.4, 8.1, 8.4_

- [x] 6. XGBoost model
  - [x] 6.1 Implement XGBoost model (`src/moving_target/models/xgboost_model.py`)
    - Define `XGBoostConfig` and `XGBoostResult` dataclasses
    - Implement `train_xgboost()`: fit separate x/y regressors on static features, validate on set_2
    - Implement `predict_xgboost()`: predict (x, y) per timestep feature vector
    - Implement `save_xgboost()` and `load_xgboost()` using joblib
    - Report validation error after training
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [ ]* 6.2 Write property tests for XGBoost model
    - **Property 7: Model save/load round-trip** — save then load produces identical predictions
    - **Validates: Requirements 9.4**
    - _Requirements: 9.4_

- [x] 7. LSTM model
  - [x] 7.1 Implement LSTM architecture (`src/moving_target/models/lstm_model.py`)
    - Define `LSTMConfig` and `PositionLSTM(nn.Module)` class
    - LSTM layers with configurable hidden_size, num_layers, dropout
    - Fully connected output head: hidden_size → 32 → 2
    - Forward pass: input (batch, seq_len, 12) → output (batch, 2)
    - _Requirements: 10.1, 10.7_

  - [x] 7.2 Implement LSTM pre-training on static data
    - Implement `pretrain_lstm()`: create synthetic sequences from static calibration data (repeat single feature vector to fill sequence length)
    - Train on hst/set_1, validate on hst/set_2
    - Use MSE loss and Adam optimizer
    - _Requirements: 10.2_

  - [x] 7.3 Implement LSTM fine-tuning on trajectory data
    - Implement `finetune_lstm()`: train on sliding window sequences from trajectory data
    - Split trajectories into train/test (7/2 default)
    - Apply early stopping when validation loss increases for 10 consecutive epochs
    - Restore best model weights on early stop
    - _Requirements: 10.3, 10.4, 10.5_

  - [x] 7.4 Implement LSTM prediction and persistence
    - Implement `predict_lstm()`: batch inference on sequence features
    - Implement `save_lstm()` and `load_lstm()` for model state dict persistence
    - _Requirements: 10.6, 10.7_

  - [ ]* 7.5 Write property tests for LSTM model
    - **Property 8: LSTM input/output shape consistency** — (batch, seq_len, 12) input produces (batch, 2) output
    - **Validates: Requirements 10.7**
    - **Property 7: Model save/load round-trip** — save then load produces identical predictions (LSTM variant)
    - **Validates: Requirements 10.6**
    - _Requirements: 10.6, 10.7_

- [x] 8. Checkpoint — Ensure all model tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Evaluator
  - [x] 9.1 Implement Evaluator (`src/moving_target/evaluator.py`)
    - Define `ModelMetrics` and `ComparisonResult` dataclasses
    - Implement `compute_euclidean_errors()`: per-point L2 distance between predicted and actual
    - Implement `compute_metrics()`: mean, median, 90th percentile, max error
    - Implement `build_comparison()`: aggregate metrics across trajectories per model
    - Format comparison as summary table (dict or DataFrame)
    - _Requirements: 11.1, 11.2, 11.3, 11.4_

  - [ ]* 9.2 Write property tests for Evaluator
    - **Property 4: Euclidean error non-negativity and correctness** — error >= 0, equals 0 iff positions identical
    - **Validates: Requirements 11.1, 11.2**
    - _Requirements: 11.1_

- [x] 10. Visualizer
  - [x] 10.1 Implement Visualizer (`src/moving_target/visualizer.py`)
    - Implement `plot_trajectory_comparison()`: overlay all model predictions vs ground truth with sensor markers and room boundaries
    - Implement `plot_cdf_comparison()`: CDF of positioning error for all models
    - Implement `plot_error_over_time()`: error magnitude vs time per trajectory
    - Implement `plot_summary_bar_chart()`: grouped bar chart of mean/median/p90 per model
    - Save all plots to output directory with configurable DPI
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6_

- [x] 11. Pipeline orchestrator and CLI
  - [x] 11.1 Implement Pipeline (`src/moving_target/pipeline.py`)
    - Implement `run_pipeline()`: orchestrate config → parse → features → train/load → predict → evaluate → visualize
    - Support `--retrain` flag to force retraining vs loading saved models
    - Handle single trajectory failures gracefully (log and continue)
    - Print summary comparison table to stdout
    - _Requirements: 13.1, 13.3, 13.4, 13.5_

  - [x] 11.2 Implement CLI entry point (`src/moving_target/__main__.py`)
    - Use argparse with arguments: `--dataset-dir`, `--output-dir`, `--model-dir`, `--retrain`
    - Set sensible defaults (dataset-dir = `./Position-Annotated-BLE-RSSI-Dataset`, output-dir = `./output`, model-dir = `./models`)
    - Wire to `run_pipeline()`
    - _Requirements: 13.2_

- [x] 12. Final checkpoint — Ensure full pipeline runs end-to-end
  - Ensure all tests pass, ask the user if questions arise.
  - Run the full pipeline on the dataset and verify output files are generated.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- The implementation language is Python throughout, with PyTorch for the LSTM component
- The dataset is located at `Position-Annotated-BLE-RSSI-Dataset/` relative to the project root
