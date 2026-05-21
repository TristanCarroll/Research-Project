# Requirements Document

## Introduction

This document specifies the requirements for a BLE-based moving target position estimation system. The system parses RSSI data from the TETAM dataset (12 fixed sensors in a ~20.7m × 17.6m room), engineers features, trains/applies three positioning models (trilateration, XGBoost, LSTM), evaluates their accuracy, and produces comparative visualizations. The implementation uses Python with PyTorch for the LSTM component.

## Glossary

- **Config_Parser**: The module responsible for loading sensor positions, room parameters, and pipeline configuration from the `cnf/` directory
- **HST_Parser**: The module responsible for parsing static calibration `.mbd` files from `hst/` directories
- **TRK_Parser**: The module responsible for parsing trajectory `.mbd` files from the `trk/` directory
- **Feature_Engineer**: The module responsible for transforming raw RSSI readings into feature vectors
- **Trilateration_Model**: The positioning model that uses RSSI-to-distance conversion with weighted centroid or least-squares methods
- **XGBoost_Model**: The machine learning model using gradient boosted trees for per-timestep position regression
- **LSTM_Model**: The PyTorch-based sequence model that leverages temporal RSSI patterns for position estimation
- **Evaluator**: The module responsible for computing positioning error metrics
- **Visualizer**: The module responsible for generating comparison plots and trajectory visualizations
- **Pipeline**: The orchestrator module that wires all components into an end-to-end workflow
- **RSSI**: Received Signal Strength Indicator, measured in dBm
- **Feature_Vector**: A numpy array of shape (12,) containing one RSSI value per sensor in canonical order
- **Timestep_Feature**: A feature vector associated with a specific time window and ground truth position
- **Sequence_Feature**: A sliding window of consecutive timestep features for LSTM input
- **Euclidean_Error**: The straight-line distance in meters between a predicted position and the ground truth position

## Requirements

### Requirement 1: Configuration Parsing

**User Story:** As a researcher, I want to load sensor positions and room parameters from the dataset configuration files, so that the pipeline has correct spatial references for all computations.

#### Acceptance Criteria

1. WHEN the Config_Parser reads `tetam.dev`, THE Config_Parser SHALL extract all 12 sensor MAC addresses with their (x, y, z) positions and human-readable names
2. WHEN the Config_Parser reads `tetam.par`, THE Config_Parser SHALL extract the room boundary limits as (x_min, y_min, x_max, y_max)
3. THE Config_Parser SHALL provide a canonical ordered list of sensor MACs for consistent feature vector construction
4. IF a configuration file is missing or malformed, THEN THE Config_Parser SHALL raise a descriptive error indicating which file and what parsing issue occurred

### Requirement 2: Static Data Parsing (HST)

**User Story:** As a researcher, I want to parse static calibration data from `.mbd` files, so that I can build training datasets for the ML models.

#### Acceptance Criteria

1. WHEN the HST_Parser encounters a file named `{sensor}_{x}_{y}_{z}.mbd`, THE HST_Parser SHALL extract the position coordinates (x, y, z) from the filename
2. WHEN the HST_Parser reads an `.mbd` file, THE HST_Parser SHALL parse each line as `timestamp,sensor_mac,beacon_mac,rssi` with comma separation
3. THE HST_Parser SHALL group all readings by unique (x, y) position across all sensor files in a set directory
4. IF a line in an `.mbd` file cannot be parsed, THEN THE HST_Parser SHALL log a warning and skip that line without failing the entire parse
5. WHEN the HST_Parser completes parsing a set directory, THE HST_Parser SHALL return structured data containing positions and their associated RSSI readings from all sensors

### Requirement 3: Trajectory Data Parsing (TRK)

**User Story:** As a researcher, I want to parse trajectory data with ground truth positions, so that I can evaluate model accuracy on moving targets.

#### Acceptance Criteria

1. WHEN the TRK_Parser reads a `*_all_sensors.mbd` file, THE TRK_Parser SHALL parse each line extracting timestamp, sensor_mac, beacon_mac, rssi, x, y, and z fields
2. THE TRK_Parser SHALL discover all `*_all_sensors.mbd` files in the `trk/` directory automatically
3. THE TRK_Parser SHALL return trajectory data ordered by timestamp
4. IF a trajectory file contains zero valid lines, THEN THE TRK_Parser SHALL log a warning and skip that trajectory

### Requirement 4: Feature Engineering — Static Features

**User Story:** As a researcher, I want to aggregate raw RSSI readings into consistent feature vectors, so that models receive uniform input regardless of which sensors reported.

#### Acceptance Criteria

1. WHEN the Feature_Engineer builds static features, THE Feature_Engineer SHALL produce one feature vector of exactly 12 elements per unique (x, y) position
2. WHEN multiple RSSI readings exist from the same sensor at the same position, THE Feature_Engineer SHALL compute the mean RSSI value for that sensor
3. WHEN a sensor has no readings for a given position, THE Feature_Engineer SHALL use a configurable missing value (default -100.0 dBm) for that sensor slot
4. THE Feature_Engineer SHALL maintain a canonical sensor ordering consistent with the Config_Parser output

### Requirement 5: Feature Engineering — Timestep Aggregation

**User Story:** As a researcher, I want to aggregate trajectory readings into per-timestep feature vectors, so that models can predict position at each time step.

#### Acceptance Criteria

1. WHEN the Feature_Engineer processes trajectory data, THE Feature_Engineer SHALL group readings into time windows of configurable duration (default 0.5 seconds)
2. WHEN multiple readings from the same sensor occur within one time window, THE Feature_Engineer SHALL use the latest reading for that sensor
3. THE Feature_Engineer SHALL produce one 12-element feature vector per time window with the associated ground truth position
4. THE Feature_Engineer SHALL preserve monotonically increasing timestamps across output timestep features

### Requirement 6: Feature Engineering — Sliding Windows

**User Story:** As a researcher, I want to create sliding window sequences from timestep features, so that the LSTM model can leverage temporal context.

#### Acceptance Criteria

1. WHEN the Feature_Engineer builds sequences from N timestep features with window size W, THE Feature_Engineer SHALL produce exactly N - W + 1 sequences
2. THE Feature_Engineer SHALL assign the ground truth position of the last timestep in each window as the sequence target
3. WHEN N is less than W, THE Feature_Engineer SHALL return an empty sequence list

### Requirement 7: Trilateration Model — Weighted Centroid Variant

**User Story:** As a researcher, I want to estimate position using inverse-distance-weighted centroid of sensor positions, so that I have a baseline traditional positioning method.

#### Acceptance Criteria

1. WHEN the Trilateration_Model converts RSSI to distance, THE Trilateration_Model SHALL use the log-distance path loss formula: d = 10^((rssi_at_1m - rssi) / (10 * n))
2. WHEN the Trilateration_Model computes weighted centroid, THE Trilateration_Model SHALL weight each sensor position by 1/distance² (inverse square of estimated distance)
3. WHEN a sensor has the missing RSSI value (-100.0), THE Trilateration_Model SHALL exclude that sensor from the weighted centroid calculation
4. IF fewer than 3 sensors have valid RSSI readings for a timestep, THEN THE Trilateration_Model SHALL skip that timestep and report it as unmeasurable

### Requirement 8: Trilateration Model — Least-Squares Variant

**User Story:** As a researcher, I want to estimate position using nonlinear least-squares trilateration, so that I can compare it against the weighted centroid approach.

#### Acceptance Criteria

1. WHEN the Trilateration_Model uses least-squares, THE Trilateration_Model SHALL minimize the sum of squared differences between estimated distances and RSSI-derived distances across all valid sensors
2. THE Trilateration_Model SHALL use the room center as the initial guess for the least-squares solver
3. WHEN a sensor has the missing RSSI value (-100.0), THE Trilateration_Model SHALL exclude that sensor from the least-squares optimization
4. IF the least-squares solver fails to converge, THEN THE Trilateration_Model SHALL fall back to the weighted centroid result for that timestep

### Requirement 9: XGBoost Model

**User Story:** As a researcher, I want to train XGBoost regressors on static calibration data, so that I can predict positions using a per-timestep ML approach.

#### Acceptance Criteria

1. WHEN the XGBoost_Model trains, THE XGBoost_Model SHALL fit separate regressors for x and y coordinates using static feature vectors as input
2. THE XGBoost_Model SHALL train on `hst/set_1` data and validate on `hst/set_2` data
3. WHEN the XGBoost_Model predicts on trajectory data, THE XGBoost_Model SHALL produce one (x, y) position per timestep feature vector
4. THE XGBoost_Model SHALL support saving and loading trained models to avoid retraining
5. THE XGBoost_Model SHALL report validation error (mean Euclidean error on set_2) after training

### Requirement 10: LSTM Model

**User Story:** As a researcher, I want to train an LSTM sequence model that leverages temporal RSSI patterns, so that I can exploit movement continuity for better position estimates.

#### Acceptance Criteria

1. THE LSTM_Model SHALL use a PyTorch LSTM architecture with configurable hidden size, number of layers, and dropout
2. WHEN the LSTM_Model pre-trains, THE LSTM_Model SHALL use static `hst/` data to learn RSSI-to-position mapping by creating synthetic single-step sequences from calibration points
3. WHEN the LSTM_Model fine-tunes, THE LSTM_Model SHALL use trajectory sliding window sequences to learn temporal dynamics
4. THE LSTM_Model SHALL split trajectories into training and test sets (default: 7 train, 2 test)
5. WHEN validation loss increases for a configurable number of consecutive epochs, THE LSTM_Model SHALL apply early stopping and restore the best model weights
6. THE LSTM_Model SHALL support saving and loading trained model state dictionaries
7. WHEN the LSTM_Model predicts, THE LSTM_Model SHALL accept sequence features of shape (batch, seq_len, 12) and output positions of shape (batch, 2)

### Requirement 11: Evaluation Metrics

**User Story:** As a researcher, I want to compute standardized positioning error metrics, so that I can objectively compare model performance.

#### Acceptance Criteria

1. THE Evaluator SHALL compute Euclidean distance error between each predicted position and its corresponding ground truth position
2. THE Evaluator SHALL report mean, median, 90th percentile, and maximum error per model per trajectory
3. THE Evaluator SHALL aggregate metrics across all trajectories to produce an overall summary per model
4. THE Evaluator SHALL produce a comparison table showing all models side-by-side with their summary metrics

### Requirement 12: Visualization

**User Story:** As a researcher, I want to generate publication-quality plots comparing model performance, so that I can include them in my research paper.

#### Acceptance Criteria

1. WHEN the Visualizer generates trajectory plots, THE Visualizer SHALL overlay predicted paths from all models against the ground truth path with sensor positions marked
2. WHEN the Visualizer generates CDF plots, THE Visualizer SHALL plot cumulative distribution of positioning error for all models on a single figure
3. WHEN the Visualizer generates error-over-time plots, THE Visualizer SHALL show error magnitude over time for each model on a per-trajectory basis
4. WHEN the Visualizer generates summary bar charts, THE Visualizer SHALL display mean, median, and 90th percentile error for all models side-by-side
5. THE Visualizer SHALL save all plots to the configured output directory with configurable DPI (default 150)
6. THE Visualizer SHALL display room boundaries and sensor positions on trajectory plots for spatial context

### Requirement 13: Pipeline Orchestration

**User Story:** As a researcher, I want a single entry point that runs the entire pipeline from data loading to visualization, so that I can reproduce results with one command.

#### Acceptance Criteria

1. THE Pipeline SHALL execute stages in order: config loading, data parsing, feature engineering, model training/loading, prediction, evaluation, visualization
2. THE Pipeline SHALL support a CLI interface with configurable dataset path, output directory, and model directory
3. WHEN the `--retrain` flag is set, THE Pipeline SHALL retrain all models from scratch; otherwise THE Pipeline SHALL load previously saved models
4. THE Pipeline SHALL produce a summary comparison table printed to stdout after evaluation completes
5. IF any single trajectory fails during evaluation, THEN THE Pipeline SHALL log the error and continue processing remaining trajectories
