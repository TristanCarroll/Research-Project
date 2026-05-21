# Requirements Document

## Introduction

This feature implements an XGBoost-based indoor location prediction system using BLE (Bluetooth Low Energy) fingerprinting data. The system parses RSSI measurements from 8 BLE beacons (4 monopole antenna beacons and 4 Frequency-Scanned Leaky Wave Antenna beacons) collected across a 7m x 5m indoor basement area. It trains regression models to predict 2D coordinates (x, y) from RSSI fingerprints and evaluates temporal degradation of positioning accuracy across test days spanning 1 to 94 days after calibration, including environmental changes (furniture placement).

## Glossary

- **Data_Parser**: The module responsible for reading and parsing raw BLE RSSI data files into structured records
- **Feature_Engineer**: The module responsible for transforming parsed RSSI records into feature vectors suitable for model training
- **XGBoost_Trainer**: The module responsible for training XGBoost regression models on calibration fingerprint data
- **Location_Predictor**: The module responsible for predicting (x, y) coordinates from RSSI feature vectors using trained models
- **Evaluator**: The module responsible for computing positioning error metrics and generating performance reports
- **RSSI**: Received Signal Strength Indicator, measured in negative dBm values
- **Calibration_Data**: RSSI measurements collected at 130 reference points with 100 samples per point on the calibration day
- **Test_Data**: RSSI measurements collected at 130 reference points with 10 samples per point on subsequent test days
- **Monopole_System**: The set of 4 BLE beacons (P5, P6, P7, P8) equipped with monopole antennas
- **FS_LWA_System**: The set of 4 BLE beacons (P1/P2 for FS LWA1, P3/P4 for FS LWA2) equipped with dual-port Frequency-Scanned Leaky Wave Antennas
- **Combined_System**: The full set of all 8 BLE beacons (P1-P8) used together
- **Fingerprint**: A vector of RSSI values from multiple beacons and channels representing a location signature
- **Reference_Point**: A known (x, y) coordinate in the indoor space where RSSI measurements were collected
- **Positioning_Error**: The Euclidean distance between predicted and actual (x, y) coordinates, measured in meters

## Requirements

### Requirement 1: Parse Calibration Data Files

**User Story:** As a researcher, I want to parse calibration RSSI data files into structured records, so that I can use them for model training.

#### Acceptance Criteria

1. WHEN a calibration data directory path is provided, THE Data_Parser SHALL read all files matching the filename pattern `Calibration_x_{x}_y_{y}_21112023.txt` from the directory
2. WHEN a calibration file is read, THE Data_Parser SHALL extract the (x, y) integer coordinates from the filename pattern `Calibration_x_{x}_y_{y}_21112023.txt`, where x and y may be negative values
3. WHEN a calibration file is read, THE Data_Parser SHALL parse each row as exactly 4 semicolon-delimited fields: timestamp (numeric string), beacon_id (one of P1 through P8), channel (one of 37, 38, or 39), and RSSI (integer in the range -127 to 0 dBm)
4. IF a row does not contain exactly 4 semicolon-delimited fields, or any field fails its validation constraint defined in criterion 3, THEN THE Data_Parser SHALL skip that row and log a warning containing the filename and 1-based row number
5. IF the provided directory path does not exist or contains no files matching the expected filename pattern, THEN THE Data_Parser SHALL raise an error indicating that no valid calibration files were found
6. WHEN all calibration files are parsed, THE Data_Parser SHALL produce a structured dataset where each record contains the reference point coordinates (x, y) from the filename and the associated parsed fields (timestamp, beacon_id, channel, RSSI) from every valid row in that file

### Requirement 2: Parse Test Data Files

**User Story:** As a researcher, I want to parse test RSSI data files for each test day, so that I can evaluate model performance over time.

#### Acceptance Criteria

1. WHEN a test data directory path is provided, THE Data_Parser SHALL read all 130 test text files from the directory
2. WHEN a standard test file is read, THE Data_Parser SHALL extract the day number and (x, y) coordinates from the filename pattern `Test_D{day}_x_{x}_y_{y}_{date}.txt`
3. WHEN a "with furniture" test file is read, THE Data_Parser SHALL extract the day number and (x, y) coordinates from the filename pattern `Test_D{day}_x_{x}_y_{y}_{date}_WF.txt`
4. WHEN a test file is read, THE Data_Parser SHALL parse each semicolon-delimited row into fields: timestamp, beacon_id (P1-P8), channel (37, 38, or 39), and RSSI (negative dBm integer)
5. IF a test file contains malformed rows, THEN THE Data_Parser SHALL skip the malformed rows and log a warning with the filename and row number
6. THE Data_Parser SHALL support loading test data from all available test days: 1, 8, 15, 22, 29, 51, 86, and 94
7. THE Data_Parser SHALL label each parsed test dataset with a variant tag of either "standard" or "with_furniture" based on the presence of the `_WF` suffix in the filename, where "with furniture" variants are available for days 15, 22, 29, 51, and 94
8. IF a test data directory contains fewer than 130 text files matching the expected filename pattern, THEN THE Data_Parser SHALL raise an error indicating the number of files found versus the 130 expected

### Requirement 3: Engineer RSSI Feature Vectors

**User Story:** As a researcher, I want to transform raw RSSI records into feature vectors, so that I can train machine learning models on structured input.

#### Acceptance Criteria

1. WHEN parsed RSSI records for a reference point are provided, THE Feature_Engineer SHALL compute the arithmetic mean of RSSI values (in dBm) for each beacon-channel combination, producing a floating-point result rounded to two decimal places
2. WHEN parsed RSSI records for a reference point are provided, THE Feature_Engineer SHALL produce a feature vector with one feature per beacon-channel pair ordered by beacon identifier ascending (P1–P8) and then by channel ascending (37, 38, 39), yielding 24 features for the combined system
3. WHERE the monopole-only antenna system is selected, THE Feature_Engineer SHALL produce feature vectors using beacons P5, P6, P7, and P8 only (4 beacons x 3 channels = 12 features), ordered by beacon identifier ascending then channel ascending
4. WHERE the FS-LWA-only antenna system is selected, THE Feature_Engineer SHALL produce feature vectors using beacons P1, P2, P3, and P4 only (4 beacons x 3 channels = 12 features), ordered by beacon identifier ascending then channel ascending
5. IF a beacon-channel combination has no RSSI readings for a reference point, THEN THE Feature_Engineer SHALL impute the missing value using a configurable default value within the range -120 dBm to 0 dBm (default: -100 dBm)
6. IF a beacon-channel combination has fewer than 2 RSSI readings for a reference point, THEN THE Feature_Engineer SHALL include the single available reading as the mean value for that beacon-channel pair without raising an error

### Requirement 4: Train XGBoost Location Models

**User Story:** As a researcher, I want to train XGBoost regression models on calibration fingerprints, so that I can predict indoor locations from RSSI data.

#### Acceptance Criteria

1. WHEN calibration feature vectors and corresponding (x, y) coordinates are provided, THE XGBoost_Trainer SHALL train separate XGBoost regression models for x-coordinate and y-coordinate prediction, producing 6 models total (2 axes x 3 antenna configurations)
2. THE XGBoost_Trainer SHALL train three model configurations: one using monopole-only features (12 features), one using FS-LWA-only features (12 features), and one using combined features from all 8 beacons (24 features)
3. WHEN training is initiated, THE XGBoost_Trainer SHALL accept configurable hyperparameters including: number of estimators (default: 100, range: 1 to 10000), maximum tree depth (default: 6, range: 1 to 20), learning rate (default: 0.1, range: 0.001 to 1.0), and subsample ratio (default: 0.8, range: 0.1 to 1.0)
4. WHEN training completes, THE XGBoost_Trainer SHALL persist each trained model to disk such that a persisted model can be reloaded and produce identical predictions to the in-memory model for the same input feature vectors
5. WHEN training completes, THE XGBoost_Trainer SHALL report training duration in seconds and in-sample mean Euclidean positioning error in meters (computed as the average Euclidean distance between predicted and actual coordinates across all calibration reference points)
6. IF fewer than 2 calibration feature vectors are provided or the feature vector dimensions do not match the expected count for the selected antenna configuration, THEN THE XGBoost_Trainer SHALL raise an error indicating the validation failure and not produce any model files

### Requirement 5: Predict Locations from Test Data

**User Story:** As a researcher, I want to predict (x, y) locations from test RSSI fingerprints, so that I can evaluate positioning accuracy.

#### Acceptance Criteria

1. WHEN test feature vectors are provided, THE Location_Predictor SHALL load the corresponding trained XGBoost models and produce predicted (x, y) coordinates as floating-point meter values for each test sample
2. WHEN predictions are generated for a reference point, THE Location_Predictor SHALL compute the Euclidean positioning error in meters between each predicted coordinate and the known reference point coordinate for every test sample individually
3. THE Location_Predictor SHALL generate predictions for each test day (1, 8, 15, 22, 29, 51, 86, and 94 days after calibration) independently, producing a separate set of results per day that associates each prediction with its test day identifier, antenna configuration, and reference point coordinate
4. THE Location_Predictor SHALL generate predictions using each of the three antenna system configurations (monopole, FS-LWA, combined) independently, using the matching trained model and corresponding feature vector dimensionality (12 features for monopole-only, 12 features for FS-LWA-only, 24 features for combined)
5. IF a trained model file cannot be loaded for a requested antenna configuration, THEN THE Location_Predictor SHALL report an error message indicating the missing model and skip prediction for that configuration without affecting other configurations
6. IF the dimensionality of a test feature vector does not match the expected input dimensionality of the trained model, THEN THE Location_Predictor SHALL reject the prediction request and report an error message indicating the mismatch

### Requirement 6: Evaluate Temporal Degradation

**User Story:** As a researcher, I want to evaluate how positioning accuracy degrades over time, so that I can understand the temporal stability of BLE fingerprinting.

#### Acceptance Criteria

1. WHEN predictions for all test days are available, THE Evaluator SHALL compute the mean positioning error (in meters) for each test day for each antenna system configuration (monopole, FS-LWA, combined)
2. WHEN predictions for all test days are available, THE Evaluator SHALL compute the median positioning error and 75th percentile error (in meters) for each test day for each antenna system configuration (monopole, FS-LWA, combined)
3. WHEN evaluation completes, THE Evaluator SHALL produce a summary table showing mean, median, and 75th percentile positioning error per test day (1, 8, 15, 22, 29, 51, 86, 94) per antenna system configuration
4. WHEN evaluation completes, THE Evaluator SHALL produce a summary table showing mean, median, and 75th percentile positioning error for standard versus "with furniture" conditions side-by-side for each applicable test day (15, 22, 29, 51, 94) per antenna system configuration
5. WHEN evaluation completes, THE Evaluator SHALL report the cumulative distribution function (CDF) of positioning errors as a set of (error threshold in meters, cumulative probability) pairs for each test day and antenna configuration
6. IF predictions for a test day are unavailable or contain fewer than 1 predicted position, THEN THE Evaluator SHALL skip that test day in the evaluation output and log a warning indicating the missing test day

### Requirement 7: Generate Performance Visualizations

**User Story:** As a researcher, I want to visualize positioning performance results, so that I can present findings in my research.

#### Acceptance Criteria

1. WHEN evaluation results are available, THE Evaluator SHALL generate a line plot showing mean positioning error (y-axis, in meters) versus days since calibration (x-axis, values: 1, 8, 15, 22, 29, 51, 86, 94) with one labeled series per antenna system configuration (monopole, FS-LWA, combined)
2. WHEN evaluation results are available, THE Evaluator SHALL generate CDF plots of positioning error with the x-axis representing error in meters (starting at 0) and the y-axis representing cumulative probability (0 to 1), with one labeled curve per antenna system configuration per test day
3. WHEN evaluation results are available, THE Evaluator SHALL generate a bar chart comparing mean error between standard and "with furniture" conditions, grouped by test day (days 15, 22, 29, 51, 94) with separate bars for each condition within each day
4. WHEN evaluation results are available, THE Evaluator SHALL save all generated plots as PNG image files with a minimum resolution of 150 DPI in a configurable output directory
5. IF the configured output directory does not exist, THEN THE Evaluator SHALL create the directory before saving plot files
6. WHEN evaluation results are available, THE Evaluator SHALL generate a scatter plot of predicted versus actual positions for each antenna system configuration, plotting x and y coordinates in meters with distinct markers distinguishing predicted from actual positions
7. THE Evaluator SHALL include axis labels with units (meters for distance, days for time), a descriptive title, and a legend identifying each data series on every generated plot
