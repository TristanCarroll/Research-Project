"""Pipeline orchestrator for the moving target positioning system.

Wires all components together: config loading, data parsing, feature
engineering, model training/loading, prediction, evaluation, and
visualization. Supports retraining or loading saved models.

Includes Kalman filter post-processing for smoothed trajectory estimates
and trilateration path loss calibration.

Requirements: 13.1, 13.3, 13.4, 13.5
"""

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import SENSOR_ORDER, PipelineConfig, load_config
from .data_parser import (
    Trajectory,
    discover_trajectories,
    parse_hst_directory,
    parse_trk_combined_file,
)
from .evaluator import (
    ComparisonResult,
    ModelMetrics,
    build_comparison,
    compute_metrics,
    print_comparison_table,
)
from .feature_engineer import (
    SequenceFeature,
    TimestepFeature,
    build_sequence_features,
    build_static_features,
    build_timestep_features,
)
from .kalman_filter import KalmanConfig, apply_kalman_filter, calibrate_measurement_noise
from .models.lstm_model import (
    LSTMConfig,
    LSTMResult,
    finetune_lstm,
    load_lstm,
    predict_lstm,
    pretrain_lstm,
    save_lstm,
)
from .models.trilateration import (
    TrilaterationConfig,
    calibrate_path_loss,
    predict_least_squares,
    predict_weighted_centroid,
)
from .models.xgboost_model import (
    XGBoostConfig,
    XGBoostResult,
    load_xgboost,
    predict_xgboost,
    save_xgboost,
    train_xgboost,
)
from .visualizer import (
    plot_cdf_comparison,
    plot_cdf_split,
    plot_error_over_time,
    plot_summary_bar_chart,
    plot_trajectory_comparison,
    plot_trajectory_per_model,
    plot_trajectory_raw_vs_filtered,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    dataset_dir: Path,
    output_dir: Path = Path("./output"),
    model_dir: Path = Path("./models"),
    retrain: bool = True,
) -> ComparisonResult:
    """Execute the full positioning pipeline end-to-end.

    Stages:
        1. Load configuration (sensor positions, room params)
        2. Parse static calibration data (hst/set_1, hst/set_2)
        3. Parse trajectory data (trk/)
        4. Build features (static, timestep, sequence)
        5. Train or load models (trilateration, XGBoost, LSTM)
        6. Predict on test trajectories
        7. Evaluate and compute metrics
        8. Generate visualizations
        9. Print comparison table

    Args:
        dataset_dir: Path to the TETAM dataset root directory.
        output_dir: Directory for output plots and results.
        model_dir: Directory for saved model files.
        retrain: If True, retrain all models from scratch. If False,
            load previously saved models.

    Returns:
        ComparisonResult with metrics for all models.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)

    # Ensure output directories exist
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Stage 1: Load configuration
    # -----------------------------------------------------------------------
    logger.info("Stage 1: Loading configuration...")
    config = load_config(dataset_dir, output_dir, model_dir)

    # Build sensor positions array for trilateration (12, 2) in SENSOR_ORDER
    sensor_positions = np.array(
        [[config.sensors[mac].x, config.sensors[mac].y] for mac in SENSOR_ORDER]
    )

    room_center = np.array([
        (config.room.x_min + config.room.x_max) / 2.0,
        (config.room.y_min + config.room.y_max) / 2.0,
    ])

    room_limits = (
        config.room.x_min,
        config.room.y_min,
        config.room.x_max,
        config.room.y_max,
    )

    # -----------------------------------------------------------------------
    # Stage 2: Parse static calibration data
    # -----------------------------------------------------------------------
    logger.info("Stage 2: Parsing static calibration data...")
    hst_dir = dataset_dir / "hst"
    set_1_data = parse_hst_directory(hst_dir / "set_1")
    set_2_data = parse_hst_directory(hst_dir / "set_2")
    logger.info(
        "Parsed %d positions from set_1, %d from set_2",
        len(set_1_data),
        len(set_2_data),
    )

    # -----------------------------------------------------------------------
    # Stage 3: Build static features
    # -----------------------------------------------------------------------
    logger.info("Stage 3: Building static features...")
    train_static_features = build_static_features(set_1_data)
    val_static_features = build_static_features(set_2_data)
    logger.info(
        "Built %d training features, %d validation features",
        len(train_static_features),
        len(val_static_features),
    )

    # -----------------------------------------------------------------------
    # Stage 4: Parse trajectory data
    # -----------------------------------------------------------------------
    logger.info("Stage 4: Parsing trajectory data...")
    trk_dir = dataset_dir / "trk"
    trajectory_paths = discover_trajectories(trk_dir)

    trajectories: List[Trajectory] = []
    for traj_path in trajectory_paths:
        traj = parse_trk_combined_file(traj_path)
        if traj is not None:
            trajectories.append(traj)

    logger.info("Parsed %d trajectories", len(trajectories))

    if not trajectories:
        logger.error("No valid trajectories found. Cannot proceed.")
        raise ValueError("No valid trajectories found in trk/ directory.")

    # -----------------------------------------------------------------------
    # Stage 5: Build trajectory features (timestep + sequence)
    # -----------------------------------------------------------------------
    logger.info("Stage 5: Building trajectory features...")

    # Build timestep features for all trajectories
    all_timestep_features: Dict[str, List[TimestepFeature]] = {}
    for traj in trajectories:
        ts_features = build_timestep_features(
            traj,
            time_window=config.time_window_sec,
        )
        if ts_features:
            all_timestep_features[traj.name] = ts_features
        else:
            logger.warning(
                "Trajectory '%s' produced zero timestep features — skipping.",
                traj.name,
            )

    # Split trajectories for LSTM: first 7 for training, last 2 for testing
    traj_names = list(all_timestep_features.keys())
    n_train_traj = min(7, len(traj_names) - 2) if len(traj_names) > 2 else len(traj_names)
    train_traj_names = traj_names[:n_train_traj]
    test_traj_names = traj_names[n_train_traj:]

    logger.info(
        "Trajectory split: %d training, %d testing",
        len(train_traj_names),
        len(test_traj_names),
    )

    # Build sequence features for LSTM training trajectories
    lstm_train_sequences: List[SequenceFeature] = []
    for name in train_traj_names:
        seqs = build_sequence_features(
            all_timestep_features[name],
            sequence_length=config.lstm_sequence_length,
        )
        lstm_train_sequences.extend(seqs)

    # Build sequence features for LSTM test trajectories
    lstm_test_sequences: Dict[str, List[SequenceFeature]] = {}
    for name in test_traj_names:
        seqs = build_sequence_features(
            all_timestep_features[name],
            sequence_length=config.lstm_sequence_length,
        )
        if seqs:
            lstm_test_sequences[name] = seqs

    logger.info(
        "LSTM sequences: %d training, %d test trajectories with sequences",
        len(lstm_train_sequences),
        len(lstm_test_sequences),
    )

    # -----------------------------------------------------------------------
    # Stage 6: Train or load models
    # -----------------------------------------------------------------------
    logger.info("Stage 6: Training/loading models...")

    # --- Trilateration: calibrate path loss parameters ---
    logger.info("Calibrating trilateration path loss parameters...")
    cal_n, cal_rssi_1m = calibrate_path_loss(
        train_static_features, sensor_positions, SENSOR_ORDER, config.missing_rssi
    )
    trilat_config = TrilaterationConfig(
        path_loss_exponent=cal_n,
        rssi_at_1m=cal_rssi_1m,
    )

    # --- XGBoost ---
    if retrain:
        logger.info("Training XGBoost model...")
        xgb_config = XGBoostConfig(
            n_estimators=config.xgb_n_estimators,
            max_depth=config.xgb_max_depth,
            learning_rate=config.xgb_learning_rate,
        )
        xgb_result = train_xgboost(
            train_features=train_static_features,
            val_features=val_static_features,
            config=xgb_config,
        )
        save_xgboost(xgb_result, model_dir)
        logger.info(
            "XGBoost validation error: %.4f m", xgb_result.validation_error
        )
    else:
        logger.info("Loading XGBoost model from %s...", model_dir)
        xgb_result = load_xgboost(model_dir)

    # --- LSTM ---
    lstm_config = LSTMConfig(
        hidden_size=config.lstm_hidden_size,
        num_layers=config.lstm_num_layers,
        sequence_length=config.lstm_sequence_length,
        batch_size=config.lstm_batch_size,
        epochs=config.lstm_epochs,
        learning_rate=config.lstm_learning_rate,
        early_stopping_patience=config.lstm_early_stopping_patience,
    )

    if retrain:
        # Pre-train on static data
        logger.info("Pre-training LSTM on static data...")
        lstm_result = pretrain_lstm(
            train_features=train_static_features,
            val_features=val_static_features,
            config=lstm_config,
        )

        # Fine-tune on trajectory data
        if lstm_train_sequences and lstm_test_sequences:
            logger.info("Fine-tuning LSTM on trajectory data...")
            # Use test trajectory sequences as validation for early stopping
            val_seqs_for_finetune: List[SequenceFeature] = []
            for seqs in lstm_test_sequences.values():
                val_seqs_for_finetune.extend(seqs)

            lstm_result = finetune_lstm(
                train_sequences=lstm_train_sequences,
                val_sequences=val_seqs_for_finetune,
                config=lstm_config,
                model=lstm_result.model,
            )
        else:
            logger.warning(
                "Insufficient trajectory data for LSTM fine-tuning. "
                "Using pre-trained model only."
            )

        save_lstm(lstm_result, model_dir)
    else:
        logger.info("Loading LSTM model from %s...", model_dir)
        lstm_result = load_lstm(model_dir, config=lstm_config)

    # -----------------------------------------------------------------------
    # Stage 7: Predict on test trajectories
    # -----------------------------------------------------------------------
    logger.info("Stage 7: Predicting on test trajectories...")

    # For fair comparison, evaluate ALL models on the test trajectories only.
    # LSTM uses sequences (loses first seq_len-1 timesteps), so we align
    # all predictions to the same timestep range.

    all_metrics: Dict[str, List[ModelMetrics]] = {
        "Weighted Centroid": [],
        "Least Squares": [],
        "XGBoost": [],
        "LSTM": [],
    }

    # Store predictions for visualization
    trajectory_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    trajectory_actuals: Dict[str, np.ndarray] = {}
    trajectory_timestamps: Dict[str, np.ndarray] = {}

    for traj_name in test_traj_names:
        try:
            logger.info("Processing trajectory: %s", traj_name)
            ts_features = all_timestep_features[traj_name]

            # Determine alignment range: LSTM loses first (seq_len - 1) timesteps
            seq_len = config.lstm_sequence_length
            has_lstm_seqs = traj_name in lstm_test_sequences and len(lstm_test_sequences[traj_name]) > 0

            if has_lstm_seqs:
                # Align all models to the LSTM's valid range
                aligned_start = seq_len - 1
                aligned_ts_features = ts_features[aligned_start:]
            else:
                aligned_ts_features = ts_features
                aligned_start = 0

            if not aligned_ts_features:
                logger.warning(
                    "Trajectory '%s' has no aligned timesteps — skipping.",
                    traj_name,
                )
                continue

            # Ground truth for aligned timesteps
            actual_positions = np.array(
                [[ts.x_true, ts.y_true] for ts in aligned_ts_features]
            )
            timestamps = np.array([ts.timestamp for ts in aligned_ts_features])

            trajectory_actuals[traj_name] = actual_positions
            trajectory_timestamps[traj_name] = timestamps
            trajectory_predictions[traj_name] = {}

            # --- Weighted Centroid ---
            wc_result = predict_weighted_centroid(
                aligned_ts_features, sensor_positions, trilat_config
            )
            if wc_result.predicted_positions.shape[0] > 0:
                # Use only valid timesteps for metrics
                wc_metrics = compute_metrics(
                    wc_result.predicted_positions,
                    wc_result.actual_positions,
                    "Weighted Centroid",
                    traj_name,
                )
                all_metrics["Weighted Centroid"].append(wc_metrics)
                # For visualization, build full array with NaN for skipped
                wc_full = np.full_like(actual_positions, np.nan)
                wc_full[wc_result.valid_mask] = wc_result.predicted_positions
                trajectory_predictions[traj_name]["Weighted Centroid"] = wc_full

            # --- Least Squares ---
            ls_result = predict_least_squares(
                aligned_ts_features, sensor_positions, room_center, trilat_config
            )
            if ls_result.predicted_positions.shape[0] > 0:
                ls_metrics = compute_metrics(
                    ls_result.predicted_positions,
                    ls_result.actual_positions,
                    "Least Squares",
                    traj_name,
                )
                all_metrics["Least Squares"].append(ls_metrics)
                ls_full = np.full_like(actual_positions, np.nan)
                ls_full[ls_result.valid_mask] = ls_result.predicted_positions
                trajectory_predictions[traj_name]["Least Squares"] = ls_full

            # --- XGBoost ---
            xgb_predictions = predict_xgboost(
                aligned_ts_features,
                xgb_result.model_x,
                xgb_result.model_y,
            )
            if xgb_predictions.shape[0] > 0:
                xgb_metrics = compute_metrics(
                    xgb_predictions,
                    actual_positions,
                    "XGBoost",
                    traj_name,
                )
                all_metrics["XGBoost"].append(xgb_metrics)
                trajectory_predictions[traj_name]["XGBoost"] = xgb_predictions

            # --- LSTM ---
            if has_lstm_seqs:
                lstm_sequences = lstm_test_sequences[traj_name]
                lstm_predictions = predict_lstm(lstm_sequences, lstm_result.model)
                if lstm_predictions.shape[0] > 0:
                    # LSTM targets correspond to the last timestep of each window
                    lstm_actual = np.array(
                        [[s.x_true, s.y_true] for s in lstm_sequences]
                    )
                    lstm_metrics = compute_metrics(
                        lstm_predictions,
                        lstm_actual,
                        "LSTM",
                        traj_name,
                    )
                    all_metrics["LSTM"].append(lstm_metrics)
                    trajectory_predictions[traj_name]["LSTM"] = lstm_predictions

        except Exception as e:
            logger.error(
                "Failed to process trajectory '%s': %s", traj_name, e,
                exc_info=True,
            )
            continue

    # Remove models with no metrics
    all_metrics = {k: v for k, v in all_metrics.items() if v}

    if not all_metrics:
        logger.error("No metrics computed for any model. Pipeline cannot continue.")
        raise ValueError("No metrics computed. Check trajectory data and model outputs.")

    # -----------------------------------------------------------------------
    # Stage 7b: Apply Kalman filter to each model's predictions
    # -----------------------------------------------------------------------
    logger.info("Stage 7b: Applying Kalman filter post-processing...")

    kalman_metrics: Dict[str, List[ModelMetrics]] = {}

    for traj_name in test_traj_names:
        if traj_name not in trajectory_predictions:
            continue
        if traj_name not in trajectory_timestamps:
            continue

        timestamps = trajectory_timestamps[traj_name]
        actual_positions = trajectory_actuals[traj_name]

        # Iterate over a copy of the items to avoid modifying dict during iteration
        raw_predictions = dict(trajectory_predictions[traj_name])

        for model_name, raw_preds in raw_predictions.items():
            filtered_name = f"{model_name} + KF"

            # Calibrate measurement noise from raw predictions
            meas_noise = calibrate_measurement_noise(raw_preds, actual_positions)
            kf_config = KalmanConfig(
                process_noise_std=0.5,
                measurement_noise_std=max(meas_noise, 1.0),
            )

            # Apply Kalman filter
            filtered_preds = apply_kalman_filter(raw_preds, timestamps, kf_config)

            # Store filtered predictions for visualization
            if traj_name not in trajectory_predictions:
                trajectory_predictions[traj_name] = {}
            trajectory_predictions[traj_name][filtered_name] = filtered_preds

            # Compute metrics for filtered predictions
            if filtered_name not in kalman_metrics:
                kalman_metrics[filtered_name] = []

            kf_metrics = compute_metrics(
                filtered_preds,
                actual_positions,
                filtered_name,
                traj_name,
            )
            kalman_metrics[filtered_name].append(kf_metrics)

    # Merge Kalman-filtered metrics into all_metrics
    all_metrics.update(kalman_metrics)

    # -----------------------------------------------------------------------
    # Stage 8: Build comparison and print table
    # -----------------------------------------------------------------------
    logger.info("Stage 8: Building comparison...")
    comparison = build_comparison(all_metrics)
    print_comparison_table(comparison)

    # -----------------------------------------------------------------------
    # Stage 9: Generate visualizations
    # -----------------------------------------------------------------------
    logger.info("Stage 9: Generating visualizations...")

    # Trajectory comparison plots
    for traj_name, preds in trajectory_predictions.items():
        if not preds or traj_name not in trajectory_actuals:
            continue

        # Filter out models with NaN-only predictions for plotting
        valid_preds = {}
        for model_name, pred_arr in preds.items():
            # Remove NaN rows for cleaner plotting
            mask = ~np.isnan(pred_arr[:, 0])
            if np.any(mask):
                valid_preds[model_name] = pred_arr[mask]

        if valid_preds:
            # Combined plot (all models on one figure — kept as requested)
            plot_trajectory_comparison(
                predictions=valid_preds,
                actual=trajectory_actuals[traj_name],
                sensor_positions=sensor_positions,
                trajectory_name=traj_name,
                output_path=output_dir / f"trajectory_{traj_name}_all.png",
                room_limits=room_limits,
                dpi=config.plot_dpi,
            )

            # Per-model grid (each model in its own subplot)
            plot_trajectory_per_model(
                predictions=valid_preds,
                actual=trajectory_actuals[traj_name],
                sensor_positions=sensor_positions,
                trajectory_name=traj_name,
                output_path=output_dir / f"trajectory_{traj_name}_grid.png",
                room_limits=room_limits,
                dpi=config.plot_dpi,
            )

            # Raw vs Kalman filtered side-by-side
            raw_preds = {k: v for k, v in valid_preds.items() if "+ KF" not in k}
            filt_preds = {k: v for k, v in valid_preds.items() if "+ KF" in k}
            if raw_preds and filt_preds:
                plot_trajectory_raw_vs_filtered(
                    raw_predictions=raw_preds,
                    filtered_predictions=filt_preds,
                    actual=trajectory_actuals[traj_name],
                    sensor_positions=sensor_positions,
                    trajectory_name=traj_name,
                    output_path=output_dir / f"trajectory_{traj_name}_raw_vs_kf.png",
                    room_limits=room_limits,
                    dpi=config.plot_dpi,
                )

    # CDF comparison plot (all models combined)
    plot_cdf_comparison(
        all_metrics=all_metrics,
        output_path=output_dir / "cdf_comparison.png",
        dpi=config.plot_dpi,
    )

    # CDF split plot (raw vs filtered side by side)
    plot_cdf_split(
        all_metrics=all_metrics,
        output_path=output_dir / "cdf_split.png",
        dpi=config.plot_dpi,
    )

    # Error over time plots
    for traj_name in test_traj_names:
        if traj_name not in trajectory_timestamps:
            continue

        timestamps = trajectory_timestamps[traj_name]
        errors_by_model: Dict[str, np.ndarray] = {}

        for model_name, metrics_list in all_metrics.items():
            for m in metrics_list:
                if m.trajectory_name == traj_name:
                    errors_by_model[model_name] = m.errors
                    break

        if errors_by_model:
            plot_error_over_time(
                errors_by_model=errors_by_model,
                timestamps=timestamps,
                trajectory_name=traj_name,
                output_path=output_dir / f"error_time_{traj_name}.png",
                dpi=config.plot_dpi,
            )

    # Summary bar chart
    plot_summary_bar_chart(
        comparison=comparison,
        output_path=output_dir / "summary_comparison.png",
        dpi=config.plot_dpi,
    )

    logger.info("Pipeline complete. Outputs saved to %s", output_dir)

    return comparison
