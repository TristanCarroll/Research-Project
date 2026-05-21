"""End-to-end pipeline orchestration for BLE fingerprinting XGBoost system.

Wires together all modules (parsing, feature engineering, training,
prediction, evaluation, visualization) into a cohesive pipeline that
can be run end-to-end or in individual stages.
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import AntennaConfig, HyperParams, PipelineConfig, get_beacons_for_config, VALID_CHANNELS
from .data_parser import ReferencePointData, TestDayData, parse_calibration_dir, parse_test_dir
from .evaluator import DayMetrics, build_furniture_comparison, build_summary_table, compute_metrics
from .feature_engineer import FeatureVector, engineer_features
from .predictor import PredictionResult, predict_locations
from .trainer import TrainingResult, load_model, save_model, train_models
from .visualizer import (
    plot_cdf,
    plot_furniture_comparison,
    plot_scatter_predictions,
    plot_temporal_degradation,
)

logger = logging.getLogger(__name__)

# Pattern to match test day directories
_TEST_DIR_PATTERN = re.compile(r"^Test_day_\d+")


def _discover_test_dirs(data_dir: Path) -> List[Path]:
    """Discover all test day directories by scanning for folders matching 'Test_day_*'.

    Args:
        data_dir: Root data directory containing test day subdirectories.

    Returns:
        Sorted list of paths to test day directories.
    """
    test_dirs = [
        d for d in data_dir.iterdir()
        if d.is_dir() and _TEST_DIR_PATTERN.match(d.name)
    ]
    return sorted(test_dirs)


def _build_feature_matrix(
    points: List[ReferencePointData],
    antenna_config: AntennaConfig,
    missing_default: float = -100.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build feature matrix and coordinate arrays from reference point data.

    Args:
        points: List of parsed reference point data.
        antenna_config: Antenna configuration for feature selection.
        missing_default: Default RSSI value for missing beacon-channel pairs.

    Returns:
        Tuple of (features, coords_x, coords_y) as numpy arrays.
        features shape: (n_points, n_features)
        coords_x shape: (n_points,)
        coords_y shape: (n_points,)
    """
    feature_vectors: List[FeatureVector] = []
    for point in points:
        fv = engineer_features(point, antenna_config, missing_default)
        feature_vectors.append(fv)

    features = np.array([fv.features for fv in feature_vectors])
    coords_x = np.array([fv.x for fv in feature_vectors], dtype=np.float64)
    coords_y = np.array([fv.y for fv in feature_vectors], dtype=np.float64)

    return features, coords_x, coords_y


def _model_path(model_dir: Path, antenna_config: AntennaConfig, axis: str) -> Path:
    """Construct the file path for a model given config and axis.

    Args:
        model_dir: Directory where models are stored.
        antenna_config: Antenna configuration.
        axis: Either 'x' or 'y'.

    Returns:
        Path to the model file.
    """
    return model_dir / f"{antenna_config.value}_model_{axis}.json"


def run_parse(config: PipelineConfig) -> List[ReferencePointData]:
    """Stage 1: Parse calibration data.

    Args:
        config: Pipeline configuration.

    Returns:
        List of parsed calibration reference point data.
    """
    calibration_dir = config.data_dir / "Calibration_21112023"
    logger.info("Parsing calibration data from %s", calibration_dir)
    calibration_data = parse_calibration_dir(calibration_dir)
    logger.info("Parsed %d calibration reference points", len(calibration_data))
    return calibration_data


def run_train(
    config: PipelineConfig,
    calibration_data: List[ReferencePointData],
) -> Dict[AntennaConfig, TrainingResult]:
    """Stage 2-3: Engineer features and train models for all antenna configs.

    Args:
        config: Pipeline configuration.
        calibration_data: Parsed calibration reference point data.

    Returns:
        Dictionary mapping antenna config to training result.
    """
    results: Dict[AntennaConfig, TrainingResult] = {}

    for antenna_config in AntennaConfig:
        logger.info("Engineering features for %s config...", antenna_config.value)
        features, coords_x, coords_y = _build_feature_matrix(
            calibration_data, antenna_config, config.missing_rssi_default
        )
        logger.info(
            "  Feature matrix shape: %s (%d points, %d features)",
            features.shape, features.shape[0], features.shape[1],
        )

        logger.info("Training models for %s config...", antenna_config.value)
        training_result = train_models(
            features, coords_x, coords_y, antenna_config, config.hyperparams
        )
        results[antenna_config] = training_result

        # Save models
        model_x_path = _model_path(config.model_dir, antenna_config, "x")
        model_y_path = _model_path(config.model_dir, antenna_config, "y")
        save_model(training_result.model_x, model_x_path)
        save_model(training_result.model_y, model_y_path)

        logger.info(
            "  %s: duration=%.2fs, in-sample error=%.4fm",
            antenna_config.value,
            training_result.training_duration_seconds,
            training_result.in_sample_mean_error_meters,
        )

    return results


def run_predict(
    config: PipelineConfig,
    training_results: Optional[Dict[AntennaConfig, TrainingResult]] = None,
) -> List[PredictionResult]:
    """Stage 4: Parse test data, engineer features, and predict locations.

    Args:
        config: Pipeline configuration.
        training_results: Optional pre-loaded training results. If None,
            models are loaded from disk.

    Returns:
        List of PredictionResult for all test days and antenna configs.
    """
    # Discover test directories
    test_dirs = _discover_test_dirs(config.data_dir)
    logger.info("Discovered %d test day directories", len(test_dirs))

    all_predictions: List[PredictionResult] = []

    for test_dir in test_dirs:
        logger.info("Processing test directory: %s", test_dir.name)

        try:
            test_data = parse_test_dir(test_dir)
        except (FileNotFoundError, ValueError) as e:
            logger.error("Failed to parse test directory %s: %s", test_dir.name, e)
            continue

        for antenna_config in AntennaConfig:
            # Load or use cached models
            try:
                if training_results and antenna_config in training_results:
                    model_x = training_results[antenna_config].model_x
                    model_y = training_results[antenna_config].model_y
                else:
                    model_x_path = _model_path(config.model_dir, antenna_config, "x")
                    model_y_path = _model_path(config.model_dir, antenna_config, "y")
                    model_x = load_model(model_x_path)
                    model_y = load_model(model_y_path)
            except FileNotFoundError as e:
                logger.error(
                    "Model not found for %s config: %s — skipping",
                    antenna_config.value, e,
                )
                continue

            # Engineer features for test data
            features, coords_x, coords_y = _build_feature_matrix(
                test_data.points, antenna_config, config.missing_rssi_default
            )
            actual_coords = np.column_stack([coords_x, coords_y])

            # Predict
            try:
                prediction = predict_locations(
                    features=features,
                    actual_coords=actual_coords,
                    model_x=model_x,
                    model_y=model_y,
                    day=test_data.day,
                    variant=test_data.variant,
                    antenna_config=antenna_config,
                )
                all_predictions.append(prediction)
                logger.info(
                    "  %s/%s day %d: mean error=%.4fm",
                    antenna_config.value,
                    test_data.variant,
                    test_data.day,
                    float(np.mean(prediction.errors)),
                )
            except ValueError as e:
                logger.error(
                    "Prediction failed for %s config on day %d: %s",
                    antenna_config.value, test_data.day, e,
                )
                continue

    logger.info("Generated %d total prediction results", len(all_predictions))
    return all_predictions


def run_evaluate(predictions: List[PredictionResult]) -> List[DayMetrics]:
    """Stage 5: Compute evaluation metrics across all predictions.

    Args:
        predictions: List of PredictionResult from the prediction stage.

    Returns:
        List of DayMetrics for all day/config/variant combinations.
    """
    logger.info("Computing evaluation metrics...")
    metrics = compute_metrics(predictions)
    logger.info("Computed metrics for %d day/config/variant combinations", len(metrics))
    return metrics


def run_visualize(
    config: PipelineConfig,
    metrics: List[DayMetrics],
    predictions: List[PredictionResult],
) -> None:
    """Stage 6: Generate all visualizations.

    Args:
        config: Pipeline configuration.
        metrics: Computed evaluation metrics.
        predictions: Prediction results for scatter plots.
    """
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    dpi = config.plot_dpi

    logger.info("Generating visualizations to %s", output_dir)

    plot_temporal_degradation(
        metrics, output_dir / "temporal_degradation.png", dpi=dpi
    )
    plot_cdf(metrics, output_dir / "cdf_positioning_error.png", dpi=dpi)
    plot_furniture_comparison(
        metrics, output_dir / "furniture_comparison.png", dpi=dpi
    )
    plot_scatter_predictions(
        predictions, output_dir / "scatter_predictions.png", dpi=dpi
    )

    logger.info("All visualizations saved")


def run_summary(metrics: List[DayMetrics]) -> None:
    """Stage 7: Print summary tables to console.

    Args:
        metrics: Computed evaluation metrics.
    """
    print("\n" + "=" * 80)
    print("BLE FINGERPRINTING — POSITIONING ACCURACY SUMMARY")
    print("=" * 80)

    summary_df = build_summary_table(metrics)
    if not summary_df.empty:
        print("\n--- Summary Table (all days, all configs) ---\n")
        print(summary_df.to_string(index=False))
    else:
        print("\nNo summary data available.")

    furniture_df = build_furniture_comparison(metrics)
    if not furniture_df.empty:
        print("\n--- Furniture Comparison (days 15, 22, 29, 51, 94) ---\n")
        print(furniture_df.to_string(index=False))
    else:
        print("\nNo furniture comparison data available.")

    print("\n" + "=" * 80)


def run_pipeline(config: PipelineConfig) -> None:
    """Run the full BLE fingerprinting pipeline end-to-end.

    Orchestrates all stages:
    1. Parse calibration data
    2. Engineer features for all antenna configs
    3. Train models for each config, save to model_dir
    4. For each test day: parse, engineer features, predict locations
    5. Compute evaluation metrics
    6. Generate visualizations
    7. Print summary tables

    Args:
        config: Pipeline configuration specifying data paths and parameters.
    """
    logger.info("Starting BLE fingerprinting pipeline")
    logger.info("  Data dir: %s", config.data_dir)
    logger.info("  Model dir: %s", config.model_dir)
    logger.info("  Output dir: %s", config.output_dir)

    # Stage 1: Parse calibration data
    calibration_data = run_parse(config)

    # Stage 2-3: Engineer features and train models
    training_results = run_train(config, calibration_data)

    # Stage 4: Predict on all test days
    predictions = run_predict(config, training_results)

    # Stage 5: Evaluate
    metrics = run_evaluate(predictions)

    # Stage 6: Visualize
    run_visualize(config, metrics, predictions)

    # Stage 7: Summary
    run_summary(metrics)

    logger.info("Pipeline complete")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the pipeline.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="BLE Fingerprinting XGBoost Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to the root data directory (containing Calibration and Test folders)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for output plots and results (default: ./output)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory for trained model files (default: ./models)",
    )

    # Pipeline stage selection
    parser.add_argument(
        "--stage",
        choices=["all", "parse", "train", "predict", "evaluate", "visualize"],
        default="all",
        help="Run a specific pipeline stage (default: all)",
    )

    # Hyperparameters
    parser.add_argument(
        "--n-estimators", type=int, default=100,
        help="Number of XGBoost estimators (default: 100)",
    )
    parser.add_argument(
        "--max-depth", type=int, default=6,
        help="Maximum tree depth (default: 6)",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.1,
        help="Learning rate (default: 0.1)",
    )
    parser.add_argument(
        "--subsample", type=float, default=0.8,
        help="Subsample ratio (default: 0.8)",
    )

    # Other options
    parser.add_argument(
        "--missing-rssi", type=float, default=-100.0,
        help="Default RSSI value for missing beacon-channel pairs (default: -100.0)",
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="Plot resolution in DPI (default: 150)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging output",
    )

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Main entry point for the pipeline CLI.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Build config
    config = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        hyperparams=HyperParams(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            subsample=args.subsample,
        ),
        missing_rssi_default=args.missing_rssi,
        plot_dpi=args.dpi,
    )

    try:
        if args.stage == "all":
            run_pipeline(config)
        elif args.stage == "parse":
            calibration_data = run_parse(config)
            print(f"Parsed {len(calibration_data)} calibration points")
        elif args.stage == "train":
            calibration_data = run_parse(config)
            training_results = run_train(config, calibration_data)
            for ac, result in training_results.items():
                print(
                    f"  {ac.value}: {result.training_duration_seconds:.2f}s, "
                    f"in-sample error={result.in_sample_mean_error_meters:.4f}m"
                )
        elif args.stage == "predict":
            predictions = run_predict(config)
            print(f"Generated {len(predictions)} prediction results")
        elif args.stage == "evaluate":
            predictions = run_predict(config)
            metrics = run_evaluate(predictions)
            run_summary(metrics)
        elif args.stage == "visualize":
            predictions = run_predict(config)
            metrics = run_evaluate(predictions)
            run_visualize(config, metrics, predictions)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Pipeline failed: %s", e)
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected error in pipeline")
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
