"""Entry point for the BLE Fingerprinting XGBoost pipeline.

Usage:
    python main.py --data-dir "SC BLE Fingerprinting"
    python main.py --data-dir "SC BLE Fingerprinting" --output-dir results --n-estimators 200
"""

import argparse
import logging
import sys
from pathlib import Path

from ble_fingerprinting.config import HyperParams, PipelineConfig
from ble_fingerprinting.pipeline import run_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="BLE Fingerprinting indoor location prediction using XGBoost.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help='Path to the "SC BLE Fingerprinting" data directory',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help="Directory to save plots and results",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("./models"),
        help="Directory to save/load trained models",
    )

    # XGBoost hyperparameters
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="XGBoost number of estimators",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=6,
        help="XGBoost max tree depth",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="XGBoost learning rate",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="XGBoost subsample ratio",
    )

    # Plot settings
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Plot resolution (dots per inch)",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the BLE fingerprinting pipeline."""
    # Set up logging to console at INFO level
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    args = parse_args(argv)

    # Build configuration from CLI arguments
    hyperparams = HyperParams(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
    )

    config = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        hyperparams=hyperparams,
        plot_dpi=args.dpi,
    )

    logger.info("Starting BLE fingerprinting pipeline")
    logger.info("Data directory: %s", config.data_dir)
    logger.info("Output directory: %s", config.output_dir)
    logger.info("Model directory: %s", config.model_dir)

    try:
        run_pipeline(config)
        logger.info("Pipeline completed successfully")
    except FileNotFoundError as e:
        logger.error("Data not found: %s", e)
        print(f"\nError: {e}", file=sys.stderr)
        print("Please check that --data-dir points to the correct location.", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        logger.error("Configuration error: %s", e)
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        logger.exception("Unexpected error during pipeline execution")
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        print("See log output above for details.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
