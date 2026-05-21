"""CLI entry point for the moving target positioning pipeline.

Allows running the full pipeline from the command line:
    python -m moving_target --dataset-dir ./Position-Annotated-BLE-RSSI-Dataset

Requirements: 13.2
"""

import argparse
import logging
import sys
from pathlib import Path

from .pipeline import run_pipeline


def main() -> None:
    """Parse CLI arguments and run the positioning pipeline."""
    parser = argparse.ArgumentParser(
        prog="moving_target",
        description=(
            "BLE-based moving target position estimation pipeline. "
            "Compares trilateration, XGBoost, and LSTM models on the "
            "TETAM dataset."
        ),
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./Position-Annotated-BLE-RSSI-Dataset"),
        help=(
            "Path to the TETAM dataset root directory "
            "(default: ./Position-Annotated-BLE-RSSI-Dataset)"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help="Directory for output plots and results (default: ./output)",
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("./models"),
        help="Directory for saved model files (default: ./models)",
    )

    parser.add_argument(
        "--retrain",
        action="store_true",
        default=False,
        help=(
            "Force retraining all models from scratch. "
            "Without this flag, previously saved models are loaded."
        ),
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable verbose (DEBUG) logging output.",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Validate dataset directory exists
    if not args.dataset_dir.exists():
        print(
            f"Error: Dataset directory not found: {args.dataset_dir}",
            file=sys.stderr,
        )
        print(
            "Please provide the correct path using --dataset-dir",
            file=sys.stderr,
        )
        sys.exit(1)

    # Run the pipeline
    try:
        run_pipeline(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            retrain=args.retrain,
        )
    except Exception as e:
        logging.getLogger(__name__).error("Pipeline failed: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
