"""Location prediction from trained XGBoost models for BLE fingerprinting."""

import logging
import math
from dataclasses import dataclass

import numpy as np
import xgboost as xgb

from .config import AntennaConfig

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Result of location prediction for a test day and antenna configuration.

    Attributes:
        day: Test day number (days after calibration).
        variant: Test variant tag ("standard" or "with_furniture").
        antenna_config: The antenna system configuration used.
        predicted_x: Predicted x-coordinates, shape (n_samples,).
        predicted_y: Predicted y-coordinates, shape (n_samples,).
        actual_x: Actual x-coordinates, shape (n_samples,).
        actual_y: Actual y-coordinates, shape (n_samples,).
        errors: Per-sample Euclidean positioning errors in meters, shape (n_samples,).
    """

    day: int
    variant: str
    antenna_config: AntennaConfig
    predicted_x: np.ndarray
    predicted_y: np.ndarray
    actual_x: np.ndarray
    actual_y: np.ndarray
    errors: np.ndarray


def compute_euclidean_error(
    predicted_x: float, predicted_y: float, actual_x: float, actual_y: float
) -> float:
    """Compute Euclidean distance between predicted and actual coordinates.

    Args:
        predicted_x: Predicted x-coordinate in meters.
        predicted_y: Predicted y-coordinate in meters.
        actual_x: Actual x-coordinate in meters.
        actual_y: Actual y-coordinate in meters.

    Returns:
        Euclidean distance in meters (always non-negative).
    """
    return math.sqrt((predicted_x - actual_x) ** 2 + (predicted_y - actual_y) ** 2)


def predict_locations(
    features: np.ndarray,
    actual_coords: np.ndarray,
    model_x: xgb.XGBRegressor,
    model_y: xgb.XGBRegressor,
    day: int,
    variant: str,
    antenna_config: AntennaConfig,
) -> PredictionResult:
    """Generate predictions and compute per-sample Euclidean errors.

    Args:
        features: Feature matrix of shape (n_samples, n_features).
        actual_coords: Actual coordinates of shape (n_samples, 2) where
            columns are [x, y].
        model_x: Trained XGBoost model for x-coordinate prediction.
        model_y: Trained XGBoost model for y-coordinate prediction.
        day: Test day number (days after calibration).
        variant: Test variant tag ("standard" or "with_furniture").
        antenna_config: The antenna system configuration used.

    Returns:
        PredictionResult containing predictions, actuals, and per-sample errors.

    Raises:
        ValueError: If feature vector dimensionality doesn't match model expectation.
    """
    # Validate feature dimensionality against model expectation
    expected_features = model_x.n_features_in_
    actual_features = features.shape[1]
    if actual_features != expected_features:
        raise ValueError(
            f"Feature vector dimensionality mismatch: model expects "
            f"{expected_features} features, got {actual_features}"
        )

    # Generate predictions
    pred_x = model_x.predict(features)
    pred_y = model_y.predict(features)

    # Extract actual coordinates
    actual_x = actual_coords[:, 0]
    actual_y = actual_coords[:, 1]

    # Compute per-sample Euclidean errors
    errors = np.sqrt((pred_x - actual_x) ** 2 + (pred_y - actual_y) ** 2)

    return PredictionResult(
        day=day,
        variant=variant,
        antenna_config=antenna_config,
        predicted_x=pred_x,
        predicted_y=pred_y,
        actual_x=actual_x,
        actual_y=actual_y,
        errors=errors,
    )
