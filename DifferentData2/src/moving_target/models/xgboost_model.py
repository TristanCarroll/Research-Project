"""XGBoost-based position estimation using static calibration data.

Trains separate XGBRegressor models for x and y coordinates on static
feature vectors (mean RSSI per sensor), validates on set_2 calibration data,
and predicts per-timestep positions on trajectory data.

Uses XGBoost's native JSON format for model persistence (more portable
than joblib/pickle).
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import xgboost as xgb

from ..feature_engineer import StaticFeatureVector, TimestepFeature

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration and result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class XGBoostConfig:
    """Configuration for XGBoost position regression.

    Attributes:
        n_estimators: Number of boosting rounds (trees).
        max_depth: Maximum tree depth.
        learning_rate: Step size shrinkage to prevent overfitting.
        subsample: Fraction of training samples used per tree.
    """

    n_estimators: int = 200
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8


@dataclass
class XGBoostResult:
    """Result from XGBoost model training.

    Attributes:
        model_x: Trained regressor for x-coordinate prediction.
        model_y: Trained regressor for y-coordinate prediction.
        training_duration: Time taken to train both models in seconds.
        validation_error: Mean Euclidean error on the validation set (set_2)
            in meters.
    """

    model_x: xgb.XGBRegressor
    model_y: xgb.XGBRegressor
    training_duration: float
    validation_error: float  # mean Euclidean error on set_2


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_xgboost(
    train_features: List[StaticFeatureVector],
    val_features: List[StaticFeatureVector],
    config: XGBoostConfig = None,
) -> XGBoostResult:
    """Train separate XGBoost regressors for x and y coordinates.

    Fits two XGBRegressor models on static calibration feature vectors
    (training set from hst/set_1) and evaluates mean Euclidean error on
    the validation set (hst/set_2).

    Args:
        train_features: List of StaticFeatureVector from hst/set_1.
        val_features: List of StaticFeatureVector from hst/set_2.
        config: XGBoost hyperparameters. Uses defaults if None.

    Returns:
        XGBoostResult containing trained models, training duration, and
        validation error.

    Raises:
        ValueError: If training data has fewer than 2 samples.
    """
    if config is None:
        config = XGBoostConfig()

    if len(train_features) < 2:
        raise ValueError(
            f"At least 2 training samples required, got {len(train_features)}"
        )

    # Extract feature matrices and coordinate arrays
    train_X = np.array([sf.features for sf in train_features])
    train_x_coords = np.array([sf.x for sf in train_features])
    train_y_coords = np.array([sf.y for sf in train_features])

    val_X = np.array([sf.features for sf in val_features])
    val_x_coords = np.array([sf.x for sf in val_features])
    val_y_coords = np.array([sf.y for sf in val_features])

    start_time = time.time()

    # Train separate regressors for x and y
    model_x = xgb.XGBRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        subsample=config.subsample,
    )
    model_y = xgb.XGBRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        subsample=config.subsample,
    )

    model_x.fit(train_X, train_x_coords)
    model_y.fit(train_X, train_y_coords)

    training_duration = time.time() - start_time

    # Compute validation error (mean Euclidean distance on set_2)
    if len(val_features) > 0:
        pred_x = model_x.predict(val_X)
        pred_y = model_y.predict(val_X)
        errors = np.sqrt(
            (pred_x - val_x_coords) ** 2 + (pred_y - val_y_coords) ** 2
        )
        validation_error = float(np.mean(errors))
    else:
        validation_error = float("nan")

    logger.info(
        "XGBoost training complete: duration=%.2fs, validation_error=%.4fm",
        training_duration,
        validation_error,
    )

    return XGBoostResult(
        model_x=model_x,
        model_y=model_y,
        training_duration=training_duration,
        validation_error=validation_error,
    )


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_xgboost(
    timestep_features: List[TimestepFeature],
    model_x: xgb.XGBRegressor,
    model_y: xgb.XGBRegressor,
) -> np.ndarray:
    """Predict (x, y) positions for trajectory timesteps.

    Takes per-timestep RSSI feature vectors and produces one position
    prediction per timestep using the trained x and y regressors.

    Args:
        timestep_features: List of TimestepFeature objects from trajectory
            feature engineering.
        model_x: Trained XGBRegressor for x-coordinate.
        model_y: Trained XGBRegressor for y-coordinate.

    Returns:
        Array of shape (n_timesteps, 2) with predicted (x, y) positions.
    """
    if len(timestep_features) == 0:
        return np.empty((0, 2))

    # Stack RSSI vectors into feature matrix
    features = np.array([ts.rssi_vector for ts in timestep_features])

    pred_x = model_x.predict(features)
    pred_y = model_y.predict(features)

    return np.column_stack([pred_x, pred_y])


# ---------------------------------------------------------------------------
# Persistence (native XGBoost JSON format)
# ---------------------------------------------------------------------------


def save_xgboost(result: XGBoostResult, model_dir: Path) -> None:
    """Save trained XGBoost models to disk using native JSON format.

    Saves two files: `xgboost_x.json` and `xgboost_y.json` in the
    specified model directory.

    Args:
        result: XGBoostResult containing the trained models.
        model_dir: Directory where model files will be saved.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    x_path = model_dir / "xgboost_x.json"
    y_path = model_dir / "xgboost_y.json"

    result.model_x.save_model(str(x_path))
    result.model_y.save_model(str(y_path))

    logger.info("XGBoost models saved to %s", model_dir)


def load_xgboost(model_dir: Path) -> XGBoostResult:
    """Load trained XGBoost models from disk.

    Loads `xgboost_x.json` and `xgboost_y.json` from the specified
    model directory.

    Args:
        model_dir: Directory containing saved model files.

    Returns:
        XGBoostResult with loaded models. Training duration and validation
        error are set to 0.0 since they are not persisted.

    Raises:
        FileNotFoundError: If either model file does not exist.
    """
    model_dir = Path(model_dir)

    x_path = model_dir / "xgboost_x.json"
    y_path = model_dir / "xgboost_y.json"

    if not x_path.exists():
        raise FileNotFoundError(f"XGBoost x-model file not found: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"XGBoost y-model file not found: {y_path}")

    model_x = xgb.XGBRegressor()
    model_x.load_model(str(x_path))

    model_y = xgb.XGBRegressor()
    model_y.load_model(str(y_path))

    logger.info("XGBoost models loaded from %s", model_dir)

    return XGBoostResult(
        model_x=model_x,
        model_y=model_y,
        training_duration=0.0,
        validation_error=0.0,
    )
