"""XGBoost model training and persistence for BLE fingerprinting."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost as xgb

from .config import AntennaConfig, HyperParams, get_beacons_for_config, VALID_CHANNELS

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Result of training x and y XGBoost regression models."""

    model_x: xgb.XGBRegressor
    model_y: xgb.XGBRegressor
    training_duration_seconds: float
    in_sample_mean_error_meters: float
    antenna_config: AntennaConfig


def validate_hyperparams(hyperparams: HyperParams) -> None:
    """Validate hyperparameters are within acceptable ranges.

    Args:
        hyperparams: The hyperparameters to validate.

    Raises:
        ValueError: If any hyperparameter is outside its valid range.
    """
    if not (1 <= hyperparams.n_estimators <= 10000):
        raise ValueError(
            f"n_estimators must be between 1 and 10000, got {hyperparams.n_estimators}"
        )
    if not (1 <= hyperparams.max_depth <= 20):
        raise ValueError(
            f"max_depth must be between 1 and 20, got {hyperparams.max_depth}"
        )
    if not (0.001 <= hyperparams.learning_rate <= 1.0):
        raise ValueError(
            f"learning_rate must be between 0.001 and 1.0, got {hyperparams.learning_rate}"
        )
    if not (0.1 <= hyperparams.subsample <= 1.0):
        raise ValueError(
            f"subsample must be between 0.1 and 1.0, got {hyperparams.subsample}"
        )


def train_models(
    features: np.ndarray,
    coords_x: np.ndarray,
    coords_y: np.ndarray,
    antenna_config: AntennaConfig,
    hyperparams: HyperParams,
) -> TrainingResult:
    """Train separate XGBoost regressors for x and y coordinate prediction.

    Args:
        features: Feature matrix of shape (n_samples, n_features).
        coords_x: Target x-coordinates of shape (n_samples,).
        coords_y: Target y-coordinates of shape (n_samples,).
        antenna_config: The antenna configuration determining expected feature count.
        hyperparams: XGBoost hyperparameters.

    Returns:
        TrainingResult containing trained models, duration, and in-sample error.

    Raises:
        ValueError: If fewer than 2 samples or feature dimensions don't match expected count.
    """
    validate_hyperparams(hyperparams)

    n_samples = features.shape[0]
    if n_samples < 2:
        raise ValueError(
            f"At least 2 training samples required, got {n_samples}"
        )

    expected_features = len(get_beacons_for_config(antenna_config)) * len(VALID_CHANNELS)
    actual_features = features.shape[1]
    if actual_features != expected_features:
        raise ValueError(
            f"Expected {expected_features} features for {antenna_config.value} config, "
            f"got {actual_features}"
        )

    start_time = time.time()

    model_x = xgb.XGBRegressor(
        n_estimators=hyperparams.n_estimators,
        max_depth=hyperparams.max_depth,
        learning_rate=hyperparams.learning_rate,
        subsample=hyperparams.subsample,
    )
    model_y = xgb.XGBRegressor(
        n_estimators=hyperparams.n_estimators,
        max_depth=hyperparams.max_depth,
        learning_rate=hyperparams.learning_rate,
        subsample=hyperparams.subsample,
    )

    model_x.fit(features, coords_x)
    model_y.fit(features, coords_y)

    training_duration = time.time() - start_time

    # Compute in-sample mean Euclidean error
    pred_x = model_x.predict(features)
    pred_y = model_y.predict(features)
    errors = np.sqrt((pred_x - coords_x) ** 2 + (pred_y - coords_y) ** 2)
    in_sample_mean_error = float(np.mean(errors))

    logger.info(
        "Training complete for %s config: duration=%.2fs, in-sample error=%.4fm",
        antenna_config.value,
        training_duration,
        in_sample_mean_error,
    )

    return TrainingResult(
        model_x=model_x,
        model_y=model_y,
        training_duration_seconds=training_duration,
        in_sample_mean_error_meters=in_sample_mean_error,
        antenna_config=antenna_config,
    )


def save_model(model: xgb.XGBRegressor, path: Path) -> None:
    """Persist a trained XGBoost model to disk using native JSON format.

    Args:
        model: The trained XGBRegressor model to save.
        path: File path where the model will be saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    logger.info("Model saved to %s", path)


def load_model(path: Path) -> xgb.XGBRegressor:
    """Load a persisted XGBoost model from disk.

    Args:
        path: File path to the saved model.

    Returns:
        The loaded XGBRegressor model.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = xgb.XGBRegressor()
    model.load_model(str(path))
    logger.info("Model loaded from %s", path)
    return model
