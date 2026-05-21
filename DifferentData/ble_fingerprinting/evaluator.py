"""Evaluator module for computing positioning error metrics and statistical summaries."""

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import FURNITURE_DAYS, AntennaConfig

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Result of location prediction for a single day/config/variant combination.

    Note: This is defined here for type reference. The canonical definition
    lives in predictor.py. When predictor.py is available, import from there instead.
    """

    day: int
    variant: str
    antenna_config: AntennaConfig
    predicted_x: np.ndarray
    predicted_y: np.ndarray
    actual_x: np.ndarray
    actual_y: np.ndarray
    errors: np.ndarray  # Euclidean distances in meters


@dataclass
class DayMetrics:
    """Summary metrics for a single test day, antenna configuration, and variant.

    Attributes:
        day: Test day number (days after calibration).
        antenna_config: The antenna system configuration used.
        variant: Either "standard" or "with_furniture".
        mean_error: Mean positioning error in meters.
        median_error: Median positioning error in meters.
        p75_error: 75th percentile positioning error in meters.
        cdf_pairs: List of (error_threshold, cumulative_probability) pairs.
    """

    day: int
    antenna_config: AntennaConfig
    variant: str
    mean_error: float
    median_error: float
    p75_error: float
    cdf_pairs: List[Tuple[float, float]]


def compute_cdf(
    errors: np.ndarray, n_points: int = 100
) -> List[Tuple[float, float]]:
    """Compute the cumulative distribution function of positioning errors.

    For n_points evenly spaced thresholds from 0 to max(errors), computes
    the proportion of errors <= each threshold.

    Args:
        errors: Array of positioning errors in meters.
        n_points: Number of evenly spaced threshold points to compute.

    Returns:
        List of (error_threshold, cumulative_probability) pairs.
    """
    if len(errors) == 0:
        return []

    max_error = float(np.max(errors))
    thresholds = np.linspace(0.0, max_error, n_points)
    n_total = len(errors)

    cdf_pairs: List[Tuple[float, float]] = []
    for threshold in thresholds:
        probability = float(np.sum(errors <= threshold)) / n_total
        cdf_pairs.append((float(threshold), probability))

    return cdf_pairs


def compute_metrics(results: List[PredictionResult]) -> List[DayMetrics]:
    """Compute summary metrics for all prediction results.

    Groups results by (day, antenna_config, variant) and computes mean,
    median, and 75th percentile positioning error for each group.
    Skips groups with no predictions and logs a warning.

    Args:
        results: List of PredictionResult objects from the predictor module.

    Returns:
        List of DayMetrics, one per (day, config, variant) combination.
    """
    metrics: List[DayMetrics] = []

    for result in results:
        if len(result.errors) < 1:
            logger.warning(
                "No predictions for day %d, config %s, variant '%s' — skipping.",
                result.day,
                result.antenna_config.value,
                result.variant,
            )
            continue

        errors = result.errors
        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        p75_error = float(np.percentile(errors, 75))
        cdf_pairs = compute_cdf(errors)

        metrics.append(
            DayMetrics(
                day=result.day,
                antenna_config=result.antenna_config,
                variant=result.variant,
                mean_error=mean_error,
                median_error=median_error,
                p75_error=p75_error,
                cdf_pairs=cdf_pairs,
            )
        )

    return metrics


def build_summary_table(metrics: List[DayMetrics]) -> pd.DataFrame:
    """Build a summary DataFrame with mean/median/p75 per day per antenna config.

    Args:
        metrics: List of DayMetrics computed by compute_metrics.

    Returns:
        DataFrame with columns: day, antenna_config, variant, mean_error,
        median_error, p75_error. Sorted by day then antenna_config.
    """
    rows = []
    for m in metrics:
        rows.append(
            {
                "day": m.day,
                "antenna_config": m.antenna_config.value,
                "variant": m.variant,
                "mean_error": m.mean_error,
                "median_error": m.median_error,
                "p75_error": m.p75_error,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["day", "antenna_config", "variant"]).reset_index(
            drop=True
        )
    return df


def build_furniture_comparison(metrics: List[DayMetrics]) -> pd.DataFrame:
    """Build a comparison DataFrame for standard vs with_furniture conditions.

    Compares positioning error metrics side-by-side for each applicable
    test day (15, 22, 29, 51, 94) per antenna system configuration.

    Args:
        metrics: List of DayMetrics computed by compute_metrics.

    Returns:
        DataFrame with columns: day, antenna_config, standard_mean,
        standard_median, standard_p75, furniture_mean, furniture_median,
        furniture_p75. Only includes days in FURNITURE_DAYS.
    """
    # Filter to furniture days only
    furniture_metrics = [m for m in metrics if m.day in FURNITURE_DAYS]

    # Group by (day, antenna_config)
    grouped: dict[Tuple[int, str], dict[str, DayMetrics]] = {}
    for m in furniture_metrics:
        key = (m.day, m.antenna_config.value)
        if key not in grouped:
            grouped[key] = {}
        grouped[key][m.variant] = m

    rows = []
    for (day, config), variants in sorted(grouped.items()):
        row: dict = {"day": day, "antenna_config": config}

        standard = variants.get("standard")
        if standard:
            row["standard_mean"] = standard.mean_error
            row["standard_median"] = standard.median_error
            row["standard_p75"] = standard.p75_error
        else:
            row["standard_mean"] = None
            row["standard_median"] = None
            row["standard_p75"] = None

        furniture = variants.get("with_furniture")
        if furniture:
            row["furniture_mean"] = furniture.mean_error
            row["furniture_median"] = furniture.median_error
            row["furniture_p75"] = furniture.p75_error
        else:
            row["furniture_mean"] = None
            row["furniture_median"] = None
            row["furniture_p75"] = None

        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["day", "antenna_config"]).reset_index(drop=True)
    return df
