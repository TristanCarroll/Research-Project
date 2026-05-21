"""Evaluator module for computing positioning error metrics and comparison tables.

Computes Euclidean distance errors between predicted and actual positions,
calculates summary statistics (mean, median, 90th percentile, max), and
aggregates metrics across trajectories for model comparison.

Requirements: 11.1, 11.2, 11.3, 11.4
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class ModelMetrics:
    """Metrics for one model on one trajectory.

    Attributes:
        model_name: Name of the positioning model (e.g., "Weighted Centroid").
        trajectory_name: Name of the trajectory (e.g., "straight_01").
        mean_error: Mean Euclidean error in meters.
        median_error: Median Euclidean error in meters.
        p90_error: 90th percentile Euclidean error in meters.
        max_error: Maximum Euclidean error in meters.
        errors: Array of all individual Euclidean errors.
    """

    model_name: str
    trajectory_name: str
    mean_error: float
    median_error: float
    p90_error: float
    max_error: float
    errors: np.ndarray


@dataclass
class ComparisonResult:
    """Aggregated comparison across models and trajectories.

    Attributes:
        metrics: Mapping of model_name to list of per-trajectory ModelMetrics.
        summary: Mapping of model_name to aggregated stats dict
                 with keys 'mean', 'median', 'p90'.
    """

    metrics: Dict[str, List[ModelMetrics]]
    summary: Dict[str, Dict[str, float]]


def compute_euclidean_errors(
    predicted: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    """Compute per-point Euclidean distance errors.

    Args:
        predicted: Predicted positions, shape (n, 2).
        actual: Ground truth positions, shape (n, 2).

    Returns:
        Array of Euclidean distances, shape (n,).

    Raises:
        ValueError: If input shapes are incompatible.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)

    if predicted.shape != actual.shape:
        raise ValueError(
            f"Shape mismatch: predicted {predicted.shape} vs actual {actual.shape}"
        )
    if predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError(
            f"Expected shape (n, 2), got predicted shape {predicted.shape}"
        )

    diff = predicted - actual
    errors = np.sqrt(np.sum(diff**2, axis=1))
    return errors


def compute_metrics(
    predicted: np.ndarray,
    actual: np.ndarray,
    model_name: str,
    trajectory_name: str,
) -> ModelMetrics:
    """Compute full metrics for one model on one trajectory.

    Args:
        predicted: Predicted positions, shape (n, 2).
        actual: Ground truth positions, shape (n, 2).
        model_name: Name of the model.
        trajectory_name: Name of the trajectory.

    Returns:
        ModelMetrics with mean, median, 90th percentile, and max error.
    """
    errors = compute_euclidean_errors(predicted, actual)

    return ModelMetrics(
        model_name=model_name,
        trajectory_name=trajectory_name,
        mean_error=float(np.mean(errors)),
        median_error=float(np.median(errors)),
        p90_error=float(np.percentile(errors, 90)),
        max_error=float(np.max(errors)),
        errors=errors,
    )


def build_comparison(
    all_metrics: Dict[str, List[ModelMetrics]],
) -> ComparisonResult:
    """Aggregate metrics across trajectories for comparison.

    For each model, concatenates all individual errors across trajectories
    and computes overall mean, median, and 90th percentile.

    Args:
        all_metrics: Mapping of model_name to list of per-trajectory ModelMetrics.

    Returns:
        ComparisonResult with per-trajectory metrics and aggregated summary.
    """
    summary: Dict[str, Dict[str, float]] = {}

    for model_name, metrics_list in all_metrics.items():
        if not metrics_list:
            summary[model_name] = {"mean": 0.0, "median": 0.0, "p90": 0.0}
            continue

        # Concatenate all errors across trajectories for this model
        all_errors = np.concatenate([m.errors for m in metrics_list])

        summary[model_name] = {
            "mean": float(np.mean(all_errors)),
            "median": float(np.median(all_errors)),
            "p90": float(np.percentile(all_errors, 90)),
        }

    return ComparisonResult(metrics=all_metrics, summary=summary)


def print_comparison_table(comparison: ComparisonResult) -> None:
    """Print a formatted comparison table to stdout.

    Displays model names with their aggregated mean, median, and 90th
    percentile errors in a readable table format.

    Args:
        comparison: ComparisonResult from build_comparison().
    """
    header = f"{'Model':<20} {'Mean (m)':<12} {'Median (m)':<12} {'P90 (m)':<12}"
    separator = "-" * len(header)

    print("\n" + separator)
    print("Model Comparison Summary")
    print(separator)
    print(header)
    print(separator)

    for model_name, stats in comparison.summary.items():
        print(
            f"{model_name:<20} "
            f"{stats['mean']:<12.3f} "
            f"{stats['median']:<12.3f} "
            f"{stats['p90']:<12.3f}"
        )

    print(separator + "\n")
