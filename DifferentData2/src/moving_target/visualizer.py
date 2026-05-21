"""Visualizer module for generating publication-quality comparison plots.

Generates trajectory comparison plots, CDF curves, error-over-time plots,
and summary bar charts for positioning model evaluation.

Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6
"""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .evaluator import ComparisonResult, ModelMetrics

# Consistent color scheme for models
MODEL_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
]

MODEL_LINESTYLES = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]


def _get_model_style(index: int) -> Tuple[str, str]:
    """Get color and linestyle for a model by index."""
    color = MODEL_COLORS[index % len(MODEL_COLORS)]
    linestyle = MODEL_LINESTYLES[index % len(MODEL_LINESTYLES)]
    return color, linestyle


def plot_trajectory_comparison(
    predictions: Dict[str, np.ndarray],
    actual: np.ndarray,
    sensor_positions: np.ndarray,
    trajectory_name: str,
    output_path: Path,
    room_limits: Tuple[float, float, float, float],
    dpi: int = 150,
) -> None:
    """Plot predicted vs actual trajectory for all models on one plot.

    Overlays predicted paths from all models against the ground truth path,
    with sensor positions marked and room boundaries shown.

    Args:
        predictions: Mapping of model_name to predicted positions array (n, 2).
        actual: Ground truth positions, shape (n, 2).
        sensor_positions: Sensor (x, y) positions, shape (12, 2).
        trajectory_name: Name of the trajectory for the title.
        output_path: Path to save the plot.
        room_limits: Tuple of (x_min, y_min, x_max, y_max).
        dpi: Resolution for saved figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    x_min, y_min, x_max, y_max = room_limits

    # Draw room boundary
    room_width = x_max - x_min
    room_height = y_max - y_min
    room_rect = Rectangle(
        (x_min, y_min),
        room_width,
        room_height,
        linewidth=2,
        edgecolor="black",
        facecolor="none",
        linestyle="-",
        label="Room boundary",
    )
    ax.add_patch(room_rect)

    # Plot sensor positions
    ax.scatter(
        sensor_positions[:, 0],
        sensor_positions[:, 1],
        marker="^",
        s=100,
        c="black",
        zorder=5,
        label="Sensors",
    )

    # Plot ground truth
    ax.plot(
        actual[:, 0],
        actual[:, 1],
        color="black",
        linewidth=2.0,
        linestyle="-",
        label="Ground truth",
        zorder=4,
    )
    # Mark start and end
    ax.scatter(
        actual[0, 0], actual[0, 1], marker="o", s=80, c="green", zorder=6, label="Start"
    )
    ax.scatter(
        actual[-1, 0], actual[-1, 1], marker="s", s=80, c="red", zorder=6, label="End"
    )

    # Plot each model's predictions
    for i, (model_name, preds) in enumerate(predictions.items()):
        color, linestyle = _get_model_style(i)
        ax.plot(
            preds[:, 0],
            preds[:, 1],
            color=color,
            linewidth=1.5,
            linestyle=linestyle,
            label=model_name,
            zorder=3,
        )

    # Formatting
    margin = 1.0
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_xlabel("X position (m)", fontsize=12)
    ax.set_ylabel("Y position (m)", fontsize=12)
    ax.set_title(f"Trajectory Comparison: {trajectory_name}", fontsize=14)
    ax.legend(loc="best", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cdf_comparison(
    all_metrics: Dict[str, List[ModelMetrics]],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Plot CDF of positioning error for all models.

    Concatenates errors across all trajectories for each model and plots
    the cumulative distribution function.

    Args:
        all_metrics: Mapping of model_name to list of per-trajectory ModelMetrics.
        output_path: Path to save the plot.
        dpi: Resolution for saved figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for i, (model_name, metrics_list) in enumerate(all_metrics.items()):
        if not metrics_list:
            continue

        # Concatenate all errors across trajectories
        all_errors = np.concatenate([m.errors for m in metrics_list])
        sorted_errors = np.sort(all_errors)
        cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)

        color, _ = _get_model_style(i)
        ax.plot(
            sorted_errors,
            cdf,
            color=color,
            linewidth=2.0,
            label=model_name,
        )

    ax.set_xlabel("Positioning Error (m)", fontsize=12)
    ax.set_ylabel("Cumulative Probability", fontsize=12)
    ax.set_title("CDF of Positioning Error", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_error_over_time(
    errors_by_model: Dict[str, np.ndarray],
    timestamps: np.ndarray,
    trajectory_name: str,
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Plot error magnitude over time for each model.

    Shows how positioning error varies over the duration of a trajectory
    for each model.

    Args:
        errors_by_model: Mapping of model_name to error array (n,).
        timestamps: Timestamps array (n,), in seconds.
        trajectory_name: Name of the trajectory for the title.
        output_path: Path to save the plot.
        dpi: Resolution for saved figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    # Convert timestamps to seconds from start
    time_from_start = timestamps - timestamps[0]

    for i, (model_name, errors) in enumerate(errors_by_model.items()):
        color, _ = _get_model_style(i)
        ax.plot(
            time_from_start[: len(errors)],
            errors,
            color=color,
            linewidth=1.2,
            label=model_name,
            alpha=0.8,
        )

    ax.set_xlabel("Time (seconds from start)", fontsize=12)
    ax.set_ylabel("Positioning Error (m)", fontsize=12)
    ax.set_title(f"Error Over Time: {trajectory_name}", fontsize=14)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_summary_bar_chart(
    comparison: ComparisonResult,
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Grouped bar chart comparing mean/median/p90 across models.

    Groups are metrics (mean, median, p90), bars within each group
    represent different models. Value labels are displayed on each bar.

    Args:
        comparison: ComparisonResult from evaluator.build_comparison().
        output_path: Path to save the plot.
        dpi: Resolution for saved figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    model_names = list(comparison.summary.keys())
    metrics_labels = ["Mean", "Median", "P90"]
    metric_keys = ["mean", "median", "p90"]

    n_models = len(model_names)
    n_metrics = len(metrics_labels)
    bar_width = 0.8 / n_models
    x = np.arange(n_metrics)

    for i, model_name in enumerate(model_names):
        stats = comparison.summary[model_name]
        values = [stats[key] for key in metric_keys]
        offset = (i - n_models / 2 + 0.5) * bar_width
        color, _ = _get_model_style(i)

        bars = ax.bar(
            x + offset,
            values,
            bar_width,
            label=model_name,
            color=color,
            alpha=0.85,
        )

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Error (m)", fontsize=12)
    ax.set_title("Model Comparison Summary", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
