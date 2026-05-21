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


# ---------------------------------------------------------------------------
# Split / per-model trajectory plots
# ---------------------------------------------------------------------------


def plot_trajectory_per_model(
    predictions: Dict[str, np.ndarray],
    actual: np.ndarray,
    sensor_positions: np.ndarray,
    trajectory_name: str,
    output_path: Path,
    room_limits: Tuple[float, float, float, float],
    dpi: int = 150,
) -> None:
    """Plot each model's trajectory in its own subplot (2x2 or 2x3 grid).

    Each subplot shows ground truth + one model's prediction, making it
    easy to see individual model behavior without clutter.

    Args:
        predictions: Mapping of model_name to predicted positions array (n, 2).
        actual: Ground truth positions, shape (n, 2).
        sensor_positions: Sensor (x, y) positions, shape (12, 2).
        trajectory_name: Name of the trajectory for the title.
        output_path: Path to save the plot.
        room_limits: Tuple of (x_min, y_min, x_max, y_max).
        dpi: Resolution for saved figure.
    """
    model_names = list(predictions.keys())
    n_models = len(model_names)
    if n_models == 0:
        return

    # Determine grid layout
    ncols = min(3, n_models)
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    if n_models == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    x_min, y_min, x_max, y_max = room_limits
    margin = 1.0

    for idx, model_name in enumerate(model_names):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]

        # Room boundary
        room_rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=1.5,
            edgecolor="gray",
            facecolor="none",
        )
        ax.add_patch(room_rect)

        # Sensors
        ax.scatter(
            sensor_positions[:, 0],
            sensor_positions[:, 1],
            marker="^",
            s=60,
            c="gray",
            zorder=5,
            alpha=0.7,
        )

        # Ground truth
        ax.plot(
            actual[:, 0],
            actual[:, 1],
            color="black",
            linewidth=2.0,
            label="Ground truth",
            zorder=4,
        )

        # Model prediction
        preds = predictions[model_name]
        color, _ = _get_model_style(idx)
        ax.plot(
            preds[:, 0],
            preds[:, 1],
            color=color,
            linewidth=1.5,
            label=model_name,
            zorder=3,
        )

        ax.set_xlim(x_min - margin, x_max + margin)
        ax.set_ylim(y_min - margin, y_max + margin)
        ax.set_aspect("equal")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row, col].set_visible(False)

    fig.suptitle(
        f"Per-Model Trajectory: {trajectory_name}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_raw_vs_filtered(
    raw_predictions: Dict[str, np.ndarray],
    filtered_predictions: Dict[str, np.ndarray],
    actual: np.ndarray,
    sensor_positions: np.ndarray,
    trajectory_name: str,
    output_path: Path,
    room_limits: Tuple[float, float, float, float],
    dpi: int = 150,
) -> None:
    """Plot raw vs Kalman-filtered predictions side by side for each model.

    Creates a grid where each row is a model, left column is raw prediction,
    right column is Kalman-filtered prediction.

    Args:
        raw_predictions: Mapping of model_name to raw predicted positions (n, 2).
        filtered_predictions: Mapping of model_name to filtered positions (n, 2).
        actual: Ground truth positions, shape (n, 2).
        sensor_positions: Sensor (x, y) positions, shape (12, 2).
        trajectory_name: Name of the trajectory for the title.
        output_path: Path to save the plot.
        room_limits: Tuple of (x_min, y_min, x_max, y_max).
        dpi: Resolution for saved figure.
    """
    # Match raw models to their filtered counterparts
    model_names = [name for name in raw_predictions if f"{name} + KF" in filtered_predictions]
    n_models = len(model_names)
    if n_models == 0:
        return

    fig, axes = plt.subplots(n_models, 2, figsize=(12, 5 * n_models))
    if n_models == 1:
        axes = axes.reshape(1, 2)

    x_min, y_min, x_max, y_max = room_limits
    margin = 1.0

    for row_idx, model_name in enumerate(model_names):
        for col_idx, (title_suffix, preds) in enumerate([
            ("Raw", raw_predictions[model_name]),
            ("+ Kalman Filter", filtered_predictions[f"{model_name} + KF"]),
        ]):
            ax = axes[row_idx, col_idx]

            # Room boundary
            room_rect = Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                linewidth=1.5,
                edgecolor="gray",
                facecolor="none",
            )
            ax.add_patch(room_rect)

            # Sensors
            ax.scatter(
                sensor_positions[:, 0],
                sensor_positions[:, 1],
                marker="^",
                s=50,
                c="gray",
                zorder=5,
                alpha=0.6,
            )

            # Ground truth
            ax.plot(
                actual[:, 0],
                actual[:, 1],
                color="black",
                linewidth=2.0,
                label="Ground truth",
                zorder=4,
            )

            # Prediction
            color, _ = _get_model_style(row_idx)
            ax.plot(
                preds[:, 0],
                preds[:, 1],
                color=color,
                linewidth=1.5,
                label=f"{model_name} {title_suffix}",
                zorder=3,
            )

            ax.set_xlim(x_min - margin, x_max + margin)
            ax.set_ylim(y_min - margin, y_max + margin)
            ax.set_aspect("equal")
            ax.set_title(f"{model_name} — {title_suffix}", fontsize=11)
            ax.grid(True, alpha=0.2)
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Raw vs Kalman Filtered: {trajectory_name}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cdf_split(
    all_metrics: Dict[str, List[ModelMetrics]],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Plot CDF split into two subplots: raw models and filtered models.

    Left subplot shows raw model CDFs, right subplot shows Kalman-filtered CDFs.

    Args:
        all_metrics: Mapping of model_name to list of per-trajectory ModelMetrics.
        output_path: Path to save the plot.
        dpi: Resolution for saved figure.
    """
    raw_models = {k: v for k, v in all_metrics.items() if "+ KF" not in k}
    filtered_models = {k: v for k, v in all_metrics.items() if "+ KF" in k}

    fig, (ax_raw, ax_filt) = plt.subplots(1, 2, figsize=(14, 6))

    # Raw models CDF
    for i, (model_name, metrics_list) in enumerate(raw_models.items()):
        if not metrics_list:
            continue
        all_errors = np.concatenate([m.errors for m in metrics_list])
        sorted_errors = np.sort(all_errors)
        cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        color, _ = _get_model_style(i)
        ax_raw.plot(sorted_errors, cdf, color=color, linewidth=2.0, label=model_name)

    ax_raw.set_xlabel("Positioning Error (m)", fontsize=11)
    ax_raw.set_ylabel("Cumulative Probability", fontsize=11)
    ax_raw.set_title("CDF — Raw Models", fontsize=12)
    ax_raw.legend(loc="lower right", fontsize=9)
    ax_raw.grid(True, alpha=0.3)
    ax_raw.set_xlim(left=0)
    ax_raw.set_ylim(0, 1)

    # Filtered models CDF
    for i, (model_name, metrics_list) in enumerate(filtered_models.items()):
        if not metrics_list:
            continue
        all_errors = np.concatenate([m.errors for m in metrics_list])
        sorted_errors = np.sort(all_errors)
        cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        color, _ = _get_model_style(i)
        ax_filt.plot(sorted_errors, cdf, color=color, linewidth=2.0, label=model_name)

    ax_filt.set_xlabel("Positioning Error (m)", fontsize=11)
    ax_filt.set_ylabel("Cumulative Probability", fontsize=11)
    ax_filt.set_title("CDF — Kalman Filtered Models", fontsize=12)
    ax_filt.legend(loc="lower right", fontsize=9)
    ax_filt.grid(True, alpha=0.3)
    ax_filt.set_xlim(left=0)
    ax_filt.set_ylim(0, 1)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
