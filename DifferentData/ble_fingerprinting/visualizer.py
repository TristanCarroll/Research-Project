"""Visualization module for BLE fingerprinting positioning results.

Generates publication-quality plots for temporal degradation analysis,
CDF curves, furniture comparison, and scatter predictions.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import AntennaConfig, FURNITURE_DAYS

if TYPE_CHECKING:
    from .evaluator import DayMetrics
    from .predictor import PredictionResult

logger = logging.getLogger(__name__)

# Minimum DPI for saved plots
_MIN_DPI = 150

# Style configuration for antenna configs
_CONFIG_STYLES = {
    AntennaConfig.MONOPOLE: {"color": "#1f77b4", "marker": "o", "label": "Monopole"},
    AntennaConfig.FS_LWA: {"color": "#ff7f0e", "marker": "s", "label": "FS-LWA"},
    AntennaConfig.COMBINED: {"color": "#2ca02c", "marker": "^", "label": "Combined"},
}


def _ensure_output_dir(output_path: Path) -> None:
    """Create the output directory if it doesn't exist."""
    output_path.parent.mkdir(parents=True, exist_ok=True)


def _resolve_dpi(dpi: int) -> int:
    """Ensure DPI meets the minimum threshold."""
    return max(dpi, _MIN_DPI)


def plot_temporal_degradation(
    metrics: List["DayMetrics"],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Generate a line plot of mean positioning error vs days since calibration.

    Plots one series per antenna system configuration (monopole, FS-LWA, combined).

    Args:
        metrics: List of DayMetrics containing evaluation results.
        output_path: Path where the PNG file will be saved.
        dpi: Resolution for the saved image (minimum 150).
    """
    _ensure_output_dir(output_path)
    dpi = _resolve_dpi(dpi)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Group metrics by antenna config, using only standard variant
    for config in AntennaConfig:
        style = _CONFIG_STYLES[config]
        config_metrics = [
            m for m in metrics
            if m.antenna_config == config and m.variant == "standard"
        ]
        if not config_metrics:
            continue

        # Sort by day
        config_metrics.sort(key=lambda m: m.day)
        days = [m.day for m in config_metrics]
        mean_errors = [m.mean_error for m in config_metrics]

        ax.plot(
            days,
            mean_errors,
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
            linewidth=2,
            markersize=6,
        )

    ax.set_xlabel("Days Since Calibration (days)")
    ax.set_ylabel("Mean Positioning Error (meters)")
    ax.set_title("Temporal Degradation of Positioning Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", format="png")
    plt.close(fig)
    logger.info(f"Saved temporal degradation plot to {output_path}")


def plot_cdf(
    metrics: List["DayMetrics"],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Generate CDF plots of positioning error.

    Plots cumulative probability vs error with one curve per antenna
    configuration per test day.

    Args:
        metrics: List of DayMetrics containing CDF pairs.
        output_path: Path where the PNG file will be saved.
        dpi: Resolution for the saved image (minimum 150).
    """
    _ensure_output_dir(output_path)
    dpi = _resolve_dpi(dpi)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Line styles for different days
    days_in_metrics = sorted(set(m.day for m in metrics if m.variant == "standard"))
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]

    for config in AntennaConfig:
        style = _CONFIG_STYLES[config]
        config_metrics = [
            m for m in metrics
            if m.antenna_config == config and m.variant == "standard"
        ]
        if not config_metrics:
            continue

        config_metrics.sort(key=lambda m: m.day)

        for i, m in enumerate(config_metrics):
            if not m.cdf_pairs:
                continue

            errors = [pair[0] for pair in m.cdf_pairs]
            probabilities = [pair[1] for pair in m.cdf_pairs]

            day_idx = days_in_metrics.index(m.day) if m.day in days_in_metrics else i
            ls = linestyles[day_idx % len(linestyles)]

            ax.plot(
                errors,
                probabilities,
                color=style["color"],
                linestyle=ls,
                label=f"{style['label']} Day {m.day}",
                linewidth=1.5,
            )

    ax.set_xlabel("Positioning Error (meters)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("CDF of Positioning Error by Configuration and Test Day")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", format="png")
    plt.close(fig)
    logger.info(f"Saved CDF plot to {output_path}")


def plot_furniture_comparison(
    metrics: List["DayMetrics"],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Generate a bar chart comparing standard vs with_furniture conditions.

    Groups bars by test day (days 15, 22, 29, 51, 94) with separate bars
    for standard and with_furniture conditions.

    Args:
        metrics: List of DayMetrics containing evaluation results.
        output_path: Path where the PNG file will be saved.
        dpi: Resolution for the saved image (minimum 150).
    """
    _ensure_output_dir(output_path)
    dpi = _resolve_dpi(dpi)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Filter to furniture days only
    furniture_metrics = [m for m in metrics if m.day in FURNITURE_DAYS]
    if not furniture_metrics:
        # Create empty plot with message
        ax.text(
            0.5, 0.5, "No furniture comparison data available",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_title("Standard vs With Furniture: Mean Positioning Error")
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight", format="png")
        plt.close(fig)
        return

    configs = [c for c in AntennaConfig]
    n_configs = len(configs)
    n_days = len(FURNITURE_DAYS)

    # Bar positioning
    x = np.arange(n_days)
    total_bars_per_group = n_configs * 2  # standard + furniture for each config
    bar_width = 0.8 / total_bars_per_group

    for config_idx, config in enumerate(configs):
        style = _CONFIG_STYLES[config]

        standard_errors = []
        furniture_errors = []

        for day in FURNITURE_DAYS:
            std_metric = next(
                (m for m in furniture_metrics
                 if m.day == day and m.antenna_config == config
                 and m.variant == "standard"),
                None,
            )
            furn_metric = next(
                (m for m in furniture_metrics
                 if m.day == day and m.antenna_config == config
                 and m.variant == "with_furniture"),
                None,
            )
            standard_errors.append(std_metric.mean_error if std_metric else 0)
            furniture_errors.append(furn_metric.mean_error if furn_metric else 0)

        # Position bars
        offset_std = (config_idx * 2) * bar_width - (total_bars_per_group * bar_width / 2) + bar_width / 2
        offset_furn = (config_idx * 2 + 1) * bar_width - (total_bars_per_group * bar_width / 2) + bar_width / 2

        ax.bar(
            x + offset_std,
            standard_errors,
            bar_width,
            label=f"{style['label']} Standard",
            color=style["color"],
            alpha=0.8,
        )
        ax.bar(
            x + offset_furn,
            furniture_errors,
            bar_width,
            label=f"{style['label']} With Furniture",
            color=style["color"],
            alpha=0.4,
            hatch="//",
        )

    ax.set_xlabel("Days Since Calibration (days)")
    ax.set_ylabel("Mean Positioning Error (meters)")
    ax.set_title("Standard vs With Furniture: Mean Positioning Error")
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in FURNITURE_DAYS])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", format="png")
    plt.close(fig)
    logger.info(f"Saved furniture comparison plot to {output_path}")


def plot_scatter_predictions(
    results: List["PredictionResult"],
    output_path: Path,
    dpi: int = 150,
) -> None:
    """Generate scatter plots of predicted vs actual positions.

    Creates one subplot per antenna configuration showing predicted and
    actual positions with distinct markers.

    Args:
        results: List of PredictionResult containing predicted/actual coordinates.
        output_path: Path where the PNG file will be saved.
        dpi: Resolution for the saved image (minimum 150).
    """
    _ensure_output_dir(output_path)
    dpi = _resolve_dpi(dpi)

    # Group results by antenna config
    configs_present = sorted(
        set(r.antenna_config for r in results),
        key=lambda c: c.value,
    )
    n_configs = len(configs_present) if configs_present else 1

    fig, axes = plt.subplots(1, n_configs, figsize=(6 * n_configs, 6), squeeze=False)

    for idx, config in enumerate(configs_present):
        ax = axes[0, idx]
        style = _CONFIG_STYLES[config]

        config_results = [r for r in results if r.antenna_config == config]

        # Aggregate all predictions and actuals for this config
        all_pred_x = np.concatenate([r.predicted_x for r in config_results])
        all_pred_y = np.concatenate([r.predicted_y for r in config_results])
        all_actual_x = np.concatenate([r.actual_x for r in config_results])
        all_actual_y = np.concatenate([r.actual_y for r in config_results])

        ax.scatter(
            all_actual_x,
            all_actual_y,
            marker="o",
            color="black",
            alpha=0.5,
            s=20,
            label="Actual",
        )
        ax.scatter(
            all_pred_x,
            all_pred_y,
            marker="x",
            color=style["color"],
            alpha=0.6,
            s=20,
            label="Predicted",
        )

        ax.set_xlabel("X Position (meters)")
        ax.set_ylabel("Y Position (meters)")
        ax.set_title(f"Predicted vs Actual Positions — {style['label']}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle("Scatter Plot of Predicted vs Actual Positions", fontsize=14)
    fig.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", format="png")
    plt.close(fig)
    logger.info(f"Saved scatter predictions plot to {output_path}")
