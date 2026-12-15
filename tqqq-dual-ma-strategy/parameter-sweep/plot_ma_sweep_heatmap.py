from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path(__file__).resolve().parent / "results"
INPUT_CSV = RESULTS_DIR / "ma_parameter_sweep_results.csv"
OUTPUT_PNG = RESULTS_DIR / "ma_parameter_sweep_heatmaps.png"


def _to_matrix(df: pd.DataFrame, metric: str) -> tuple[np.ndarray, list[int], list[int]]:
    short_ma_values = sorted(df["short_ma"].astype(int).unique().tolist())
    long_ma_values = sorted(df["long_ma"].astype(int).unique().tolist())

    matrix = np.full((len(short_ma_values), len(long_ma_values)), np.nan, dtype=float)
    short_ma_indices = {value: index for index, value in enumerate(short_ma_values)}
    long_ma_indices = {value: index for index, value in enumerate(long_ma_values)}

    for _, row in df.iterrows():
        short_ma = int(row["short_ma"])
        long_ma = int(row["long_ma"])
        matrix[short_ma_indices[short_ma], long_ma_indices[long_ma]] = float(row[metric])

    return matrix, short_ma_values, long_ma_values


def _plot_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    short_ma_values: list[int],
    long_ma_values: list[int],
    metric: str,
) -> None:
    image = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
    )

    ax.set_title(metric.replace("_", " ").title())
    ax.set_xlabel("Long MA period")
    ax.set_ylabel("Short MA period")

    ax.set_xticks(np.arange(len(long_ma_values)))
    ax.set_xticklabels(long_ma_values, rotation=90, fontsize=8)
    ax.set_yticks(np.arange(len(short_ma_values)))
    ax.set_yticklabels(short_ma_values, fontsize=8)

    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(metric, rotation=270, labelpad=12)

    if np.isfinite(matrix).any():
        best_index = np.nanargmax(matrix)
        best_row, best_column = np.unravel_index(best_index, matrix.shape)
        ax.scatter(best_column, best_row, marker="x", s=100, linewidths=2)


def generate_heatmaps(
    input_csv: Path = INPUT_CSV,
    output_png: Path = OUTPUT_PNG,
) -> Path:
    """Generate heatmaps from a parameter-sweep results CSV."""

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input file: {input_csv}")

    df = pd.read_csv(input_csv)
    required_columns = {
        "short_ma",
        "long_ma",
        "sharpe_ratio",
        "annualized_return",
        "max_drawdown",
        "final_value",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Input CSV missing columns: {sorted(missing_columns)}")

    metrics_to_plot = ["sharpe_ratio", "annualized_return", "max_drawdown", "final_value"]
    fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)

    for axis, metric in zip(axes.ravel(), metrics_to_plot):
        matrix, short_ma_values, long_ma_values = _to_matrix(df, metric)
        _plot_heatmap(axis, matrix, short_ma_values, long_ma_values, metric)

    fig.suptitle("MA Parameter Sweep Heatmaps", fontsize=16)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output_png, dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_png


def main() -> None:
    output_png = generate_heatmaps()
    print(f"Saved heatmaps to: {output_png}")


if __name__ == "__main__":
    main()
