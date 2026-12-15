from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKTEST_DIR = PROJECT_ROOT / "backtest"
if str(BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(BACKTEST_DIR))

from src.backtest import run_backtest
from src.data_loader import generate_annual_deposits, load_qqq_and_tqqq_data
from src.metrics import calculate_performance_metrics
from src.strategy import generate_signals
from plot_sma_sweep_heatmap import generate_heatmaps


PERIOD_START = "2010-02-11"

SHORT_MA_VALUES = list(range(20, 151, 10))
LONG_MA_VALUES = list(range(60, 301, 10))
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_CONTINUOUS_INVESTMENT_AMOUNT = 10_000.0

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
RESULTS_CSV = OUTPUT_DIR / "sma_parameter_sweep_results.csv"
SUMMARY_MD = OUTPUT_DIR / "sma_parameter_sweep_summary.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an SMA parameter sweep for the TQQQ strategy.")
    parser.add_argument("--start", default=PERIOD_START, help="Start date in YYYY-MM-DD format.")
    parser.add_argument(
        "--end",
        default=None,
        help="End date in YYYY-MM-DD format; defaults to the latest available local data.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=DEFAULT_INITIAL_CAPITAL,
        help="Starting portfolio value.",
    )
    parser.add_argument(
        "--continuous-investment-amount",
        type=float,
        default=DEFAULT_CONTINUOUS_INVESTMENT_AMOUNT,
        help=(
            "Amount to add annually after the first backtest year; "
            "set to 0 to disable (default: 10000)."
        ),
    )
    args = parser.parse_args()
    if args.initial_capital <= 0:
        parser.error("--initial-capital must be positive.")
    if args.continuous_investment_amount < 0:
        parser.error("--continuous-investment-amount must be non-negative.")
    return args


def evaluate(
    data: pd.DataFrame,
    short_ma: int,
    long_ma: int,
    initial_capital: float,
    deposits: dict[pd.Timestamp, float] | None = None,
) -> dict[str, float | int]:
    """Evaluate a single SMA parameter combination."""

    signal = generate_signals(data, short_window=short_ma, long_window=long_ma)
    result = run_backtest(
        signal,
        initial_capital=initial_capital,
        deposits=deposits,
    )
    total_invested = float(result.data["cumulative_invested"].iloc[-1])
    metrics = calculate_performance_metrics(
        result.data,
        initial_capital=result.initial_capital,
        total_invested=total_invested,
    )

    position_changes = result.data["position"].astype(int).ne(
        result.data["position"].astype(int).shift(1).fillna(0)
    ).sum()

    return {
        "short_ma": short_ma,
        "long_ma": long_ma,
        "total_return": metrics["total_return"],
        "annualized_return": metrics["annualized_return"],
        "max_drawdown": metrics["max_drawdown"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "position_changes": int(position_changes),
        "total_invested": total_invested,
        "final_value": float(result.data["portfolio_value"].iloc[-1]),
    }


def main() -> None:
    args = parse_args()
    period_start = args.start
    period_end = args.end

    # Load the same pre-start history for each pair to warm up both SMAs.
    candidates: list[tuple[int, int]] = []
    for short_ma in SHORT_MA_VALUES:
        for long_ma in LONG_MA_VALUES:
            if long_ma <= short_ma + 20:
                continue
            candidates.append((int(short_ma), int(long_ma)))

    # Load data once to generate deposits if needed
    sample_data = load_qqq_and_tqqq_data(
        period_start,
        period_end,
        short_window=SHORT_MA_VALUES[0],
        long_window=LONG_MA_VALUES[-1],
    )
    deposits = None
    if args.continuous_investment_amount > 0:
        deposits = generate_annual_deposits(
            sample_data,
            deposit_amount=args.continuous_investment_amount,
        )

    records: list[dict[str, float | int]] = []

    for short_ma, long_ma in candidates:
        try:
            print(f"Evaluating short_ma={short_ma}, long_ma={long_ma}...")
            base = load_qqq_and_tqqq_data(
                period_start,
                period_end,
                short_window=short_ma,
                long_window=long_ma,
            )
            records.append(
                evaluate(
                    base,
                    short_ma,
                    long_ma,
                    initial_capital=args.initial_capital,
                    deposits=deposits,
                )
            )
        except Exception as exc:  # pragma: no cover - diagnostic
            print(f"Combo failed short_ma={short_ma} long_ma={long_ma}: {exc}")

    df = pd.DataFrame(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False)

    ranked_results = df.sort_values("annualized_return", ascending=False, kind="stable")
    best = ranked_results.iloc[0]
    annual_contribution = (
        f"${args.continuous_investment_amount:,.2f}"
        if args.continuous_investment_amount > 0
        else "Disabled"
    )

    summary = [
        "# SMA Parameter Sweep",
        "",
        f"Period: {sample_data.index.min():%Y-%m-%d} to {sample_data.index.max():%Y-%m-%d}",
        f"Initial capital: ${args.initial_capital:,.2f}",
        f"Annual contribution: {annual_contribution}",
        "",
        "## Best Candidate (full period)",
        "",
        best.to_string(),
        "",
        "## Top 10 (by annualized return)",
        "",
        ranked_results.head(10).to_string(index=False),
        "",
        "## Notes",
        "",
        "- Total return and annualized return use total invested capital (initial capital plus contributions) as their basis.",
        "- Annualized return does not adjust for the timing of contributions.",
        "- This single-period sweep selects the best-performing SMA pair over the entire given range (no train/test split).",
        "- Use with caution: single-period winners can be prone to overfitting to the chosen window.",
    ]

    SUMMARY_MD.write_text("\n".join(summary) + "\n", encoding="utf-8")
    heatmap_path = generate_heatmaps(RESULTS_CSV)

    print(f"Saved results to: {RESULTS_CSV}")
    print(f"Saved summary to: {SUMMARY_MD}")
    print(f"Saved heatmaps to: {heatmap_path}")
    print("Best candidate:\n", best.to_dict())


if __name__ == "__main__":
    main()
