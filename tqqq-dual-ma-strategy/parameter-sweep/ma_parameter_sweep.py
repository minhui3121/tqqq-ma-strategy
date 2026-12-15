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
from plot_ma_sweep_heatmap import generate_heatmaps


PERIOD_START = "2010-02-11"

SHORT_MA_VALUES = list(range(20, 151, 10))
LONG_MA_VALUES = list(range(60, 301, 10))
MIN_LONG_MA_GAP = 20
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_CONTINUOUS_INVESTMENT_AMOUNT = 10_000.0

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
RESULTS_CSV = OUTPUT_DIR / "ma_parameter_sweep_results.csv"
SUMMARY_MD = OUTPUT_DIR / "ma_parameter_sweep_summary.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an MA parameter sweep for the TQQQ strategy.",
    )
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


def evaluate_candidate(
    candidate_data: pd.DataFrame,
    short_ma: int,
    long_ma: int,
    initial_capital: float,
    deposits: dict[pd.Timestamp, float] | None = None,
) -> dict[str, float | int]:
    """Evaluate a single moving-average parameter combination."""

    signal_data = generate_signals(
        candidate_data,
        short_window=short_ma,
        long_window=long_ma,
    )
    backtest_result = run_backtest(
        signal_data,
        initial_capital=initial_capital,
        deposits=deposits,
    )
    total_invested = float(backtest_result.data["cumulative_invested"].iloc[-1])
    metrics = calculate_performance_metrics(
        backtest_result.data,
        initial_capital=backtest_result.initial_capital,
        total_invested=total_invested,
    )

    position_changes = backtest_result.data["position"].astype(int).ne(
        backtest_result.data["position"].astype(int).shift(1).fillna(0)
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
        "final_value": float(backtest_result.data["portfolio_value"].iloc[-1]),
    }


def main() -> None:
    args = parse_args()
    # Load the same pre-start history for each pair to warm up both moving averages.
    candidates: list[tuple[int, int]] = []
    for short_ma in SHORT_MA_VALUES:
        for long_ma in LONG_MA_VALUES:
            if long_ma <= short_ma + MIN_LONG_MA_GAP:
                continue
            candidates.append((int(short_ma), int(long_ma)))

    reference_data = load_qqq_and_tqqq_data(
        args.start,
        args.end,
        short_window=SHORT_MA_VALUES[0],
        long_window=LONG_MA_VALUES[-1],
    )
    deposits = None
    if args.continuous_investment_amount > 0:
        deposits = generate_annual_deposits(
            reference_data,
            deposit_amount=args.continuous_investment_amount,
        )

    candidate_results: list[dict[str, float | int]] = []

    total_candidates = len(candidates)
    next_progress_percentage = 10
    for completed_count, (short_ma, long_ma) in enumerate(candidates, start=1):
        try:
            candidate_data = load_qqq_and_tqqq_data(
                args.start,
                args.end,
                short_window=short_ma,
                long_window=long_ma,
            )
            candidate_results.append(
                evaluate_candidate(
                    candidate_data,
                    short_ma,
                    long_ma,
                    initial_capital=args.initial_capital,
                    deposits=deposits,
                )
            )
        except Exception as exc:  # pragma: no cover - diagnostic
            print(f"Combo failed short_ma={short_ma} long_ma={long_ma}: {exc}")

        while completed_count * 100 >= next_progress_percentage * total_candidates:
            print(
                f"Progress: {next_progress_percentage}% "
                f"({completed_count}/{total_candidates} combinations)"
            )
            next_progress_percentage += 10

    results = pd.DataFrame(candidate_results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)

    ranked_results = results.sort_values("annualized_return", ascending=False, kind="stable")
    best_candidate = ranked_results.iloc[0]
    annual_contribution = (
        f"${args.continuous_investment_amount:,.2f}"
        if args.continuous_investment_amount > 0
        else "Disabled"
    )
    best_candidate_summary = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Short MA | {int(best_candidate['short_ma'])} |",
        f"| Long MA | {int(best_candidate['long_ma'])} |",
        f"| Total return | {best_candidate['total_return']:,.2%} |",
        f"| Annualized return | {best_candidate['annualized_return']:,.2%} |",
        f"| Max drawdown | {best_candidate['max_drawdown']:,.2%} |",
        f"| Sharpe ratio | {best_candidate['sharpe_ratio']:.2f} |",
        f"| Position changes | {int(best_candidate['position_changes'])} |",
        f"| Total invested | ${best_candidate['total_invested']:,.2f} |",
        f"| Final value | ${best_candidate['final_value']:,.2f} |",
    ]

    top_candidates = [
        "| Short MA | Long MA | Total Return | Annualized Return | Max Drawdown | "
        "Sharpe Ratio | Position Changes | Total Invested | Final Value |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in ranked_results.head(10).itertuples(index=False):
        top_candidates.append(
            f"| {candidate.short_ma:d} | {candidate.long_ma:d} | "
            f"{candidate.total_return:,.2%} | {candidate.annualized_return:,.2%} | "
            f"{candidate.max_drawdown:,.2%} | {candidate.sharpe_ratio:.2f} | "
            f"{candidate.position_changes:d} | ${candidate.total_invested:,.2f} | "
            f"${candidate.final_value:,.2f} |"
        )

    summary = [
        "# MA Parameter Sweep",
        "",
        f"Period: {reference_data.index.min():%Y-%m-%d} to {reference_data.index.max():%Y-%m-%d}",
        f"Initial capital: ${args.initial_capital:,.2f}",
        f"Annual contribution: {annual_contribution}",
        "",
        "## Best Candidate (full period)",
        "",
        *best_candidate_summary,
        "",
        "## Top 10 (by annualized return)",
        "",
        *top_candidates,
        "",
        "## Notes",
        "",
        (
            "- Total return and annualized return use total invested capital "
            "(initial capital plus contributions) as their basis."
        ),
        "- Annualized return does not adjust for the timing of contributions.",
        (
            "- This single-period sweep selects the best-performing MA pair over the "
            "entire given range (no train/test split)."
        ),
        (
            "- Use with caution: single-period winners can be prone to overfitting "
            "to the chosen window."
        ),
    ]

    SUMMARY_MD.write_text("\n".join(summary) + "\n", encoding="utf-8")
    heatmap_path = generate_heatmaps(RESULTS_CSV)

    print(f"Saved results to: {RESULTS_CSV}")
    print(f"Saved summary to: {SUMMARY_MD}")
    print(f"Saved heatmaps to: {heatmap_path}")
    print(
        f"Best candidate: short MA {int(best_candidate['short_ma'])}, "
        f"long MA {int(best_candidate['long_ma'])} "
        f"(annualized return {best_candidate['annualized_return']:.2%})"
    )


if __name__ == "__main__":
    main()
