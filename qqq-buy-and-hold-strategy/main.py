"""Backtest a QQQ buy-and-hold baseline with annual contributions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKTEST_DIR = PROJECT_ROOT / "tqqq-dual-ma-strategy" / "backtest"
if str(BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(BACKTEST_DIR))

from src.backtest import run_backtest
from src.data_loader import generate_annual_deposits, load_local_ticker_data
from src.metrics import calculate_annual_portfolio_returns, calculate_performance_metrics

DEFAULT_START_DATE = "2010-02-11"
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_CONTINUOUS_INVESTMENT_AMOUNT = 10_000.0
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest a QQQ buy-and-hold baseline.",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        help="Start date in YYYY-MM-DD format.",
    )
    parser.add_argument("--end", default=None, help="End date in YYYY-MM-DD format.")
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=DEFAULT_INITIAL_CAPITAL,
        help="Starting investment (default: 100000).",
    )
    parser.add_argument(
        "--continuous-investment-amount",
        type=float,
        default=DEFAULT_CONTINUOUS_INVESTMENT_AMOUNT,
        help=(
            "Amount to invest annually after the first backtest year; "
            "set to 0 to disable (default: 10000)."
        ),
    )
    args = parser.parse_args()
    if args.initial_capital <= 0:
        parser.error("--initial-capital must be positive.")
    if args.continuous_investment_amount < 0:
        parser.error("--continuous-investment-amount must be non-negative.")
    try:
        start_date = pd.Timestamp(args.start)
        end_date = pd.Timestamp(args.end) if args.end else None
    except (TypeError, ValueError):
        parser.error("Dates must be valid dates in YYYY-MM-DD format.")
    if end_date is not None and end_date < start_date:
        parser.error("--end must be on or after --start.")
    return args


def _write_daily_results(data: pd.DataFrame, output_file: Path) -> None:
    portfolio = data["portfolio_value"]
    peak_values = portfolio.cummax()
    daily_returns = portfolio.pct_change()
    daily_returns.iloc[0] = float("nan")

    daily_results = pd.DataFrame(
        {
            "date": data.index.strftime("%Y-%m-%d"),
            "qqq_open": data["QQQ_Open"],
            "qqq_close": data["QQQ_Close"],
            "position": data["position"],
            "shares": data["shares"],
            "cash": data["cash"],
            "deposit": data["deposit"],
            "cumulative_invested": data["cumulative_invested"],
            "portfolio_value": portfolio,
            "portfolio_return_pct": (
                portfolio / data["cumulative_invested"] - 1
            )
            * 100,
            "daily_return_pct": daily_returns * 100,
            "drawdown_pct": (portfolio / peak_values - 1) * 100,
            "trade_executed": data["trade_executed"],
        },
        index=data.index,
    )
    daily_results.to_csv(output_file, index=False, float_format="%.4f")


def _write_summary(
    *,
    data: pd.DataFrame,
    metrics: dict[str, float],
    annual_returns: pd.DataFrame,
    initial_capital: float,
    continuous_investment_amount: float,
    output_file: Path,
) -> None:
    total_invested = float(data["cumulative_invested"].iloc[-1])
    contribution_text = (
        f"${continuous_investment_amount:,.2f}"
        if continuous_investment_amount > 0
        else "Disabled"
    )
    annual_return_lines = [
        f"{row.year}: {row.annual_return:.2%} "
        f"({row.start_date:%Y-%m-%d} to {row.end_date:%Y-%m-%d})"
        for row in annual_returns.itertuples(index=False)
    ]
    summary = [
        "QQQ BUY-AND-HOLD BASELINE",
        "=" * 70,
        f"Period: {data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d}",
        f"Initial investment: ${initial_capital:,.2f}",
        f"Annual contribution: {contribution_text}",
        f"Total invested: ${total_invested:,.2f}",
        f"Final value: ${data['portfolio_value'].iloc[-1]:,.2f}",
        "",
        "PERFORMANCE METRICS",
        "-" * 70,
        f"Total return: {metrics['total_return']:.2%}",
        f"Annualized return: {metrics['annualized_return']:.2%}",
        f"Max drawdown: {metrics['max_drawdown']:.2%}",
        f"Sharpe ratio: {metrics['sharpe_ratio']:.2f}",
        "",
        "ANNUAL PORTFOLIO RETURNS",
        "-" * 70,
        *annual_return_lines,
        "",
        (
            "Returns use total invested capital as the basis and annualized return "
            "does not adjust for the timing of contributions."
        ),
        "The strategy remains invested and does not sell QQQ.",
    ]
    output_file.write_text("\n".join(summary) + "\n", encoding="utf-8")


def _plot_results(data: pd.DataFrame, output_file: Path) -> None:
    figure, axis = plt.subplots(figsize=(13, 6))
    axis.plot(data.index, data["portfolio_value"], label="Portfolio value", color="black")
    axis.plot(
        data.index,
        data["cumulative_invested"],
        label="Cumulative invested",
        color="tab:blue",
        linestyle="--",
    )
    axis.set_title("QQQ Buy-and-Hold Baseline")
    axis.set_xlabel("Date")
    axis.set_ylabel("Value ($)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_file, dpi=120, bbox_inches="tight")
    plt.close(figure)


def run_pipeline(args: argparse.Namespace) -> None:
    """Load data, simulate the baseline, and write its reports."""

    requested_start = pd.Timestamp(args.start)
    end_date = args.end or None
    # Include the prior session so the engine can execute the initial buy at
    # the first session in the requested period without look-ahead.
    buffered_start = requested_start - pd.Timedelta(days=10)
    prices = load_local_ticker_data(
        "QQQ",
        start_date=buffered_start,
        end_date=end_date,
        price_column="Close",
    )
    tqqq_dates = load_local_ticker_data(
        "TQQQ",
        start_date=buffered_start,
        end_date=end_date,
        price_column="Close",
    ).index
    prices = prices.loc[prices.index.isin(tqqq_dates)]
    if prices.empty:
        raise ValueError("No overlapping QQQ/TQQQ data available in the requested date range.")
    if "Open" not in prices.columns:
        raise ValueError("QQQ data is missing the required Open price column.")

    period_prices = prices.loc[prices.index >= requested_start]
    if period_prices.empty:
        raise ValueError("No QQQ data available on or after the requested start date.")

    deposits = None
    if args.continuous_investment_amount > 0:
        deposits = generate_annual_deposits(
            period_prices,
            deposit_amount=args.continuous_investment_amount,
        )

    strategy_data = prices.rename(
        columns={"Open": "QQQ_Open", "Close": "QQQ_Close"}
    ).copy()
    strategy_data["target_position"] = 1
    period_start_date = period_prices.index[0]
    if not (prices.index < period_start_date).any():
        prior_session = strategy_data.iloc[[0]].copy()
        prior_session.index = [period_start_date - pd.Timedelta(days=1)]
        strategy_data = pd.concat([prior_session, strategy_data])

    backtest_result = run_backtest(
        strategy_data,
        initial_capital=args.initial_capital,
        execution_price_column="QQQ_Open",
        mark_price_column="QQQ_Close",
        deposits=deposits,
    )
    result_data = backtest_result.data.loc[backtest_result.data.index >= period_start_date]
    if result_data.empty:
        raise ValueError("No backtest results available in the requested date range.")

    total_invested = float(result_data["cumulative_invested"].iloc[-1])
    metrics = calculate_performance_metrics(
        result_data,
        initial_capital=args.initial_capital,
        total_invested=total_invested,
    )
    annual_returns = calculate_annual_portfolio_returns(result_data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_daily_results(result_data, OUTPUT_DIR / "portfolio_daily.csv")
    _write_summary(
        data=result_data,
        metrics=metrics,
        annual_returns=annual_returns,
        initial_capital=args.initial_capital,
        continuous_investment_amount=args.continuous_investment_amount,
        output_file=OUTPUT_DIR / "baseline_summary.txt",
    )
    _plot_results(result_data, OUTPUT_DIR / "baseline_results.png")

    print("QQQ BUY-AND-HOLD BASELINE")
    print(
        f"Data period: {result_data.index[0]:%Y-%m-%d} "
        f"to {result_data.index[-1]:%Y-%m-%d}"
    )
    print(f"Initial investment: ${args.initial_capital:,.2f}")
    print(f"Total invested: ${total_invested:,.2f}")
    print(f"Final value: ${result_data['portfolio_value'].iloc[-1]:,.2f}")
    print(f"Total return: {metrics['total_return']:.2%}")
    print(f"Annualized return: {metrics['annualized_return']:.2%}")
    print(f"Max drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Sharpe ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Saved results to: {OUTPUT_DIR}")


def main() -> None:
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
