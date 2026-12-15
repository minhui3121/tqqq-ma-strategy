"""Entry point for the TQQQ moving-average backtesting framework."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import run_backtest
from src.data_loader import generate_annual_deposits, load_qqq_and_tqqq_data
from src.metrics import (
    calculate_annual_portfolio_returns,
    calculate_performance_metrics,
    calculate_position_exposure,
    calculate_trade_statistics,
    extract_trades,
    find_max_drawdown_point,
)
from src.reporting import (
    export_backtest_summary,
    export_daily_portfolio_to_csv,
    export_signals_to_csv,
    export_trades_to_csv,
    format_annual_portfolio_returns,
    format_position_and_trade_statistics,
)
from src.strategy import generate_signals

BACKTEST_OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Backtest a TQQQ SMA strategy.")
    parser.add_argument("--start", default="2010-02-11", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default=None, help="End date in YYYY-MM-DD format.")
    parser.add_argument("--short-ma", type=int, default=80, help="Short moving-average period.")
    parser.add_argument("--long-ma", type=int, default=190, help="Long moving-average period.")
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=100_000.0,
        help="Starting portfolio value.",
    )
    parser.add_argument(
        "--continuous-investment-amount",
        type=float,
        default=10_000.0,
        help="Amount to add every January 1st; set to 0 to disable (default: 10000).",
    )
    args = parser.parse_args()
    if args.continuous_investment_amount < 0:
        parser.error("--continuous-investment-amount must be non-negative.")
    return args


def plot_results(
    backtest_data: pd.DataFrame,
    short_ma: int,
    long_ma: int,
    output_file: Path,
    price_column: str = "QQQ_Close",
) -> None:
    """Plot QQQ price/SMA overlays and the TQQQ portfolio value series."""

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(backtest_data.index, backtest_data[price_column], label="QQQ Close", linewidth=1.4)
    axes[0].plot(
        backtest_data.index,
        backtest_data["sma80"],
        label=f"QQQ SMA {short_ma}",
        linewidth=1.2,
    )
    axes[0].plot(
        backtest_data.index,
        backtest_data["sma190"],
        label=f"QQQ SMA {long_ma}",
        linewidth=1.2,
    )
    axes[0].set_title("QQQ Price with Moving Averages (Signal Generation)")
    axes[0].set_ylabel("QQQ Price")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        backtest_data.index,
        backtest_data["portfolio_value"],
        label="TQQQ Portfolio Value",
        color="black",
    )
    axes[1].set_title("TQQQ Portfolio Value Over Time")
    axes[1].set_ylabel("Portfolio Value ($)")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=100, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(args: argparse.Namespace) -> None:
    """Run the full data, strategy, backtest, metrics, and plotting pipeline."""

    merged_data = load_qqq_and_tqqq_data(
        start_date=args.start,
        end_date=args.end or None,
        short_window=args.short_ma,
        long_window=args.long_ma,
    )

    deposits = None
    continuous_investment = args.continuous_investment_amount > 0
    if continuous_investment:
        deposits = generate_annual_deposits(
            merged_data,
            deposit_amount=args.continuous_investment_amount,
        )

    signal_data = generate_signals(
        merged_data,
        short_window=args.short_ma,
        long_window=args.long_ma,
    )
    backtest_result = run_backtest(
        signal_data,
        initial_capital=args.initial_capital,
        deposits=deposits,
    )

    actual_start = backtest_result.data.index[0]
    actual_end = backtest_result.data.index[-1]
    total_invested = float(backtest_result.data["cumulative_invested"].iloc[-1])
    ending_value = float(backtest_result.data["portfolio_value"].iloc[-1])
    metrics = calculate_performance_metrics(
        backtest_result.data,
        initial_capital=backtest_result.initial_capital,
        total_invested=total_invested,
    )
    annual_returns = calculate_annual_portfolio_returns(backtest_result.data)
    trades = extract_trades(backtest_result.data)
    trade_statistics = calculate_trade_statistics(trades)
    held_sessions, total_sessions = calculate_position_exposure(backtest_result.data)
    position_and_trade_summary = format_position_and_trade_statistics(
        held_sessions=held_sessions,
        total_sessions=total_sessions,
        open_position_at_end=bool(backtest_result.data["position"].iloc[-1]),
        trade_statistics=trade_statistics,
    )

    print("BACKTEST RESULTS")
    print(f"Data period: {actual_start:%Y-%m-%d} to {actual_end:%Y-%m-%d}")
    print(f"Initial Capital: ${args.initial_capital:,.2f}")
    print(f"Total Invested: ${total_invested:,.2f}")
    print(f"Final Value: ${ending_value:,.2f}")

    print("\nPerformance Metrics")
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")

    print("\nPosition and Trade Statistics")
    print("-" * 70)
    print(position_and_trade_summary)

    print("\nAnnual Portfolio Returns")
    print(format_annual_portfolio_returns(annual_returns))

    max_dd_date, peak_value, trough_value = find_max_drawdown_point(backtest_result.data)
    max_drawdown = metrics["max_drawdown"]
    print("\nMax Drawdown")
    print("-" * 70)
    print(f"Date: {max_dd_date.strftime('%Y-%m-%d')}")
    print(f"Peak Value: ${peak_value:,.2f}")
    print(f"Trough Value: ${trough_value:,.2f}")
    print(f"Drawdown: {max_drawdown:.2%}")

    BACKTEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_results(
        backtest_result.data,
        short_ma=args.short_ma,
        long_ma=args.long_ma,
        output_file=BACKTEST_OUTPUT_DIR / "backtest_results.png",
    )

    export_trades_to_csv(
        trades,
        output_file=BACKTEST_OUTPUT_DIR / "trades.csv",
    )
    export_daily_portfolio_to_csv(
        backtest_result.data,
        args.initial_capital,
        output_file=BACKTEST_OUTPUT_DIR / "portfolio_daily.csv",
    )
    export_signals_to_csv(
        backtest_result.data,
        output_file=BACKTEST_OUTPUT_DIR / "signals.csv",
    )
    export_backtest_summary(
        annual_returns=annual_returns,
        metrics=metrics,
        initial_capital=args.initial_capital,
        total_invested=total_invested,
        ending_value=ending_value,
        max_drawdown=max_drawdown,
        max_drawdown_date=max_dd_date,
        peak_value=peak_value,
        trough_value=trough_value,
        position_and_trade_summary=position_and_trade_summary,
        start_date=actual_start,
        end_date=actual_end,
        output_file=BACKTEST_OUTPUT_DIR / "backtest_summary.txt",
    )


def main() -> None:
    """Program entry point."""

    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
