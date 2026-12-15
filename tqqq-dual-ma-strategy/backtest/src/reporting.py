"""Export backtest tables and summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.metrics import Trade, TradeStatistics


def format_annual_portfolio_returns(annual_returns: pd.DataFrame) -> str:
    """Format annual portfolio returns in fixed-width columns."""

    header = (
        f"{'Year':>4} | {'Start Date':^10} | {'Start Value':>16} | "
        f"{'End Date':^10} | {'End Value':>16} | {'Return':>9}"
    )
    rows = [
        f"{row.year:>4} | {row.start_date:%Y-%m-%d} | ${row.start_value:>15,.2f} | "
        f"{row.end_date:%Y-%m-%d} | ${row.end_value:>15,.2f} | {row.annual_return:>9.2%}"
        for row in annual_returns.itertuples(index=False)
    ]
    return "\n".join([header, *rows])


def format_position_and_trade_statistics(
    held_sessions: int,
    total_sessions: int,
    open_position_at_end: bool,
    trade_statistics: TradeStatistics,
) -> str:
    """Format time-in-market and completed-trade statistics."""

    exposure_percentage = held_sessions / total_sessions * 100
    win_rate = trade_statistics["win_rate"]
    average_holding_days = trade_statistics["average_holding_days"]
    average_winning_return = trade_statistics["average_winning_return"]
    average_losing_return = trade_statistics["average_losing_return"]

    win_rate_text = f"{win_rate:.1%}" if win_rate is not None else "N/A"
    holding_period_text = (
        f"{average_holding_days:.1f} calendar days"
        if average_holding_days is not None
        else "N/A"
    )
    average_winning_return_text = (
        f"{average_winning_return:+.1%}" if average_winning_return is not None else "N/A"
    )
    average_losing_return_text = (
        f"{average_losing_return:+.1%}" if average_losing_return is not None else "N/A"
    )

    return "\n".join(
        [
            (
                f"Position held: {held_sessions:,} / {total_sessions:,} trading days "
                f"({exposure_percentage:.1f}%)"
            ),
            f"Open position at period end: {'Yes' if open_position_at_end else 'No'}",
            f"Completed trades: {trade_statistics['completed_trades']}",
            f"Wins: {trade_statistics['winning_trades']} ({win_rate_text} win rate)",
            f"Losses: {trade_statistics['losing_trades']}",
            f"Breakeven trades: {trade_statistics['breakeven_trades']}",
            f"Average holding period: {holding_period_text}",
            (
                "Average win/loss price return: "
                f"{average_winning_return_text} / {average_losing_return_text}"
            ),
        ]
    )


def export_trades_to_csv(
    trades: list[Trade],
    output_file: str | Path = "trades.csv",
) -> None:
    """Write completed trades and their returns to CSV."""

    export_rows = []
    cumulative_pnl = 0.0

    for trade_number, trade in enumerate(trades, start=1):
        entry_value = trade["shares"] * trade["entry_price"]
        exit_value = trade["shares"] * trade["exit_price"]
        pnl_dollars = exit_value - entry_value
        cumulative_pnl += pnl_dollars

        export_rows.append(
            {
                "trade_num": trade_number,
                "entry_date": trade["entry_date"].strftime("%Y-%m-%d"),
                "entry_price": round(trade["entry_price"], 2),
                "shares": round(trade["shares"], 4),
                "entry_value": round(entry_value, 2),
                "exit_date": trade["exit_date"].strftime("%Y-%m-%d"),
                "exit_price": round(trade["exit_price"], 2),
                "exit_value": round(exit_value, 2),
                "trade_return_pct": f"{trade['trade_return'] * 100:.2f}%",
                "trade_return_decimal": round(trade["trade_return"], 4),
                "pnl_dollars": round(pnl_dollars, 2),
                "cumulative_pnl": round(cumulative_pnl, 2),
                "days_held": (trade["exit_date"] - trade["entry_date"]).days,
            }
        )

    pd.DataFrame(export_rows).to_csv(output_file, index=False)


def export_daily_portfolio_to_csv(
    backtest_data: pd.DataFrame,
    initial_capital: float,
    output_file: str | Path = "portfolio_daily.csv",
) -> None:
    """Write the daily portfolio state and returns to CSV."""

    portfolio_values = backtest_data["portfolio_value"]
    rolling_peaks = portfolio_values.cummax()
    export_rows = []

    for row_number, (date, daily_row) in enumerate(backtest_data.iterrows()):
        portfolio_value = daily_row["portfolio_value"]
        rolling_peak = rolling_peaks.iloc[row_number]
        drawdown = portfolio_value / rolling_peak - 1.0 if rolling_peak > 0 else 0.0

        daily_return_pct = ""
        if row_number > 0:
            previous_value = portfolio_values.iloc[row_number - 1]
            daily_return = portfolio_value / previous_value - 1.0 if previous_value > 0 else 0.0
            daily_return_pct = f"{daily_return * 100:.2f}%"

        cumulative_invested = daily_row.get("cumulative_invested", initial_capital)
        return_basis = (
            float(cumulative_invested)
            if pd.notna(cumulative_invested) and cumulative_invested > 0
            else initial_capital
        )

        export_rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "qqq_close": round(daily_row.get("QQQ_Close", 0), 2),
                "tqqq_open": round(daily_row.get("TQQQ_Open", 0), 2),
                "tqqq_close": round(daily_row.get("TQQQ_Close", 0), 2),
                "trade_price": (
                    round(daily_row["trade_price"], 4)
                    if "trade_price" in daily_row and not pd.isna(daily_row["trade_price"])
                    else ""
                ),
                "sma80": (
                    round(daily_row["sma80"], 2)
                    if "sma80" in daily_row and not pd.isna(daily_row["sma80"])
                    else ""
                ),
                "sma190": (
                    round(daily_row["sma190"], 2)
                    if "sma190" in daily_row and not pd.isna(daily_row["sma190"])
                    else ""
                ),
                "position": int(daily_row.get("position", 0)),
                "shares": round(daily_row.get("shares", 0), 4),
                "cash": round(daily_row.get("cash", 0), 2),
                "deposit": round(daily_row.get("deposit", 0), 2),
                "cumulative_invested": round(daily_row.get("cumulative_invested", 0), 2),
                "portfolio_value": round(portfolio_value, 2),
                "portfolio_return_pct": f"{(portfolio_value / return_basis - 1) * 100:.2f}%",
                "daily_return_pct": daily_return_pct,
                "drawdown_pct": f"{drawdown * 100:.2f}%",
                "trade_executed": int(daily_row.get("trade_executed", 0)),
            }
        )

    pd.DataFrame(export_rows).to_csv(output_file, index=False)


def export_signals_to_csv(
    backtest_data: pd.DataFrame,
    output_file: str | Path = "signals.csv",
) -> None:
    """Write daily signal values to CSV."""

    export_rows = []

    for date, daily_row in backtest_data.iterrows():
        export_rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "qqq_close": round(daily_row.get("QQQ_Close", 0), 2),
                "sma80": (
                    round(daily_row["sma80"], 2)
                    if "sma80" in daily_row and not pd.isna(daily_row["sma80"])
                    else ""
                ),
                "sma190": (
                    round(daily_row["sma190"], 2)
                    if "sma190" in daily_row and not pd.isna(daily_row["sma190"])
                    else ""
                ),
                "buy_signal": int(daily_row.get("buy_signal", 0)),
                "sell_signal": int(daily_row.get("sell_signal", 0)),
                "target_position": int(daily_row.get("target_position", 0)),
            }
        )

    pd.DataFrame(export_rows).to_csv(output_file, index=False)


def export_backtest_summary(
    *,
    annual_returns: pd.DataFrame,
    metrics: dict[str, float],
    initial_capital: float,
    total_invested: float,
    ending_value: float,
    max_drawdown: float,
    max_drawdown_date: pd.Timestamp,
    peak_value: float,
    trough_value: float,
    position_and_trade_summary: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    output_file: str | Path = "backtest_summary.txt",
) -> None:
    """Write annual returns and performance metrics to a text summary."""

    content = f"""
BACKTEST SUMMARY REPORT
{"=" * 70}

Period: {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d}
Initial Capital: ${initial_capital:,.2f}
Total Invested: ${total_invested:,.2f}
Ending Portfolio Value: ${ending_value:,.2f}

PERFORMANCE METRICS
{"-" * 70}
Total Return: {metrics["total_return"]:.2%}
Annualized Return: {metrics["annualized_return"]:.2%}
Max Drawdown: {metrics["max_drawdown"]:.2%}
Sharpe Ratio: {metrics["sharpe_ratio"]:.2f}

POSITION AND TRADE STATISTICS
{"-" * 70}
{position_and_trade_summary}

ANNUAL PORTFOLIO RETURNS
{"-" * 70}
{format_annual_portfolio_returns(annual_returns)}

MAX DRAWDOWN
{"-" * 70}
Date: {max_drawdown_date:%Y-%m-%d}
Peak Value: ${peak_value:,.2f}
Trough Value: ${trough_value:,.2f}
Drawdown: {max_drawdown:.2%}

{"=" * 70}
"""

    Path(output_file).write_text(content, encoding="utf-8")
