from __future__ import annotations

import pandas as pd

from src.metrics import calculate_trade_statistics
from src.reporting import (
    export_daily_portfolio_to_csv,
    format_position_and_trade_statistics,
)


def test_daily_portfolio_return_uses_that_days_invested_capital(tmp_path) -> None:
    dates = pd.to_datetime(["2020-01-01", "2021-01-04"])
    backtest_data = pd.DataFrame(
        {
            "portfolio_value": [110.0, 220.0],
            "cumulative_invested": [100.0, 200.0],
        },
        index=dates,
    )
    output_file = tmp_path / "portfolio_daily.csv"

    export_daily_portfolio_to_csv(
        backtest_data,
        initial_capital=100.0,
        output_file=output_file,
    )

    exported_data = pd.read_csv(output_file)
    assert exported_data["portfolio_return_pct"].tolist() == ["10.00%", "10.00%"]


def test_trade_statistics_and_summary_format() -> None:
    trades = [
        {
            "entry_date": pd.Timestamp("2020-01-01"),
            "entry_price": 100.0,
            "exit_date": pd.Timestamp("2020-01-06"),
            "exit_price": 120.0,
            "trade_return": 0.2,
            "shares": 1.0,
        },
        {
            "entry_date": pd.Timestamp("2020-02-01"),
            "entry_price": 100.0,
            "exit_date": pd.Timestamp("2020-02-11"),
            "exit_price": 90.0,
            "trade_return": -0.1,
            "shares": 1.0,
        },
        {
            "entry_date": pd.Timestamp("2020-03-01"),
            "entry_price": 100.0,
            "exit_date": pd.Timestamp("2020-03-02"),
            "exit_price": 100.0,
            "trade_return": 0.0,
            "shares": 1.0,
        },
    ]

    statistics = calculate_trade_statistics(trades)
    summary = format_position_and_trade_statistics(
        held_sessions=3,
        total_sessions=10,
        open_position_at_end=True,
        trade_statistics=statistics,
    )

    assert statistics["completed_trades"] == 3
    assert statistics["winning_trades"] == 1
    assert statistics["losing_trades"] == 1
    assert statistics["breakeven_trades"] == 1
    assert statistics["win_rate"] == 1 / 3
    assert statistics["average_holding_days"] == 16 / 3
    assert "Position held: 3 / 10 trading days (30.0%)" in summary
    assert "Wins: 1 (33.3% win rate)" in summary
    assert "Average holding period: 5.3 calendar days" in summary
    assert "Average win/loss price return: +20.0% / -10.0%" in summary
