from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.data_loader import generate_annual_deposits
from src.metrics import extract_trades
from src.strategy import generate_signals


def test_annual_deposits_generated_correctly() -> None:
    """Deposits use the first available trading day of each year after the first."""
    index = pd.date_range("2005-01-01", "2010-12-31", freq="B")
    data = pd.DataFrame({"QQQ_Close": np.full(len(index), 100.0)}, index=index)

    deposits = generate_annual_deposits(data, deposit_amount=10_000.0, skip_first_year=True)

    assert len(deposits) == 5
    assert deposits[pd.Timestamp("2006-01-02")] == 10_000.0
    assert all(amount == 10_000.0 for amount in deposits.values())


def test_deposits_increase_cash_in_backtest() -> None:
    """Test that deposits add to cash and cumulative_invested increases."""
    index = pd.date_range("2005-01-01", "2010-12-31", freq="B")
    close = 100.0 * (1.0005 ** np.arange(len(index)))
    data = pd.DataFrame(
        {
            "QQQ_Close": close,
            "TQQQ_Open": close * 1.001,
            "TQQQ_Close": close,
        },
        index=index,
    )

    signals = generate_signals(data, short_window=80, long_window=190)

    deposits = generate_annual_deposits(signals, deposit_amount=10_000.0)

    result = run_backtest(signals, initial_capital=10_000.0, deposits=deposits)

    # Check that cumulative_invested column exists
    assert "cumulative_invested" in result.data.columns
    assert "deposit" in result.data.columns

    for deposit_date, amount in deposits.items():
        assert result.data.loc[deposit_date, "deposit"] == amount

    start_value = result.data["cumulative_invested"].iloc[0]
    assert start_value == 10_000.0

    assert result.data["cumulative_invested"].iloc[-1] == 60_000.0


def test_backtest_runs_without_deposits() -> None:
    """Test that backtest still works with deposits=None (default behavior)."""
    index = pd.date_range("2005-01-01", "2010-12-31", freq="B")
    close = 100.0 * (1.0005 ** np.arange(len(index)))
    data = pd.DataFrame(
        {
            "QQQ_Close": close,
            "TQQQ_Open": close * 1.001,
            "TQQQ_Close": close,
        },
        index=index,
    )

    signals = generate_signals(data, short_window=80, long_window=190)
    result = run_backtest(signals, initial_capital=10_000.0)

    assert "cumulative_invested" in result.data.columns
    # Without deposits, cumulative_invested should stay at initial capital
    assert result.data["cumulative_invested"].iloc[0] == 10_000.0
    assert result.data["cumulative_invested"].iloc[-1] == 10_000.0


def test_extract_trades_ignores_deposit_reinvestment_days() -> None:
    """Test that deposit-driven reinvestments do not reset an open trade."""
    index = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    data = pd.DataFrame(
        {
            "position": [0, 1, 1, 0],
            "trade_executed": [0, 1, 1, 1],
            "trade_price": [100.0, 101.0, 102.0, 103.0],
            "shares": [0.0, 10.0, 10.0, 0.0],
            "TQQQ_Close": [100.0, 101.0, 102.0, 103.0],
        },
        index=index,
    )

    trades = extract_trades(data)

    assert len(trades) == 1
    assert trades[0]["entry_date"] == pd.Timestamp("2020-01-02")
    assert trades[0]["exit_date"] == pd.Timestamp("2020-01-04")
