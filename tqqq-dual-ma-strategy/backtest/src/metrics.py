"""Performance metrics for the backtesting framework."""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
import pandas as pd


class Trade(TypedDict):
    """Fields recorded for one completed long trade."""

    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    trade_return: float
    shares: float


class TradeStatistics(TypedDict):
    """Summary statistics for completed trades."""

    completed_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    win_rate: float | None
    average_holding_days: float | None
    average_winning_return: float | None
    average_losing_return: float | None


def calculate_performance_metrics(
    backtest_data: pd.DataFrame,
    initial_capital: float,
    periods_per_year: int = 252,
    portfolio_column: str = "portfolio_value",
    total_invested: float | None = None,
) -> dict[str, float]:
    """Compute key performance statistics from a portfolio value series.

    Parameters
    ----------
    total_invested:
            Total amount invested (initial + all deposits). If provided, metrics
            will include effective return on total invested capital.
    """

    if portfolio_column not in backtest_data.columns:
        raise ValueError(f"Expected portfolio column '{portfolio_column}' was not found.")

    portfolio = backtest_data[portfolio_column].dropna()
    if portfolio.empty:
        raise ValueError("Portfolio series is empty.")

    ending_value = float(portfolio.iloc[-1])
    if total_invested is None and "cumulative_invested" in backtest_data.columns:
        invested_series = backtest_data["cumulative_invested"].dropna()
        if not invested_series.empty:
            total_invested = float(invested_series.iloc[-1])
    investment_basis = (
        float(total_invested)
        if total_invested is not None and total_invested > 0
        else initial_capital
    )
    total_return = ending_value / investment_basis - 1.0

    periods = max(len(portfolio) - 1, 1)
    annualized_return = (ending_value / investment_basis) ** (periods_per_year / periods) - 1.0

    rolling_max = portfolio.cummax()
    drawdown = portfolio / rolling_max - 1.0
    max_drawdown = float(drawdown.min())

    daily_returns = portfolio.pct_change().dropna()
    if daily_returns.empty or np.isclose(daily_returns.std(ddof=0), 0.0):
        sharpe_ratio = 0.0
    else:
        sharpe_ratio = float(
            (daily_returns.mean() / daily_returns.std(ddof=0)) * math.sqrt(periods_per_year)
        )

    metrics = {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
    }

    if total_invested is not None and total_invested > 0:
        metrics["total_invested"] = float(total_invested)
        metrics["effective_return"] = float(total_return)

    return metrics


def calculate_annual_portfolio_returns(
    backtest_data: pd.DataFrame,
    portfolio_column: str = "portfolio_value",
) -> pd.DataFrame:
    """Calculate yearly returns from each year's first and last portfolio values."""

    if portfolio_column not in backtest_data.columns:
        raise ValueError(f"Expected portfolio column '{portfolio_column}' was not found.")

    portfolio = backtest_data[portfolio_column].dropna().sort_index()
    if portfolio.empty:
        raise ValueError("Portfolio series is empty.")

    annual_returns = []
    for year, yearly_values in portfolio.groupby(portfolio.index.year):
        start_value = float(yearly_values.iloc[0])
        if start_value <= 0:
            raise ValueError(f"Portfolio value at the start of {year} must be positive.")
        end_value = float(yearly_values.iloc[-1])
        annual_returns.append(
            {
                "year": int(year),
                "start_date": yearly_values.index[0],
                "start_value": start_value,
                "end_date": yearly_values.index[-1],
                "end_value": end_value,
                "annual_return": end_value / start_value - 1.0,
            }
        )

    return pd.DataFrame(annual_returns)


def extract_trades(
    backtest_data: pd.DataFrame,
    price_column: str = "trade_price",
    position_column: str = "position",
) -> list[Trade]:
    """Extract individual trades from backtest results using TQQQ execution prices.

    A trade is a buy followed eventually by a sell.
    Returns trade records with entry/exit dates, prices, return, and shares.
    """

    trades: list[Trade] = []
    entry_date = None
    entry_price = None
    shares = 0.0
    previous_position = 0

    for date, daily_row in backtest_data.iterrows():
        price = (
            float(daily_row[price_column])
            if price_column in daily_row and not pd.isna(daily_row[price_column])
            else float(daily_row.get("TQQQ_Close", 0.0))
        )
        position = int(daily_row[position_column])

        if position == 1 and previous_position == 0:
            entry_date = date
            entry_price = price
            shares = float(daily_row.get("shares", 0))
        elif position == 0 and previous_position == 1 and entry_date is not None:
            exit_date = date
            exit_price = price
            trade_return = (exit_price - entry_price) / entry_price
            trades.append(
                {
                    "entry_date": entry_date,
                    "entry_price": entry_price,
                    "exit_date": exit_date,
                    "exit_price": exit_price,
                    "trade_return": trade_return,
                    "shares": shares,
                }
            )
            entry_date = None
            entry_price = None
            shares = 0.0

        previous_position = position

    return trades


def calculate_trade_statistics(trades: list[Trade]) -> TradeStatistics:
    """Summarize outcomes and calendar holding periods for completed trades."""

    winning_returns = [trade["trade_return"] for trade in trades if trade["trade_return"] > 0]
    losing_returns = [trade["trade_return"] for trade in trades if trade["trade_return"] < 0]
    breakeven_trades = sum(trade["trade_return"] == 0 for trade in trades)
    completed_trades = len(trades)
    holding_periods = [
        (trade["exit_date"] - trade["entry_date"]).days for trade in trades
    ]

    return {
        "completed_trades": completed_trades,
        "winning_trades": len(winning_returns),
        "losing_trades": len(losing_returns),
        "breakeven_trades": breakeven_trades,
        "win_rate": len(winning_returns) / completed_trades if completed_trades else None,
        "average_holding_days": float(np.mean(holding_periods)) if holding_periods else None,
        "average_winning_return": float(np.mean(winning_returns)) if winning_returns else None,
        "average_losing_return": float(np.mean(losing_returns)) if losing_returns else None,
    }


def calculate_position_exposure(
    backtest_data: pd.DataFrame,
    position_column: str = "position",
) -> tuple[int, int]:
    """Return held and total trading-session counts."""

    if position_column not in backtest_data.columns:
        raise ValueError(f"Expected position column '{position_column}' was not found.")
    if backtest_data.empty:
        raise ValueError("Backtest data is empty.")

    held_sessions = int((backtest_data[position_column] == 1).sum())
    return held_sessions, len(backtest_data)


def find_max_drawdown_point(
    backtest_data: pd.DataFrame,
    portfolio_column: str = "portfolio_value",
) -> tuple[pd.Timestamp, float, float]:
    """Find the date and values when max drawdown occurred.

    Returns (date_of_max_drawdown, peak_value, trough_value).
    """

    portfolio = backtest_data[portfolio_column]
    rolling_max = portfolio.cummax()
    drawdown = portfolio / rolling_max - 1.0

    min_drawdown_idx = drawdown.idxmin()
    min_value = portfolio.loc[min_drawdown_idx]

    peak_value = rolling_max.loc[min_drawdown_idx]

    return min_drawdown_idx, peak_value, min_value
