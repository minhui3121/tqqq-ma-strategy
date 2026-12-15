from __future__ import annotations

import pandas as pd
import pytest

from src.metrics import (
    calculate_annual_portfolio_returns,
    calculate_performance_metrics,
)
from src.reporting import format_annual_portfolio_returns


def test_annual_returns_compare_first_and_last_portfolio_values() -> None:
    data = pd.DataFrame(
        {"portfolio_value": [100_000.0, 120_000.0, 130_000.0, 143_000.0]},
        index=pd.to_datetime(["2022-02-11", "2022-12-30", "2023-01-03", "2023-12-29"]),
    )

    returns = calculate_annual_portfolio_returns(data)

    assert returns["year"].tolist() == [2022, 2023]
    assert returns["start_date"].tolist() == [
        pd.Timestamp("2022-02-11"),
        pd.Timestamp("2023-01-03"),
    ]
    assert returns["end_date"].tolist() == [
        pd.Timestamp("2022-12-30"),
        pd.Timestamp("2023-12-29"),
    ]
    assert returns["annual_return"].tolist() == pytest.approx([0.2, 0.1])
    table_lines = format_annual_portfolio_returns(returns).splitlines()
    assert len({len(line) for line in table_lines}) == 1


def test_total_return_uses_total_invested_capital() -> None:
    dates = pd.bdate_range("2020-01-02", periods=253)
    data = pd.DataFrame(
        {
            "portfolio_value": [100.0 + (120.0 * day / 252) for day in range(253)],
            "deposit": [0.0] * 253,
        },
        index=dates,
    )

    metrics = calculate_performance_metrics(
        data,
        initial_capital=100.0,
        total_invested=200.0,
    )

    assert metrics["total_return"] == pytest.approx(0.1)
    assert metrics["effective_return"] == pytest.approx(0.1)
    assert metrics["annualized_return"] == pytest.approx(0.1)

    data_with_cumulative_invested = data.assign(cumulative_invested=200.0)
    derived_metrics = calculate_performance_metrics(
        data_with_cumulative_invested,
        initial_capital=100.0,
    )
    assert derived_metrics["total_return"] == pytest.approx(0.1)
