from __future__ import annotations

import pandas as pd

from src.reporting import export_daily_portfolio_to_csv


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
