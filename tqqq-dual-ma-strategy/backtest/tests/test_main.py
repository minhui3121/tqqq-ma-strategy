from __future__ import annotations

import argparse
import sys

import pandas as pd
import pytest

from main import parse_args, run_pipeline


def test_continuous_investment_amount_defaults_to_10000(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])

    args = parse_args()

    assert args.start == "2010-02-11"
    assert args.short_ma == 80
    assert args.long_ma == 190
    assert args.initial_capital == 100_000.0
    assert args.continuous_investment_amount == 10_000.0


def test_continuous_investment_amount_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "--continuous-investment-amount", "0"])

    args = parse_args()

    assert args.continuous_investment_amount == 0


def test_continuous_investment_amount_cannot_be_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "--continuous-investment-amount", "-1"])

    with pytest.raises(SystemExit):
        parse_args()


def test_pipeline_prints_actual_period_and_annual_returns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dates = pd.to_datetime(["2022-02-11", "2022-12-30", "2023-01-03", "2023-12-29"])
    data = pd.DataFrame(
        {
            "QQQ_Close": [100.0, 120.0, 130.0, 143.0],
            "TQQQ_Open": [10.0, 12.0, 13.0, 14.0],
            "TQQQ_Close": [10.0, 12.0, 13.0, 14.0],
        },
        index=dates,
    )
    monkeypatch.setattr("main.load_qqq_and_tqqq_data", lambda **kwargs: data)
    monkeypatch.setattr("main.plot_results", lambda *args, **kwargs: None)
    monkeypatch.setattr("main.BACKTEST_OUTPUT_DIR", tmp_path)

    run_pipeline(
        argparse.Namespace(
            start="2022-02-11",
            end=None,
            short_ma=80,
            long_ma=190,
            initial_capital=100_000.0,
            continuous_investment_amount=0.0,
        )
    )

    output = capsys.readouterr().out
    assert "Data period: 2022-02-11 to 2023-12-29" in output
    assert "Total Return:" in output
    assert "Annualized Return:" in output
    assert "Max Drawdown:" in output
    assert "2022 | 2022-02-11" in output
    assert "2023 | 2023-01-03" in output
    assert "today" not in output
    assert "Loading" not in output
    assert "Continuous investment mode" not in output
    assert "Last 5 Trades" not in output
    assert "Portfolio Evolution" not in output
    assert "exported to" not in output
    summary = (tmp_path / "backtest_summary.txt").read_text(encoding="utf-8")
    assert "PERFORMANCE METRICS" in summary
    assert "POSITION AND TRADE STATISTICS" in summary
    assert "ANNUAL PORTFOLIO RETURNS" in summary
    daily_portfolio = pd.read_csv(tmp_path / "portfolio_daily.csv")
    assert daily_portfolio["date"].iloc[0] == dates[0].strftime("%Y-%m-%d")
    assert len(daily_portfolio) == len(data)
    assert pd.isna(daily_portfolio["daily_return_pct"].iloc[0])
