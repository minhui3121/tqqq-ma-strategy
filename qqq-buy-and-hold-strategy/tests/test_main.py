from __future__ import annotations

import argparse
import sys

import pandas as pd
import pytest

from main import parse_args, run_pipeline


def test_defaults_match_other_backtests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py"])

    args = parse_args()

    assert args.start == "2010-02-11"
    assert args.end is None
    assert args.initial_capital == 100_000.0
    assert args.continuous_investment_amount == 10_000.0


def test_negative_contribution_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--continuous-investment-amount", "-1"],
    )

    with pytest.raises(SystemExit):
        parse_args()


def test_pipeline_buys_at_start_and_never_sells(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dates = pd.to_datetime(
        ["2021-12-30", "2021-12-31", "2022-01-03", "2022-01-04", "2023-01-03"]
    )
    qqq = pd.DataFrame(
        {
            "Open": [300.0, 310.0, 320.0, 330.0, 340.0],
            "Close": [305.0, 315.0, 325.0, 335.0, 345.0],
        },
        index=dates,
    )
    tqqq = pd.DataFrame({"Close": [30.0] * len(dates)}, index=dates)
    monkeypatch.setattr(
        "main.load_local_ticker_data",
        lambda ticker, *args, **kwargs: qqq if ticker == "QQQ" else tqqq,
    )
    monkeypatch.setattr("main.OUTPUT_DIR", tmp_path)

    run_pipeline(
        argparse.Namespace(
            start="2021-12-31",
            end=None,
            initial_capital=100_000.0,
            continuous_investment_amount=0.0,
        )
    )

    result = pd.read_csv(tmp_path / "portfolio_daily.csv")
    assert result["date"].iloc[0] == "2021-12-31"
    assert result["position"].eq(1).all()
    assert result["shares"].iloc[0] == pytest.approx(100_000.0 / 310.0)
    assert result["portfolio_value"].iloc[0] == pytest.approx(
        100_000.0 * 315.0 / 310.0
    )
    assert result["deposit"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert result["cumulative_invested"].iloc[-1] == 100_000.0
    assert (tmp_path / "baseline_summary.txt").exists()
    assert (tmp_path / "baseline_results.png").exists()


def test_annual_contributions_are_invested_in_subsequent_years(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dates = pd.to_datetime(
        ["2021-12-30", "2021-12-31", "2022-01-03", "2022-01-04", "2023-01-03"]
    )
    qqq = pd.DataFrame(
        {
            "Open": [300.0, 310.0, 320.0, 330.0, 340.0],
            "Close": [305.0, 315.0, 325.0, 335.0, 345.0],
        },
        index=dates,
    )
    tqqq = pd.DataFrame({"Close": [30.0] * len(dates)}, index=dates)
    monkeypatch.setattr(
        "main.load_local_ticker_data",
        lambda ticker, *args, **kwargs: qqq if ticker == "QQQ" else tqqq,
    )
    monkeypatch.setattr("main.OUTPUT_DIR", tmp_path)

    run_pipeline(
        argparse.Namespace(
            start="2021-12-31",
            end=None,
            initial_capital=100_000.0,
            continuous_investment_amount=10_000.0,
        )
    )

    result = pd.read_csv(tmp_path / "portfolio_daily.csv")
    assert result["deposit"].tolist() == [0.0, 10_000.0, 0.0, 10_000.0]
    assert result["cumulative_invested"].iloc[-1] == 120_000.0
    assert result["position"].eq(1).all()


def test_initial_purchase_uses_first_available_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    qqq = pd.DataFrame(
        {"Open": [300.0, 310.0], "Close": [305.0, 315.0]},
        index=dates,
    )
    tqqq = pd.DataFrame({"Close": [30.0, 31.0]}, index=dates)
    monkeypatch.setattr(
        "main.load_local_ticker_data",
        lambda ticker, *args, **kwargs: qqq if ticker == "QQQ" else tqqq,
    )
    monkeypatch.setattr("main.OUTPUT_DIR", tmp_path)

    run_pipeline(
        argparse.Namespace(
            start="2020-01-01",
            end=None,
            initial_capital=100_000.0,
            continuous_investment_amount=0.0,
        )
    )

    result = pd.read_csv(tmp_path / "portfolio_daily.csv")
    assert result["date"].iloc[0] == "2020-01-02"
    assert result["position"].eq(1).all()
    assert result["shares"].iloc[0] == pytest.approx(100_000.0 / 300.0)
