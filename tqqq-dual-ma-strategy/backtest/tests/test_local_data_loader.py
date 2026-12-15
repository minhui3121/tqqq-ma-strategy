from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import load_local_ticker_data, load_qqq_and_tqqq_data


def test_local_csv_loader_returns_chronological_data() -> None:
    qqq = load_local_ticker_data("QQQ", "2005-01-01", "2010-02-12")
    assert qqq.index.is_monotonic_increasing
    assert qqq.index.min() == pd.Timestamp("2005-01-03")
    assert qqq.index.max() == pd.Timestamp("2010-02-12")


def test_tqqq_loader_uses_current_backfilled_filename() -> None:
    tqqq = load_local_ticker_data("TQQQ", "2005-01-03", "2005-01-05")

    assert tqqq.index.is_monotonic_increasing
    assert tqqq.index.min() == pd.Timestamp("2005-01-03")
    assert tqqq.index.max() == pd.Timestamp("2005-01-05")
    assert {"Open", "Close"}.issubset(tqqq.columns)


def test_missing_local_csv_raises_without_fetching(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("src.data_loader.DATA_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="No local CSV found for QQQ"):
        load_local_ticker_data("QQQ", "2020-01-01", "2020-01-02")


def test_backfilled_tqqq_starts_with_requested_qqq_range() -> None:
    data = load_qqq_and_tqqq_data(
        start_date="2005-01-01",
        end_date="2010-02-12",
        short_window=80,
        long_window=190,
    )

    assert data.index.is_monotonic_increasing
    assert data.index.min() == pd.Timestamp("2005-01-03")
    assert data.index.max() == pd.Timestamp("2010-02-12")
    assert {"QQQ_Close", "TQQQ_Open", "TQQQ_Close", "sma80", "sma190"}.issubset(data.columns)
