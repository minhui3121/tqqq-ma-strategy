from __future__ import annotations

import sys

import pytest

from main import parse_args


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
