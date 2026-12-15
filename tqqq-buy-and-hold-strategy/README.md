# TQQQ Buy-and-Hold Baseline

A simple baseline for comparing TQQQ strategies. It invests the initial
capital in TQQQ and stays invested for the entire backtest. By default, it
also invests $10,000 on the first available trading day of each later year.
It never sells TQQQ.

The backtest uses local TQQQ prices and restricts dates to the QQQ/TQQQ
overlap, so its default period matches the dual-MA backtest. It uses the same
execution timing, contribution schedule, and performance metric calculations as
[`tqqq-dual-ma-strategy/`](../tqqq-dual-ma-strategy/). Both strategies read
price data from the repository-level [`data/`](../data/) folder.

## Run

Install the shared project dependencies if needed:

```powershell
python -m pip install -r ..\tqqq-dual-ma-strategy\requirements.txt
```

Run from the repository root:

```powershell
python tqqq-buy-and-hold-strategy\main.py
```

Defaults match the dual moving-average backtest: start date 2010-02-11,
latest available local data as the end date, $100,000 initial capital, and
$10,000 annual contributions. Configure the dates and investments with:

```powershell
python tqqq-buy-and-hold-strategy\main.py --start 2015-01-01 --end 2025-12-30
python tqqq-buy-and-hold-strategy\main.py --initial-capital 50000 --continuous-investment-amount 5000
python tqqq-buy-and-hold-strategy\main.py --continuous-investment-amount 0
```

The initial investment is bought at the first available TQQQ open in the
requested period. Later annual contributions are invested at the first
available trading day's open in each calendar year after the first backtest
year. Set the annual contribution to `0` to disable those purchases.

## Results

The run creates `results/` containing:

- `baseline_summary.txt` — invested capital, returns, drawdown, Sharpe ratio,
  and calendar-year returns
- `portfolio_daily.csv` — daily prices, holdings, contributions, portfolio
  value, returns, and drawdown
- `baseline_results.png` — portfolio value compared with cumulative invested

Returns use total invested capital as their basis. Annualized return does not
adjust for the timing of contributions. This is a historical comparison
baseline, not a guarantee of future performance or investment advice.
