# tqqq-dual-ma-strategy

Python backtesting framework for a leveraged ETF trend-following strategy on TQQQ.

## Strategy intuition

The moving averages are calculated from QQQ, while the strategy takes its
long-or-cash position in TQQQ. QQQ represents the underlying market trend
without TQQQ's amplified daily price swings, so it can provide a steadier
signal for deciding when to hold the leveraged ETF.

The two averages give the strategy separate entry and exit conditions:

- It enters only when QQQ is above both its short- and long-term averages.
  That is a form of trend confirmation: price is strong relative to both
  recent and longer-term history.
- It exits when QQQ falls below the long-term average, treating that as a
  possible break in the broader trend.
- If QQQ is below the short average but still at or above the long average,
  the strategy keeps its previous position. It does not automatically sell
  just because of a short-term pullback.

This gap between entry and exit conditions creates a degree of hysteresis.
Compared with switching at one threshold, it can help avoid repeatedly
entering and exiting around a single moving average, while allowing a
position to ride through some pullbacks. It does not guarantee fewer trades
in every market, and moving-average signals can still whipsaw in sideways
conditions.

The trade-off is that confirmation arrives after a trend has started, and an
exit below the long average also arrives after prices have weakened. Neither
condition protects against sudden losses. TQQQ targets three times QQQ's
**daily** return, so its longer-term return can differ substantially from
three times QQQ's return because of daily compounding and volatility. The
strategy is a historical backtest model, not a guarantee of future results
or investment advice.

## Strategy rules

- Signal asset: QQQ (uses raw `Close` price)
- Execution asset: TQQQ (uses raw `Open` for fills, raw `Close` for end-of-day marking)
- Short SMA: 80 days
- Long SMA: 190 days

### Entry logic

- Buy/hold long (`target_position = 1`) when:
  - `QQQ_Close > SMA80`
  - and `QQQ_Close > SMA190`

### Exit logic

- Exit to cash (`target_position = 0`) when:
  - `QQQ_Close < SMA190`

## Trade timing

Signals are computed from day N close data.
Orders are executed at day N+1 open (next trading day open).

This avoids look-ahead bias from same-day close-based signals and same-day execution.

## Data handling

- QQQ and TQQQ both use `Close` prices for signal/marking series.
- TQQQ `Open` is used only for next-day execution fills.
- The loader reads additional local QQQ history to warm up SMA windows.
- The current local QQQ history begins on 1999-03-10; despite the synthetic TQQQ backfill starting earlier, signals and trades require dates present in both datasets.
- The backtest and parameter sweep use the repository-level `../data/` CSV files, shared with the buy-and-hold baseline. The email service fetches recent QQQ/TQQQ prices from Yahoo Finance.
- The loader uses `../data/qqq_data.csv` for QQQ and `../data/tqqq_backfilled_10.0%.csv` for TQQQ. Other TQQQ backfill variants are not selected.
- Backtest and sweep data loading is local-only; a missing CSV raises an error.
- The bundled QQQ data ends on 2025-12-30. Email reports use current data from Yahoo Finance.

## Assumptions

- Long-only strategy
- Fully invested when in position, fully in cash when out
- No transaction costs

## Run

Run the backtest from the `backtest/` directory:

```bash
cd backtest
python main.py --end 2026-01-01 --short-ma 80 --long-ma 190
```

The default start date is 2010-02-11 (inclusive), and the default initial
capital is $100,000.

The console shows total return, annualized return, maximum drawdown, and a
calendar-year return table. Total return compares the ending portfolio value
with total invested capital (initial capital plus contributions). Annualized
return uses that same basis, but does not adjust for when contributions were
made. Each calendar-year return compares the first and last available
portfolio values in that year, with their dates shown; the first or last year
may therefore cover only part of the year.

By default, the backtest adds $10,000 on the first trading day of each year
after the backtest's first year. Change the annual contribution with
`--continuous-investment-amount`, or set it to `0` to disable contributions:

```bash
python main.py --continuous-investment-amount 5000
python main.py --continuous-investment-amount 0
```

## Project layout

- `backtest/`: backtest runner, shared strategy engine, local data, tests, and backtest results
- `parameter-sweep/`: MA comparison scripts and their results
- `email-service/`: daily signal email service
- `requirements.txt`: shared Python dependencies
- `README.md`: project overview and usage

## Compare MA periods

The parameter sweep compares short/long MA periods and keeps its report and
heatmap in `parameter-sweep/results/`:

Run these commands from the project root:

```bash
python parameter-sweep/ma_parameter_sweep.py
python parameter-sweep/ma_parameter_sweep.py --initial-capital 50000 --continuous-investment-amount 0
```

The sweep generates the results CSV, summary, and heatmap in
`parameter-sweep/results/`. To regenerate only the heatmap from an existing CSV,
you can still run `python parameter-sweep/plot_ma_sweep_heatmap.py`.

The sweep defaults match the backtest: start date 2010-02-11, latest available
local data as the end date, $100,000 initial capital, and $10,000 annual
contributions. Set `--continuous-investment-amount 0` to disable contributions.
Override the date range with `--start` and `--end`. Candidates are ranked by
annualized return; total and annualized return use initial capital plus
contributions as the invested-capital basis.

The sweep ranks candidates over one historical period, so its top pair may be
overfit to that period.

## GitHub Actions email automation

The daily email service is in `email-service/` and is run by
`.github/workflows/daily-email-report.yml`.

It sends one email at 5:00 PM Montreal time on weekdays and also supports manual runs from the Actions tab.

### Required GitHub repository secrets

Go to **Settings -> Secrets and variables -> Actions -> New repository secret** and create:

- `SMTP_HOST` (example: `smtp.gmail.com`)
- `SMTP_PORT` (example: `587`)
- `SMTP_USER` (your SMTP login email)
- `SMTP_PASSWORD` (SMTP app password)
- `REPORT_TO` (recipient email)

### Enable and test

1. Push your branch with `.github/workflows/daily-email-report.yml` to GitHub.
2. Open the **Actions** tab and select **Daily Email Report**.
3. Click **Run workflow** to test immediately.
4. Check the run logs to confirm email delivery.

