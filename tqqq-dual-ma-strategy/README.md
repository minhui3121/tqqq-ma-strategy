# tqqq-dual-ma-strategy

Python backtesting framework for a leveraged ETF trend-following strategy on TQQQ.

## Strategy rules (current)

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
- The loader fetches additional QQQ history automatically to warm up SMA windows.
- The current local QQQ history begins on 1999-03-10; despite the synthetic TQQQ backfill starting earlier, signals and trades require dates present in both datasets.
- The loader uses `data/qqq_data.csv` for QQQ and `data/tqqq_backfilled_10.0%.csv` for TQQQ when those files are present. It also recognizes the older `tqqq_backfilled_10%.csv` filename. Other TQQQ backfill variants are not selected by the default backtest.
- If a local file is missing, the loader falls back to Yahoo Finance. `prepare_historical_data.py` writes a separate `tqqq_data.csv`; the default backtest does not use that file.

## Assumptions

- Long-only strategy
- Fully invested when in position, fully in cash when out
- No transaction costs

## Run

Run commands from the `tqqq-dual-ma-strategy/` directory:

```bash
python main.py --end 2026-01-01 --short-ma 80 --long-ma 190
```

The default start date is 2010-02-11 (inclusive), and the default initial
capital is $100,000.

By default, the backtest adds $10,000 on the first trading day of each year
after the backtest's first year. Change the annual contribution with
`--continuous-investment-amount`, or set it to `0` to disable contributions:

```bash
python main.py --continuous-investment-amount 5000
python main.py --continuous-investment-amount 0
```

## Project layout

- `src/`: strategy, data loading, backtesting, and metrics
- `data/`: local historical price data
- `tests/`: automated tests
- `sma-parameter-sweep/`: tools for comparing short/long SMA periods
- `results/backtest/`: generated trade, signal, portfolio, summary, and chart files
- `results/sma-parameter-sweep/`: sweep results, summary, and heatmap
- `main.py`: backtest command-line entry point

## Compare SMA periods

The parameter sweep compares short/long SMA periods and saves its report and
heatmap under `results/sma-parameter-sweep/`:

```bash
python sma-parameter-sweep/sma_parameter_sweep.py
python sma-parameter-sweep/plot_sma_sweep_heatmap.py
```

The sweep ranks candidates over one historical period, so its top pair may be
overfit to that period.

## GitHub Actions email automation

The repository includes a workflow at the repository-root path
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

