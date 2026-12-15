# MA Parameter Sweep

Period: 2010-02-11 to 2025-12-30
Initial capital: $100,000.00
Annual contribution: $10,000.00

## Best Candidate (full period)

| Metric | Value |
|---|---:|
| Short MA | 80 |
| Long MA | 190 |
| Total return | 12,665.94% |
| Annualized return | 35.78% |
| Max drawdown | -48.14% |
| Sharpe ratio | 1.04 |
| Position changes | 59 |
| Total invested | $250,000.00 |
| Final value | $31,914,848.81 |

## Top 10 (by annualized return)

| Short MA | Long MA | Total Return | Annualized Return | Max Drawdown | Sharpe Ratio | Position Changes | Total Invested | Final Value |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 190 | 12,665.94% | 35.78% | -48.14% | 1.04 | 59 | $250,000.00 | $31,914,848.81 |
| 110 | 190 | 12,127.40% | 35.41% | -55.31% | 1.03 | 63 | $250,000.00 | $30,568,490.17 |
| 100 | 190 | 12,104.47% | 35.40% | -55.31% | 1.03 | 61 | $250,000.00 | $30,511,176.58 |
| 90 | 190 | 11,901.00% | 35.26% | -52.54% | 1.03 | 61 | $250,000.00 | $30,002,487.78 |
| 60 | 190 | 11,825.11% | 35.20% | -48.14% | 1.03 | 57 | $250,000.00 | $29,812,768.60 |
| 70 | 190 | 11,410.83% | 34.90% | -48.14% | 1.02 | 59 | $250,000.00 | $28,777,086.61 |
| 50 | 190 | 10,717.70% | 34.37% | -48.14% | 1.01 | 61 | $250,000.00 | $27,044,245.45 |
| 40 | 190 | 10,645.53% | 34.32% | -52.38% | 1.01 | 69 | $250,000.00 | $26,863,830.57 |
| 20 | 190 | 9,930.23% | 33.73% | -55.20% | 1.00 | 73 | $250,000.00 | $25,075,576.21 |
| 140 | 190 | 9,703.36% | 33.54% | -56.46% | 0.99 | 73 | $250,000.00 | $24,508,402.54 |

## Notes

- Total return and annualized return use total invested capital (initial capital plus contributions) as their basis.
- Annualized return does not adjust for the timing of contributions.
- This single-period sweep selects the best-performing MA pair over the entire given range (no train/test split).
- Use with caution: single-period winners can be prone to overfitting to the chosen window.
