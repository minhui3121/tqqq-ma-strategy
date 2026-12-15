# SMA Parameter Sweep

Period: 2010-02-11 to 2025-12-30
Initial capital: $100,000.00
Annual contribution: $10,000.00

## Best Candidate (full period)

short_ma             8.000000e+01
long_ma              1.900000e+02
total_return         1.266594e+02
annualized_return    3.578362e-01
max_drawdown        -4.813654e-01
sharpe_ratio         1.038806e+00
position_changes     5.900000e+01
total_invested       2.500000e+05
final_value          3.191485e+07

## Top 10 (by annualized return)

 short_ma  long_ma  total_return  annualized_return  max_drawdown  sharpe_ratio  position_changes  total_invested  final_value
       80      190    126.659395           0.357836     -0.481365      1.038806                59        250000.0 3.191485e+07
      110      190    121.273961           0.354150     -0.553139      1.030249                63        250000.0 3.056849e+07
      100      190    121.044706           0.353989     -0.553139      1.030528                61        250000.0 3.051118e+07
       90      190    119.009951           0.352554     -0.525363      1.028934                61        250000.0 3.000249e+07
       60      190    118.251074           0.352013     -0.481365      1.028979                57        250000.0 2.981277e+07
       70      190    114.108346           0.349001     -0.481365      1.023739                59        250000.0 2.877709e+07
       50      190    107.176982           0.343727     -0.481365      1.014546                61        250000.0 2.704425e+07
       40      190    106.455322           0.343159     -0.523769      1.010118                69        250000.0 2.686383e+07
       20      190     99.302305           0.337336     -0.551961      0.997937                73        250000.0 2.507558e+07
      140      190     97.033610           0.335407     -0.564568      0.994426                73        250000.0 2.450840e+07

## Notes

- Total return and annualized return use total invested capital (initial capital plus contributions) as their basis.
- Annualized return does not adjust for the timing of contributions.
- This single-period sweep selects the best-performing SMA pair over the entire given range (no train/test split).
- Use with caution: single-period winners can be prone to overfitting to the chosen window.
