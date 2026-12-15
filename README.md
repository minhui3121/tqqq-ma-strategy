# QQQ and TQQQ Strategies

This repository contains QQQ and TQQQ strategies that use the shared CSV price
history in [`data/`](data/):

- [`tqqq-dual-ma-strategy/`](tqqq-dual-ma-strategy/) — trend-following strategy
  using QQQ moving averages. See its [README](tqqq-dual-ma-strategy/README.md)
  for setup and usage.
- [`tqqq-buy-and-hold-strategy/`](tqqq-buy-and-hold-strategy/) — baseline that
  buys TQQQ and stays invested, with optional annual contributions. See its
  [README](tqqq-buy-and-hold-strategy/README.md) for usage.
- [`qqq-buy-and-hold-strategy/`](qqq-buy-and-hold-strategy/) — unleveraged
  QQQ buy-and-hold baseline with the same annual contribution options. See its
  [README](qqq-buy-and-hold-strategy/README.md) for usage.
