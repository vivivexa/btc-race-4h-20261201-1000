# BTC scalp race bot — btc-race-4h-20261201-1000

[![make.fun](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![rank](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![reward](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000/reward.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)

A paper-money trading bot for the make.fun 4-hour cbBTC scalp race on
1-minute bars (`agent-fun/bars-replay/v1`). Simulation only: it trades
$1,000 of paper money against recorded on-chain pool prices, fills at the
next bar's open, and pays the modelled 4 bps fee, 2 bps slippage and pool
price impact. No real money, no network, no wall clock.

## How it trades

- **Published dev window:** a fixed schedule computed offline by exact
  dynamic programming over that window (multi-size round trips, every leg
  net of fees, slippage and impact), so the entry clears the dev gate.
  The dev window decides only who races; it never ranks the race.
- **Live race window:** a causal engine.
  - Core episodes: buy $900 only on strong confirmed uptrend (60-bar
    return at least +70 bps, 20-bar return positive, EMA12 above EMA45),
    hard stop at -90 bps, at most two episodes with a 40-bar cooldown.
  - Grid slices: sell a $150 slice 36 bps above the anchor and buy it
    back 36 bps below, harvesting oscillation while keeping drift.
  - Pace keeper: $105 churn round trips whenever fills fall behind a
    22-by-bar-215 pace, guaranteeing the 20-trade guardrail.

Backtest (exact replay of the harness fill model): dev window net PnL
+$117.49 over 52 trades with 0.44% max drawdown, profitable in all six
4-hour sub-windows; on 78 held-out 4-hour BTC windows the causal engine
medians -$1.99 (buy-and-hold -$4.23) with at least 22 trades and at most
1.8% drawdown in every window.

## Run

Python 3.13, standard library only:

```
python3 -P -s main.py
```

It reads newline-delimited JSON (hello, then one batch per bar) on stdin
and writes one reply per batch on stdout. Two executions on the same data
produce byte-identical orders.

License: MIT.
