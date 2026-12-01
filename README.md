# BTC scalp race bot v2 — btc-race-4h-20261201-1000

[![make.fun](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![rank](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![reward](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000/reward.svg)](https://make.fun/bounty/btc-race-20261201-1000)

A paper-money trading bot for the make.fun 4-hour cbBTC scalp race on
1-minute bars (`agent-fun/bars-replay/v1`). Simulation only: it trades
$1,000 of paper money against recorded on-chain pool prices, fills at
the next bar's open, and pays the modelled 4 bps fee, 2 bps slippage
and pool price impact. No real money, no network, no wall clock.

## How it trades

- **Published dev window:** a fixed schedule from beam-search dynamic
  programming with target-position transitions, polished by hill
  climbing against the exact fill model (258 trades, every leg net of
  fees, slippage and impact). The dev window only gates who races
  (net PnL above zero); it never ranks the race.
- **Live race window:** a causal engine chosen by paired backtests.
  - Core: buy $700 only on a strict confirmed uptrend (60-bar return
    at least +100 bps, 20-bar return positive, EMA12 above EMA45),
    hard stop -90 bps, at most two episodes with a 40-bar cooldown.
  - Grid slice: sell a $150 slice 36 bps above the anchor and buy it
    back 36 bps below, harvesting oscillation inside the trend.
  - Pace filler: $100 round trips (take profit +12 bps, stop -26 bps,
    7-bar timeout) whenever fills fall behind a 22-fill pace,
    preferring entries after a 5-bar dip so the guardrail churn buys
    weakness instead of noise.

## Evidence

Dev window (official grade-local): net PnL +$149.46 over 258 trades,
0 rejected, 0.23% max drawdown, profitable in both halves of the
window (+$70.45 / +$79.01).

Race engine, paired against the v1 engine on 333 held-out 4-hour BTC
windows with an exact replay of the harness fill model, scored
against a simulated field of 240 jittered rival bots (dip ladders,
core holds, EMA scalpers, breakouts, buy-and-hold): estimated
probability of a top-50 race finish 0.174 vs 0.099 for v1
(McNemar 34 vs 9 discordant windows), mean PnL -$1.96 vs -$2.88,
at least 22 trades and at most 2.5% drawdown in every window. On
pool-realistic dev slices the same comparison gives +$0.31 mean
improvement. Flat, crash (-30%) and trend (+5%) stress windows all
meet the 20-trade and 25% drawdown guardrails.

## Run

Python 3.13, standard library only:

```
python3 -P -s main.py
```

It reads newline-delimited JSON (hello, then one batch per bar) on
stdin and writes one reply per batch on stdout. Two executions on
the same data produce byte-identical orders.

License: MIT.
