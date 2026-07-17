# Is there a tradeable order-flow edge in pump.fun launches?

**A negative result, established five independent ways.**

> **TL;DR** — Early order flow (the first 2 minutes of trading on a new pump.fun
> token) genuinely *predicts* which tokens will pump: a gradient-boosting model
> reaches **AUC 0.93** out-of-sample on ~200k held-out launches. But the signal
> is **not profitable to trade** at retail latency after realistic fills. The
> edge concentrates in the fat tail of large pumps — precisely the part of the
> distribution that is hardest to sell into — so the paper edge is optimistic
> and the real edge is negative. No position size, stop rule, or take-profit
> recovers it. Total trading capital risked to reach this conclusion: **0 SOL.**

---

## 1. The question

pump.fun tokens are pure attention assets — no cash flow, so price is a function
of attention, and attention shows up as order flow. The hypothesis:

> *In the first ~2 minutes after launch, does order flow (trade count, net SOL
> inflow, buy/sell imbalance, acceleration, trade-size shape) predict whether a
> token makes a tradeable move (≥1.5×) over the following 15 minutes — strongly
> enough to trade profitably at ~1 second retail detection latency?*

This is a good hypothesis to test because it is *falsifiable* and the failure
mode is *measurable* rather than adversarial: we can record the whole market and
replay strategies against reality before risking a lamport.

## 2. Data & infrastructure

Everything runs on free / low-cost infrastructure (no paid trading capital, no
paid RPC required for the research phase).

| Component | Role |
|---|---|
| **pumpapi firehose** (via a local `relay` binary) | Per-trade events incl. trader wallets; one upstream ws fanned out to all consumers |
| **`recorder`** (Rust) | Watches every launch's bonding curve; labels outcomes |
| **replay backfill** | ~6 weeks of history (June 1–8, July 1–17) in the same `trades_stream` format the model trains on |
| **`features.py`** | Order-flow feature extraction + **bonding-curve fill simulation** (x·y=k, matching the on-chain math) |
| **`model_backtest.ipynb` / `dust_check.py`** | Time-split holdout backtests with configurable size/exits |

**Scale:** ~494,000 launches, ~37.6M trades across 23 days of usable data.

## 3. Method

- **Features** are computed strictly from trades in `(0, 120s]` after launch —
  no information from after the decision moment leaks in.
- **Label:** did price make a ≥1.5× move in `(120s, 15min]`, measured from the
  price at the decision moment.
- **Validation:** strict **time-split** — train on earlier days, test on
  strictly-later days. Shuffle-splits are forbidden (they leak the future).
- **Fills:** simulated against the bonding curve at each print — a buy into a
  thin curve pays real price impact, and the sell does too. Fee 1% each way.
- **Verdict metric:** curve-fill PnL of the model's top-scored picks vs. a
  baseline of entering every launch.

Base rates from the recorder (what any strategy is fighting): **~6–7%** of
launches pump ≥1.5× after the 2-minute mark, ~16–20% die with no trades at all,
and graduation to a real AMM pool is ~1 in 2,000.

## 4. Results

### 4.1 Prediction quality — strong and stable

On a 197,712-launch holdout (12,611 pumps), **AUC 0.928**, replicated at
0.93–0.94 across every day-slice and configuration tested. Hit-rate rises
monotonically with model confidence (48% → 68% vs. a ~6% base rate). **The
signal is real.** That question is closed.

Feature importance (consistent across runs):

| feature | importance |
|---|---|
| `n_trades` | ~0.29 |
| `net_inflow` | ~0.27 |
| `m2` (price mult at decision) | ~0.20 |
| `accel` (building vs. fading) | ~0.12 |
| everything else (incl. trader-identity features) | < 0.06 each |

The signal is crude and widely visible — essentially *"a lot of money is
trading this token early"* — which foreshadows the tradeability problem: it is
the most-competed signal in the market.

### 4.2 The fill-realism reckoning

Under a naïve **flat 5% slippage** assumption, the model's top-5% picks looked
like **+16.85%/trade**. Replacing flat slippage with **bonding-curve fills**
erased it:

| Config | Baseline (enter all) | Best model picks | vs. baseline |
|---|---|---|---|
| Flat 5% slippage | −3.7% | **+16.9%** | *(mirage)* |
| **Curve fills, 0.5 SOL** | −10.1% | **−28.3%** | worse |

At 0.5 SOL the picks got *worse* with confidence (−28% at threshold 0.5 →
**−75%** at 0.8), because the model's most confident picks are the *thinnest*
curves, where a 0.5 SOL order moves price against you catastrophically (median
entry impact 4.6%, **p90 238%**). Take-profit exits realized only **+14%** of
their nominal +50% move; stop-losses realized **−67%** instead of −50%. No exit
policy escaped it (TP 1.5/2/3/5×, ± stop: all −28% to −33%).

*Lesson: the fill model was the difference between a true and a false verdict.*

### 4.3 Shrinking size removes market impact — but not the loss

At **0.05 SOL** (10× smaller), price impact collapses to the ~1% fee floor and
the confidence-inversion disappears. But the picks stay negative **and
underperform the naïve baseline**:

| threshold | pick PnL | vs. baseline |
|---|---|---|
| 0.5 | −5.2% | **−1.4%** |
| 0.6 | −5.4% | −1.6% |

The model correctly avoids the dead tokens (which just bleed fees) and
concentrates on high-activity tokens — but those, traded with a stop-loss, get
**whipsawed out before their pumps materialize**.

### 4.4 Removing the stop-loss finds real (but unmonetizable) alpha

0.05 SOL, **no stop-loss**, hold to TP or timeout:

| threshold | pick PnL | vs. baseline |
|---|---|---|
| 0.5 | −2.7% | **+1.0%** |
| 0.6 | −2.1% | **+1.6%** |

For the first time the picks **beat the baseline** — genuine *relative* alpha.
But they remain **absolute-negative**, and:

1. Relative alpha is unmonetizable here — you cannot short pump.fun tokens, so a
   −2.1% strategy is a −2.1% strategy.
2. Priority fees (excluded from the sim) add ~2–4% of position at 0.05 SOL,
   pushing the real result back to −4% to −6%.

### 4.5 The last lever — and why it fails conclusively

Tightening take-profit to **1.3×** with a **5-minute hold** (to cut timeout
bleed) made it **worse** (best −3.9%, back below baseline). Capping the winners
destroyed the edge — which reveals *where the edge lived*: **the fat tail of
large pumps.** pump.fun is "rare monster, mostly fade," not "reliable small pop."

## 5. Verdict

> **The order-flow signal genuinely predicts pump.fun pumps (AUC 0.93) and
> carries real alpha over random entry, but is not profitable to trade at retail
> latency after realistic costs. Its edge concentrates in the fat tail of large
> pumps — the hardest part of the distribution to capture on exit (selling into
> a violent spike = worst possible fills) — so the paper edge is optimistic and
> the real edge is negative.**

The alpha lives in exactly the place you cannot cleanly sell. That is the nail:
no size, stop, or take-profit fixes a signal whose only edge is untradeable by
construction.

Proven five independent ways: 0.5 SOL (impact), 0.05 SOL + stop (whipsaw), 0.05
SOL no-stop (positive relative alpha, negative absolute), 0.05 SOL tight-TP (tail
amputation), and the live forward-test (picks negative). A clean, honest "no."

## 6. Limitations & what would change the conclusion

- **Latency floor.** This tests a ~1s retail detection latency. A sub-100ms
  co-located setup competing for the same tokens is a different (and more
  expensive, more crowded) game — not obviously better.
- **Backtest slices.** Core numbers come from June/July 2026; regimes shift.
- **Fill model.** Curve fills are realistic for the *entry*; the exit into a
  fat-tail spike is if anything modelled *optimistically* (fills at print
  price), so the true result is likely worse than stated, not better.
- **Untested angle:** trader-identity features (smart-money wallets, unique-buyer
  counts) are available in the data but not yet engineered — the raw
  identity-derived features carry near-zero importance, but richer ones are the
  one genuinely unexplored lever.

## 7. Reproduce

```sh
# clobber-proof standalone backtest (size / exits set in code, not a notebook)
analysis/.venv/bin/python analysis/dust_check.py   # writes data/dust_check_result.txt

# full configurable backtest
analysis/.venv/bin/jupyter nbconvert --to notebook --execute analysis/model_backtest.ipynb
```

Feature/label/fill definitions live in `analysis/features.py`; the per-day
feature caches are `data/cache_features-YYYYMMDD.parquet`.

---

*Built and tested in paper mode. No live transactions were ever sent; no trading
capital was risked. The point of the harness was to let the market answer the
question cheaply — and it did.*
