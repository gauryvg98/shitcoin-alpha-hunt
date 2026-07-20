# shitcoin-alpha-hunt

**A systematic quant investigation into whether a retail trader can find tradeable alpha in pump.fun memecoin launches — and a rigorously-verified answer: no.**

> **TL;DR** — I built a full Rust data-plane + Python research harness to record every pump.fun launch and replay trading strategies against reality before risking capital. Across an exhaustive search — order-flow ML (AUC **0.93**), smart-money tracking, copy-trading, follower front-running, moonshot-holding, coordinated-cluster selection, and rug avoidance — **every legitimate retail strategy is negative after realistic fills.** The one positive-EV seat in the entire market is **insider extraction** (dev/allocation dumping), which is a *position*, not a signal, and legally gray. **Total trading capital risked: 0 SOL.** The value is the method and the honest negative.

---

## The result in one line

The predictable part of a memecoin's life is a **transient, unsellable price spike**. It can only be monetized from a seat retail cannot occupy — **being first (sub-second latency) or holding free allocation.** Every strategy tested collapses to that single structural fact.

```mermaid
flowchart TD
    O["Order-flow ML (AUC 0.93)"]
    SM["Smart-money tracking"]
    CP["Copy-trading"]
    FL["Follower front-running"]
    MH["Moonshot hold"]
    CS["Coordinated-cluster selection"]
    RA["Rug avoidance / buying"]

    O --> W
    SM --> W
    CP --> W
    FL --> W
    MH --> W
    CS --> W
    RA --> W

    W{"Value = a transient,<br/>unsellable spike"}
    W -->|"too fast to scalp<br/>unless you are first"| WALL["The wall:<br/>~1s retail latency"]
    W -->|"too fade-prone<br/>to hold"| WALL
    WALL --> NEG["Every legitimate<br/>strategy is negative<br/>after real fills"]
    W -.->|"the only positive-EV seat"| SEAT["Insider extraction:<br/>free allocation + lure retail<br/>(illegal / gray)"]

    style NEG fill:#4a3aa7,color:#fff
    style SEAT fill:#8a1f1f,color:#fff
    style WALL fill:#eda100,color:#000
```

---

## Why this is a research project, not a bot

The engineering exists to make the research **falsifiable and honest**: record the whole market, then replay strategies against actual post-decision price paths with **bonding-curve fills** (not naive slippage), on **out-of-sample** windows, before a single lamport is risked.

```mermaid
flowchart LR
    A["pumpapi.io firehose<br/>per-trade + wallets"] --> B["relay (Rust)<br/>one upstream ws, fanned out"]
    B --> C["recorder (Rust)<br/>watches every launch curve"]
    B --> D["sniper (Rust)<br/>paper trades, TP/SL/timeout"]
    G["replay backfill<br/>months of history"] --> E
    C --> E[("trades_stream<br/>~37M trades")]
    C --> F[("launches_all<br/>~500k launches")]
    E --> H["analysis libs (Python)<br/>fill sim + forensics"]
    F --> H
    H --> I["notebooks + FINDINGS.md<br/>verdicts"]
```

### The discipline (the part that matters)

```mermaid
flowchart TD
    H["Hypothesis"] --> F["Leak-free features<br/>only data at or before the decision moment"]
    F --> S["Fill-realistic sim<br/>constant-product x*y=k, matching on-chain math"]
    S --> V["Out-of-sample validation<br/>train then strictly-later test, report IC"]
    V --> B["Bias audit<br/>look-ahead / survivorship / windowing artifacts"]
    B --> D{"Survives net<br/>of fees + impact?"}
    D -->|no| N["Honest negative<br/>+ locate the wall"]
    D -->|yes| P["Stress-test 3x<br/>before believing it"]
    style N fill:#4a3aa7,color:#fff
```

**The single most important lesson, quantified:** a naive flat-slippage backtest showed **+16.9%/trade**. Replacing it with real bonding-curve fills flipped it to **−28%**. Later, an insider-token basket showed **+23%** under mark-fills and **−6%** under real fills. *Every mirage in this project was a fill assumption.* Believe the fills.

---

## What was actually found

| Hypothesis | Signal real? | Tradeable? | Why |
|---|---|---|---|
| Order-flow ML | **Yes — AUC 0.93** | ❌ | Edge lives in the fat tail you can't sell into |
| Smart-money wallets | Yes (4× base rate) | ❌ | Redundant with order flow; edge is in the first second |
| Copy-trading skilled wallets | Skill persists (**IC 0.26** OOS) | ❌ | Copying loses −7 to −9%: you inherit their pushed price |
| Follower / momentum bots | They select 2× better | ❌ | Buy the confirmation, eat the fade (16s scalp, median 1.00×) |
| Moonshot hold (venture) | Selection strengthens at tail (3.5× at 100×) | ❌ | Negative even optimistically; the spike is unsellable |
| Rug avoidance | Rug tokens fade harder | ❌ | The rug and the moonshot are the *same* token |
| **Insider extraction** | — | **✅ +EV** | The only positive seat: free allocation + retail marks |

**Wallet forensics** (reconstructed from raw on-chain flow):
- **3.5%** of wallets are machines doing **~37%** of all buys. One spray-bot bought **60,722 distinct tokens** in 7 days; same-block snipers enter at a **~2ms** median.
- **Sybil fleets** detected behaviorally — strongest linked pair shares **1,400+ buys within 1 second at 59% overlap** (one operator, two wallets).
- **Insider extraction:** 6,812 wallets extracted **~645,000 SOL in 7 days**; top wallet pulled **46,519 SOL**. Per dev-dump position: median **0.228 SOL**, mean **+3.39 SOL**, top 1% of positions = 50% of all extraction — a fat-tailed lottery paid for by retail.

Full write-up: **[FINDINGS.md](FINDINGS.md)**.

---

## Repo map

**Rust data-plane** (`src/`, `bin/`): `relay` (ws fan-out) · `recorder` (per-launch curve watcher) · `sniper` (paper execution, bonding-curve fills) · `poller` / `ticks` (free-RPC price) · `engine` (constant-product x·y=k math).

**Python research harness** (`analysis/`):
| module | role |
|---|---|
| `features.py` | order-flow features + **bonding-curve fill simulation** |
| `wallet_lib.py` | realized-PnL reconstruction, persistence / IC, copy-trade sim |
| `bot_lib.py` | behavioral bot/human classifier + co-buy **fleet (sybil) detection** |
| `moonshot_lib.py` / `venture_hold.py` | long-horizon peak selection + venture basket |
| `verify_tail.py` · `exit_timing.py` · `copyability.py` · `selection_vs_speed.py` | out-of-sample verification of the one candidate edge |
| `rug_analysis.py` · `dev_dump_returns.py` · `top_wallets.py` · `cluster_targets.py` | insider / rug forensics |
| notebooks | `trader_identity` · `model_backtest` · `moonshot` · `strategy_lab` |

**Stack:** Rust (tokio, single-task async), Python (pandas, scikit-learn, Streamlit), free-tier infra only. Data (~37M trades) is regenerated by the collectors and not committed.

---

## Ethics & scope

100% **paper mode** — no keys, no live execution, **0 SOL risked**. The insider / rug analysis is **defensive forensics** on public on-chain data (understanding and detecting extraction), not a playbook. No strategy here involves deceiving counterparties.
