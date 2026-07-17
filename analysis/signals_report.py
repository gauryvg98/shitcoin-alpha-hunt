"""Grade KOL channels: join their calls against recorded curve price paths.

For every (channel, call, mint) where the recorder has curve data:
  - pre_run   : price at call time vs launch price (how much move the caller
                already captured — the front-run fingerprint)
  - ret_5m    : price 5 minutes after the call vs call price (what a follower got)
  - max_15m   : best exit within 15 minutes of the call
  - paper_pnl : simulated follow (enter at call price +5% slip, 1% fee each way,
                TP at 1.5x else exit at +15m value)

Aggregates per channel -> prints + writes data/signals_report.csv (dashboard reads it).
Coverage is partial by design: we can only grade calls on tokens young enough
for the recorder to have watched (first 30 min). That skews toward exactly the
curve-stage calls we could act on, which is the population that matters.

Run: analysis/.venv/bin/python analysis/signals_report.py
"""

import glob
import gzip
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FEE = 0.01
SLIP = 0.05


def read_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def load(pattern):
    return pd.DataFrame(
        r for p in sorted(glob.glob(str(DATA / pattern))) for r in read_lines(p)
    )


signals = load("signals-*.jsonl*")
if signals.empty:
    raise SystemExit("no signals collected yet")
signals = signals.explode("mints").rename(columns={"mints": "mint"})
signals = signals.drop_duplicates(["channel", "post_id", "mint"])
signals["ts"] = pd.to_datetime(signals.ts, utc=True)

launches = load("launches_all-*.jsonl*").drop_duplicates("mint")

# Stream snapshots, keeping only called mints (files grow ~100MB/day).
# Signal-called tokens are watched on demand by the recorder (PDA-derived),
# so coverage isn't limited to tokens we saw launch.
signal_mints = set(signals.mint)
snap_rows = [
    r
    for p in sorted(glob.glob(str(DATA / "curve_snapshots-*.jsonl*")))
    for r in read_lines(p)
    if r["mint"] in signal_mints
]
snaps = pd.DataFrame(snap_rows)
watched_mints = set(snaps.mint) if not snaps.empty else set()

results = []
for sig in signals.itertuples():
    if sig.mint not in watched_mints or snaps.empty:
        continue
    path = snaps[snaps.mint == sig.mint].copy()
    if path.empty:
        continue
    path["ts"] = pd.to_datetime(path.ts, utc=True)
    path["price"] = path.vsol / path.vtokens
    path = path.sort_values("ts")
    launch = launches[launches.mint == sig.mint]
    # Signal-watched tokens have no launch row; fall back to first observed price.
    p0 = (launch.vsol / launch.vtokens).iloc[0] if not launch.empty else path.price.iloc[0]

    before = path[path.ts <= sig.ts]
    after = path[(path.ts > sig.ts) & (path.ts <= sig.ts + pd.Timedelta(minutes=15))]
    if after.empty:
        continue  # call happened after our watch window closed (or before it)
    p_call = before.price.iloc[-1] if not before.empty else p0

    at_5m = path[path.ts <= sig.ts + pd.Timedelta(minutes=5)]
    ret_5m = (at_5m.price.iloc[-1] / p_call) if not at_5m.empty else float("nan")
    max_15m = after.price.max() / p_call

    entry = p_call * (1 + SLIP) * (1 + FEE)
    exit_mult = 1.5 if max_15m >= 1.5 * (1 + SLIP) else after.price.iloc[-1] / p_call
    pnl_pct = (exit_mult * p_call * (1 - FEE)) / entry - 1

    results.append(
        {
            "channel": sig.channel,
            "mint": sig.mint,
            "call_ts": sig.ts,
            "pre_run": p_call / p0,
            "ret_5m": ret_5m,
            "max_15m": max_15m,
            "paper_pnl_pct": pnl_pct * 100,
        }
    )

per_call = pd.DataFrame(results)
print(f"{len(signals)} calls | {len(watched_mints)} mints overlap recorder | {len(per_call)} gradeable\n")
if per_call.empty:
    raise SystemExit("no gradeable calls yet — need more overlap between signals and recorder window")

report = (
    per_call.groupby("channel")
    .agg(
        calls=("mint", "size"),
        med_pre_run=("pre_run", "median"),
        med_ret_5m=("ret_5m", "median"),
        success_rate=("max_15m", lambda s: (s >= 1.2).mean()),
        avg_pnl_pct=("paper_pnl_pct", "mean"),
        total_pnl_pct=("paper_pnl_pct", "sum"),
    )
    .round(3)
    .sort_values("avg_pnl_pct", ascending=False)
)
print(report.to_string())
report.to_csv(DATA / "signals_report.csv")
per_call.to_csv(DATA / "signals_per_call.csv", index=False)
print(f"\nwrote {DATA/'signals_report.csv'} (+ per-call detail)")
