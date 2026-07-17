"""Alpha scan: does anything observable by minute 2 predict a tradeable move after minute 2?

Motivated by the measured market clock (median pump peaks at ~51s): a t=0 race
is unwinnable on our infra, so the question is whether survivors that are still
accelerating at T=120s keep going long enough to enter *after* the knife fight.

Method:
  1. For every launch with a full watch window, build features known at T=120s:
       m2         — SOL inflow multiple so far (vsol@2m / vsol@0)
       act_early  — curve changes in (0, 60s]
       act_recent — curve changes in (60s, 120s]
       dev_buy    — creator's initial buy (known at t=0)
  2. Outcome: the price path AFTER 2m. Simulated trade: enter at 2m price with
     5% slippage + 1% fee each way; TP at +50%; else exit at last path price
     (window end), floor at whatever the path did. No lookahead.
  3. Grid-search simple rules on the FIRST HALF of the day (by launch time),
     then report the best rules' performance on the UNTOUCHED second half.

Run: analysis/.venv/bin/python analysis/alpha_scan.py
"""

import glob
import gzip
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
T_DECIDE = 120  # seconds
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


launches = load("launches_all-*.jsonl*").drop_duplicates("mint")
launches["ts"] = pd.to_datetime(launches.ts, utc=True)
outcomes = load("outcomes-*.jsonl*").drop_duplicates("mint")
full = outcomes[(outcomes.source == "launch") & (outcomes.watched_secs >= 1700)]
snaps = load("curve_snapshots-*.jsonl*")
snaps = snaps[snaps.vtokens > 0]
snaps["ts"] = pd.to_datetime(snaps.ts, utc=True)
snaps["price"] = snaps.vsol / snaps.vtokens

info = launches.set_index("mint")[["ts", "vsol", "vtokens", "dev_buy_sol"]]
rows = []
for mint, grp in snaps.groupby("mint"):
    if mint not in info.index or mint not in set(full.mint):
        continue
    meta = info.loc[mint]
    t0, vsol0 = meta.ts, meta.vsol
    p0 = meta.vsol / meta.vtokens
    g = grp.sort_values("ts")
    age = (g.ts - t0).dt.total_seconds()

    pre = g[age <= T_DECIDE]
    post = g[age > T_DECIDE]
    # features at decision time
    m2 = (pre.vsol.iloc[-1] / vsol0) if len(pre) else 1.0
    p_enter = pre.price.iloc[-1] if len(pre) else p0
    act_early = int((age <= 60).sum())
    act_recent = int(((age > 60) & (age <= T_DECIDE)).sum())

    # outcome after decision time (no lookahead into features)
    if post.empty:
        fut_max, fut_end = 1.0, 1.0
    else:
        fut_max = post.price.max() / p_enter
        fut_end = post.price.iloc[-1] / p_enter

    entry_cost = (1 + SLIP) * (1 + FEE)
    exit_mult = 1.5 if fut_max >= 1.5 * (1 + SLIP) else fut_end
    pnl = (exit_mult * (1 - FEE)) / entry_cost - 1

    rows.append(
        dict(mint=mint, t0=t0, m2=m2, act_early=act_early, act_recent=act_recent,
             dev_buy=meta.dev_buy_sol or 0.0, fut_max=fut_max, fut_end=fut_end,
             pnl_pct=pnl * 100)
    )

df = pd.DataFrame(rows).sort_values("t0")
# survivors only: token must still be alive-ish at decision time to even consider
alive = df[(df.act_recent >= 1)]
print(f"{len(df)} full-window tokens with path data | {len(alive)} alive at 2m\n")

split_ts = df.t0.median()
train, test = alive[alive.t0 <= split_ts], alive[alive.t0 > split_ts]
print(f"train n={len(train)} | test n={len(test)} (split at {split_ts:%H:%M} UTC)\n")

base = train.pnl_pct.mean()
print(f"baseline (enter every 2m-survivor, train): {base:+.1f}%/trade\n")

grid = []
for m2_min in [1.02, 1.05, 1.10, 1.20, 1.35]:
    for act_min in [1, 2, 3, 5, 8]:
        for dev_min in [0.0, 0.1, 0.5]:
            sel = train[(train.m2 >= m2_min) & (train.act_recent >= act_min) & (train.dev_buy >= dev_min)]
            if len(sel) < 15:
                continue
            grid.append(dict(m2_min=m2_min, act_min=act_min, dev_min=dev_min,
                             n=len(sel), hit=(sel.fut_max >= 1.5).mean(),
                             avg_pnl=sel.pnl_pct.mean()))
grid = pd.DataFrame(grid).sort_values("avg_pnl", ascending=False)
print("== top rules on TRAIN ==")
print(grid.head(6).round(3).to_string(index=False))

print("\n== those same rules on untouched TEST ==")
for _, r in grid.head(6).iterrows():
    sel = test[(test.m2 >= r.m2_min) & (test.act_recent >= r.act_min) & (test.dev_buy >= r.dev_min)]
    if sel.empty:
        continue
    print(f"m2>={r.m2_min:<5} act>={int(r.act_min)} dev>={r.dev_min:<4} "
          f"n={len(sel):<4} hit={(sel.fut_max >= 1.5).mean():.3f} avg_pnl={sel.pnl_pct.mean():+.1f}%")
print(f"\nbaseline on test: {test.pnl_pct.mean():+.1f}%/trade")
df.to_csv(DATA / "alpha_scan_features.csv", index=False)
