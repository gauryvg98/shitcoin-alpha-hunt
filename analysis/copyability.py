"""Copyability sim: can WE profit by following the verified 5-30s clean-winner wallets,
a beat behind, with real bonding-curve fills + fees? Their per-trade median is 1.00x
(breakeven) — so the prediction is that any added latency/cost sinks us. This tests it
across entry latencies and a fast-scalp exit, using the existing wallet_lib machinery."""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]      # define the winner set here
TEST  = [f"202607{d:02d}" for d in range(8, 15)]     # copy them here (strictly later)


def decompose(days, wallets):
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists():
            p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists():
            continue
        for r in W._safe(p):
            w = r.get("trader")
            if w not in wallets:
                continue
            k = (w, r.get("mint"))
            a = acc.get(k) or acc.setdefault(k, [0.0, 0.0])
            a[0 if r.get("side") == "buy" else 1] += abs(r.get("sol", 0.0))
    per = {}
    for (w, m), (b, s) in acc.items():
        d = per.get(w) or per.setdefault(w, dict(raw=0.0, rt=0.0, sellonly=0.0))
        d["raw"] += s - b
        if b > 0 and s > 0: d["rt"] += s - b
        elif s > 0: d["sellonly"] += s
    return pd.DataFrame([dict(wallet=w, **v) for w, v in per.items()])


print("build verified 5-30s clean-winner set from TRAIN...", flush=True)
c = B.classify(B.wallet_features(TRAIN))
cohort = set(c[c.archetype.isin(["follower_bot", "likely_bot"])].wallet)
tr = decompose(TRAIN, cohort)
tr["phantom_frac"] = tr.sellonly / (tr.sellonly + tr.rt.clip(lower=0)).clip(lower=1e-9)
clean = tr[(tr.raw > 0) & (tr.rt > 0) & (tr.phantom_frac < 0.5)].merge(
    c[["wallet", "med_entry_lat_s"]], on="wallet", how="left")
smart = set(clean[(clean.med_entry_lat_s >= 5) & (clean.med_entry_lat_s < 30)].wallet)
print(f"signal wallets (verified, 5-30s entry): {len(smart):,}")

print("capture trigger-anchored paths in TEST (their buy = trigger)...", flush=True)
full = pd.concat([W.copy_trade_day_full(d, smart, hold_secs=60, early_secs=90)
                  for d in TEST], ignore_index=True)
print(f"trigger events: {len(full):,}")

print("\n=== OUR copy PnL — enter a beat behind, curve fills, fast-scalp exit ===")
print(f"{'latency':>8} {'exit rule':>14} {'mean%':>8} {'median%':>8} {'win%':>6} {'impact%':>8}")
for lat in [1, 2, 3, 5]:
    for tp, sl, hold_lbl in [(1.3, None, "TP1.3/timeout"), (1.5, None, "TP1.5/timeout")]:
        pnl, reason = W.sim_at_latency(full, latency_secs=lat, buy_sol=0.1,
                                       take_profit=tp, stop_loss=sl, fee=0.01)
        # entry impact via a quick pass is embedded in sim; approximate from reasons only here
        print(f"{lat:>7}s {hold_lbl:>14} {pnl.mean():>7.2f} {pnl.median():>8.2f} "
              f"{(pnl>0).mean()*100:>5.0f} {'-':>8}")
print("\n(buy_sol 0.1 SOL; priority fees NOT included — subtract ~2-4% more at this size.)")
print("positive at any latency => real copyable lead; negative across => edge is theirs, unreachable.")
