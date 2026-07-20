"""When do the VERIFIED clean-winner wallets book profits? Reconstruct their per-position
hold time (buy -> last sell) and realized multiple (sell_sol / buy_sol), split by how fast
they entered. This is the exit-discipline half we never measured — and the input a copy sim
needs. Uses the same clean-winner definition as verify_tail.py."""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]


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
            s = abs(r.get("sol", 0.0))
            a[0 if r.get("side") == "buy" else 1] += s
    per = {}
    for (w, m), (b, s) in acc.items():
        d = per.get(w) or per.setdefault(w, dict(raw=0.0, rt=0.0, sellonly=0.0))
        d["raw"] += s - b
        if b > 0 and s > 0:
            d["rt"] += s - b
        elif s > 0:
            d["sellonly"] += s
    return pd.DataFrame([dict(wallet=w, **v) for w, v in per.items()])


print("classify + decompose train...", flush=True)
c = B.classify(B.wallet_features(TRAIN))
cohort = set(c[c.archetype.isin(["follower_bot", "likely_bot"])].wallet)
tr = decompose(TRAIN, cohort)
tr["phantom_frac"] = tr.sellonly / (tr.sellonly + tr.rt.clip(lower=0)).clip(lower=1e-9)
clean = set(tr[(tr.raw > 0) & (tr.rt > 0) & (tr.phantom_frac < 0.5)].wallet)
print(f"clean winners: {len(clean):,}")

print("reconstructing positions (entry age + hold + realized multiple)...", flush=True)
beh = W.trade_behavior(TRAIN, clean)
rt = beh[beh.round_trip & beh.hold_s.notna() & (beh.buy_sol > 0)].copy()
rt["mult"] = rt.sell_sol / rt.buy_sol          # realized SOL multiple per position
rt = rt.merge(c[["wallet", "med_entry_lat_s"]], on="wallet", how="left")
print(f"round-trip positions: {len(rt):,}  (round-trip rate {beh.round_trip.mean():.0%})")

h = rt.hold_s
print(f"\n=== WHEN DO THEY BOOK? hold time (buy -> last sell) ===")
print(f"  median {h.median():.0f}s | p25 {h.quantile(.25):.0f}s p75 {h.quantile(.75):.0f}s")
print(f"  <30s {(h<30).mean()*100:.0f}% | <2min {(h<120).mean()*100:.0f}% | "
      f"<10min {(h<600).mean()*100:.0f}% | >1h {(h>3600).mean()*100:.0f}%")
print(f"\n=== AT WHAT GAIN? realized multiple (sell_sol/buy_sol) ===")
print(f"  median {rt.mult.median():.2f}x | win(>1) {(rt.mult>1).mean()*100:.0f}% | "
      f"p90 {rt.mult.quantile(.9):.2f}x | share of positions >2x: {(rt.mult>2).mean()*100:.1f}%")

print(f"\n=== EXIT DISCIPLINE BY ENTRY SPEED ===")
for lo, hi, lbl in [(0, 5, "<5s"), (5, 30, "5-30s"), (30, 1e9, ">30s")]:
    b = rt[(rt.med_entry_lat_s >= lo) & (rt.med_entry_lat_s < hi)]
    if len(b) < 20:
        continue
    print(f"  entry {lbl:6}: n={len(b):>6,} | median hold {b.hold_s.median():>5.0f}s | "
          f"median mult {b.mult.median():.2f}x | win {(b.mult>1).mean()*100:.0f}% | "
          f">2x {(b.mult>2).mean()*100:.1f}%")
