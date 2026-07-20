"""Forensic: return DISTRIBUTION of the 'acquire allocation -> dump' pattern. For the
identified insider wallets, reconstruct EVERY per-token position (not just the wins) and
measure SOL extracted = sell_sol - buy_sol. Including the failures (launches that found no
buyers to dump on) is the whole point -- it turns 'top wallet made 46k' into an honest EV.
Descriptive analysis of historical on-chain behavior only."""
import numpy as np, pandas as pd
from pathlib import Path
import wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS = [f"202607{d:02d}" for d in range(1, 8)]


def wallet_agg(days):
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists(): continue
        for r in W._safe(p):
            w = r.get("trader")
            if not w: continue
            a = acc.get(w) or acc.setdefault(w, [0.0, 0.0, 0.0, 0.0, set()])
            tk = abs(r.get("tokens", 0.0)); sol = abs(r.get("sol", 0.0))
            a[4].add(r.get("mint"))
            if r.get("side") == "buy": a[0] += tk; a[2] += sol
            else: a[1] += tk; a[3] += sol
    return acc


print("pass 1: identify insider wallets...", flush=True)
agg = wallet_agg(DAYS)
insiders = {w for w, a in agg.items()
            if a[1] >= 1.3 * max(a[0], 1.0) and (a[3] - a[2]) > 2.0 and len(a[4]) >= 5}
print(f"insider wallets: {len(insiders):,}", flush=True)

print("pass 2: per (insider, token) positions...", flush=True)
pos = {}
for d in DAYS:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
    if not p.exists(): continue
    for r in W._safe(p):
        w = r.get("trader")
        if w not in insiders: continue
        k = (w, r.get("mint"))
        a = pos.get(k) or pos.setdefault(k, [0.0, 0.0, 0.0, 0.0])  # btok,stok,bsol,ssol
        tk = abs(r.get("tokens", 0.0)); sol = abs(r.get("sol", 0.0))
        if r.get("side") == "buy": a[0] += tk; a[2] += sol
        else: a[1] += tk; a[3] += sol

df = pd.DataFrame([dict(buy_tok=a[0], sell_tok=a[1], buy_sol=a[2], sell_sol=a[3])
                   for a in pos.values()])
df["extract"] = df.sell_sol - df.buy_sol
# 'dev-buy-then-dump' subset = had allocation (sold more tokens than bought on-curve)
dd = df[df.sell_tok > 1.3 * df.buy_tok.clip(lower=1e-9)]

print(f"\n=== PER-POSITION EXTRACTION across ALL {len(df):,} insider positions ===")
e = df.extract
print(f"  median {e.median():.3f} SOL | mean {e.mean():.3f} SOL")
print(f"  extract <= 0 (FAILED — no one to dump on): {(e<=0).mean()*100:.0f}%")
print(f"  extract < 0.1 SOL (basically nothing):      {(e<0.1).mean()*100:.0f}%")
for q in [50, 75, 90, 95, 99, 99.9]:
    print(f"  p{q:<5}: {np.percentile(e, q):>8.2f} SOL")
print(f"  max: {e.max():,.1f} SOL")

print(f"\n=== THE LOTTERY: where does the money come from? ===")
tot = e[e > 0].sum()
top1 = df.nlargest(int(len(df) * 0.01), "extract").extract.sum()
print(f"  total extracted (winning positions): {tot:,.0f} SOL")
print(f"  top 1% of positions account for: {top1/tot*100:.0f}% of it")
print(f"  positions extracting > 1 SOL: {(e>1).mean()*100:.1f}%  | > 10 SOL: {(e>10).mean()*100:.2f}%")

print(f"\n=== EV of the pattern PER LAUNCH ATTEMPT (honest business case) ===")
print(f"  mean extraction per position: {e.mean():.2f} SOL")
print(f"  BUT median: {e.median():.3f} SOL — a typical dev-dump extracts almost nothing.")
print(f"  You'd need ~{int(1/max((e>10).mean(),1e-9)):,} launches to average one >10 SOL hit.")
print(f"  (and each 'hit' requires real buyers to have shown up = the deception/attention step.)")
