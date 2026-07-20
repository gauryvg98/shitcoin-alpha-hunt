"""Is 5x the wrong moonshot bar? Measure the REAL peak-multiple distribution (how far does
the tail actually go?) and whether the multi-fleet-convergence selection signal strengthens
or washes out at higher thresholds (5x -> 1000x). peak = max price / first price, over all
available data incl. post-grad AMM prints (which flow through trades_stream as high-vsol)."""
import gzip, json
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS = ["20260710", "20260711", "20260712"]

print("classify + clean fleets...", flush=True)
c = B.classify(B.wallet_features(DAYS))
omni = set(c[c.n_mints > 3000].wallet)
mset = set(c[(c.n_mints >= 50) & (~c.wallet.isin(omni))].wallet)
edges = B.cooccurrence_graph(DAYS, mset, early_secs=60, first_k=40, dt_secs=1.0)
br = edges.groupby("a").weight.sum().add(edges.groupby("b").weight.sum(), fill_value=0)
edges["ov"] = edges.apply(lambda r: r.weight / min(br.get(r.a, 1), br.get(r.b, 1)), axis=1)
strong = edges[(edges.weight >= 8) & (edges.ov > 0.15)]
fleets = [f for f in B.fleets(strong, min_weight=8) if len(f) >= 3]
wallet_fleet = {w: i for i, f in enumerate(fleets) for w in f}
print(f"fleets (>=3): {len(fleets)} | fleet wallets: {len(wallet_fleet):,}")

t0 = {}
for d in DAYS:
    p = DATA / f"launches_all-{d}.jsonl.gz"
    if p.exists():
        for r in W._safe(p):
            if r.get("mint"): t0[r["mint"]] = pd.Timestamp(r["ts"]).value

print("stream peak + fleet targeting...", flush=True)
tok = defaultdict(lambda: dict(p0=None, peak=0.0, fleets=set()))
for d in DAYS + ["20260713", "20260714"]:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): continue
    for r in W._safe(p):
        m = r.get("mint")
        if m not in t0: continue
        a = tok[m]; pr = r.get("price", 0.0)
        if a["p0"] is None and pr > 0: a["p0"] = pr
        if pr > a["peak"]: a["peak"] = pr
        w = r.get("trader")
        if r.get("side") == "buy" and w in wallet_fleet:
            a["fleets"].add(wallet_fleet[w])

rows = [dict(peak_mult=a["peak"] / a["p0"], n_fleets=len(a["fleets"]))
        for m, a in tok.items() if a["p0"] and a["p0"] > 0]
df = pd.DataFrame(rows)
pk = df.peak_mult

print(f"\ntokens: {len(df):,}")
print(f"=== REAL PEAK-MULTIPLE DISTRIBUTION (is 1000x 'easy'?) ===")
for q in [50, 75, 90, 95, 99, 99.9, 99.99]:
    print(f"  p{q:<6}: {np.percentile(pk, q):>10.2f}x")
print(f"  max    : {pk.max():>10.2f}x")
for thr in [2, 5, 10, 25, 50, 100, 500, 1000]:
    n = (pk >= thr).sum()
    print(f"  >= {thr:>4}x : {n:>6,} tokens  ({(pk>=thr).mean()*100:6.3f}%  = 1 in {int(len(df)/max(n,1)):,})")

print(f"\n=== DOES multi-fleet CONVERGENCE predict BETTER at higher thresholds? ===")
base = df; multi = df[df.n_fleets >= 2]
print(f"  {'threshold':>10} {'base rate':>10} {'multi-fleet':>12} {'LIFT':>6}")
for thr in [5, 10, 25, 50, 100]:
    b = (base.peak_mult >= thr).mean()
    m = (multi.peak_mult >= thr).mean()
    print(f"  {thr:>9}x {b*100:>9.3f}% {m*100:>11.3f}% {m/max(b,1e-12):>5.1f}x")
print(f"\n  (multi-fleet n={len(multi):,}. Rising lift => convergence predicts the MONSTERS better,")
print(f"   selection matters MORE at the tail. Falling lift => big winners are unpredictable lottery.)")
