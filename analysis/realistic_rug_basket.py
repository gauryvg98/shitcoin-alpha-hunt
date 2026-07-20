"""Does the +23% rugger-basket survive REAL curve fills? The optimistic sim assumed you
sell at the TP mark instantly. Here we sell into the actual bonding curve (entry impact +
crater-on-exit), exactly the fill model that flipped the project's first +16.9% to -28%.
Buy rugger-touched tokens at 60s, TP via curve fill, hold to timeout. If it stays positive,
real lead. If it collapses (as predicted), the +23% was the flat-slippage ghost."""
import numpy as np, pandas as pd
from pathlib import Path
import wallet_lib as W, features as F

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]
TEST  = [f"202607{d:02d}" for d in range(8, 15)]


def wallet_token_flows(days):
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
    return {w: a for w, a in acc.items()}


print("identify ruggers from TRAIN...", flush=True)
acc = wallet_token_flows(TRAIN)
ruggers = {w for w, a in acc.items()
           if a[1] >= 1.3 * max(a[0], 1.0) and (a[3] - a[2]) > 2.0 and len(a[4]) >= 5}
print(f"ruggers: {len(ruggers):,}", flush=True)

t0 = {}
for d in TEST:
    p = DATA / f"launches_all-{d}.jsonl.gz"
    if not p.exists(): p = DATA / f"launches_all-{d}.jsonl"
    if p.exists():
        for r in W._safe(p):
            if r.get("mint"): t0[r["mint"]] = pd.Timestamp(r["ts"]).value

print("capture rugger-token entry@60s + forward reserve path in TEST...", flush=True)
acc2 = {}
for d in TEST + [(pd.Timestamp(TEST[-1]) + pd.Timedelta(days=1)).strftime("%Y%m%d")]:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): continue
    for r in W._safe(p):
        m = r.get("mint"); lt = t0.get(m)
        if lt is None: continue
        age = (pd.Timestamp(r["ts"]).value - lt) / 1e9
        if age < 0: continue
        a = acc2.get(m)
        if a is None: a = acc2[m] = dict(rug=False, e=None, path=[])
        pr = r.get("price", 0.0); v = r.get("vsol", 0.0); vt = r.get("vtokens", 0.0)
        if (not a["rug"]) and r.get("side") == "buy" and age <= 60 and r.get("trader") in ruggers:
            a["rug"] = True
        if a["e"] is None and age >= 60 and pr > 0 and v > 0:
            a["e"] = (pr, v, vt)
        elif a["e"] is not None and pr > 0 and len(a["path"]) < 150:
            a["path"].append({"price": pr, "vsol": v, "vtokens": vt})

def run(tp, subset):
    pnl = []
    for m, a in acc2.items():
        if a["e"] is None or a["rug"] != subset: continue
        p0, v0, vt0 = a["e"]
        sim = F.simulate_trade(a["path"], p_enter=p0, vsol_enter=v0, vtokens_enter=vt0,
                               buy_sol=0.1, take_profit=tp, stop_loss=None, fee=0.01)
        pnl.append(sim["pnl_pct"])
    return np.array(pnl)

print(f"\n=== REALISTIC CURVE-FILL rugger basket (buy 0.1 SOL @60s, sell into the curve) ===")
print(f"  {'TP':>5} {'rugger n':>9} {'mean%':>8} {'median%':>8} {'win%':>6}")
for tp in [3, 5, 10]:
    p = run(tp, True)
    print(f"  {tp:>4}x {len(p):>9,} {p.mean():>7.1f} {np.median(p):>8.1f} {(p>0).mean()*100:>5.0f}")
print(f"\n  Compare to the OPTIMISTIC +23%/+18.7%. Priority fees still excluded (subtract ~2-4% more).")
