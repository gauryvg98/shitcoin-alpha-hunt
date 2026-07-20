"""Rug/insider detection + avoidance value. No dev pubkey in data, so we fingerprint the
behavior: wallets that SELL far more tokens than they BOUGHT on-curve (got tokens from dev
allocation / bundling, not from buying) and extract SOL, across many tokens = serial
insiders/ruggers. Then: freeze that set from TRAIN and test on TEST whether tokens they
touch early fade/die more -> is a rugger-avoidance blocklist worth anything (at any latency)?
"""
import numpy as np, pandas as pd
from pathlib import Path
from collections import defaultdict
import wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]      # identify ruggers here
TEST  = [f"202607{d:02d}" for d in range(8, 15)]     # test avoidance here (strictly later)
GRAD = 115.0


def wallet_token_flows(days):
    """Per-wallet aggregate: tokens & SOL bought vs sold, distinct mints. Memory-light."""
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists(): continue
        for r in W._safe(p):
            w = r.get("trader")
            if not w: continue
            a = acc.get(w)
            if a is None:
                a = acc[w] = [0.0, 0.0, 0.0, 0.0, set()]  # buy_tok, sell_tok, buy_sol, sell_sol, mints
            tk = abs(r.get("tokens", 0.0)); sol = abs(r.get("sol", 0.0))
            a[4].add(r.get("mint"))
            if r.get("side") == "buy": a[0] += tk; a[2] += sol
            else: a[1] += tk; a[3] += sol
    return pd.DataFrame([dict(wallet=w, buy_tok=a[0], sell_tok=a[1], buy_sol=a[2],
                             sell_sol=a[3], n_mints=len(a[4])) for w, a in acc.items()])


print("scan TRAIN wallet token-flows...", flush=True)
wf = wallet_token_flows(TRAIN)
wf["realized"] = wf.sell_sol - wf.buy_sol
wf["tok_ratio"] = wf.sell_tok / wf.buy_tok.clip(lower=1.0)
# serial insider/rugger: dumped >=30% more tokens than bought (had un-bought allocation),
# extracted real SOL, across many tokens
rug = wf[(wf.tok_ratio >= 1.3) & (wf.realized > 2.0) & (wf.n_mints >= 5)]
ruggers = set(rug.wallet)
print(f"wallets: {len(wf):,} | serial insiders/ruggers: {len(ruggers):,}")
print(f"\n=== PROFIT ANALYSIS — what the rug/insider class extracts (TRAIN, 7d) ===")
print(f"  total extracted: {rug.realized.sum():,.0f} SOL")
print(f"  per wallet: median {rug.realized.median():.1f} | mean {rug.realized.mean():.1f} | "
      f"p90 {rug.realized.quantile(.9):.0f} | max {rug.realized.max():,.0f} SOL")
print(f"  median tokens: {int(rug.n_mints.median())} mints | median token-dump ratio {rug.tok_ratio.median():.1f}x")
print(f"  top-10 extractors: {rug.nlargest(10,'realized').realized.astype(int).tolist()} SOL")

# ── avoidance value: do TEST tokens touched early by a frozen rugger fade/die more? ──
t0 = {}
for d in TEST:
    p = DATA / f"launches_all-{d}.jsonl.gz"
    if not p.exists(): p = DATA / f"launches_all-{d}.jsonl"
    if p.exists():
        for r in W._safe(p):
            if r.get("mint"): t0[r["mint"]] = pd.Timestamp(r["ts"]).value

print("\nscan TEST tokens for early rugger presence + outcomes...", flush=True)
tok = defaultdict(lambda: dict(p0=None, peak=0.0, final=None, maxv=0.0, rug=False))
for d in TEST + [(pd.Timestamp(TEST[-1]) + pd.Timedelta(days=1)).strftime("%Y%m%d")]:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): continue
    for r in W._safe(p):
        m = r.get("mint"); lt = t0.get(m)
        if lt is None: continue
        a = tok[m]; pr = r.get("price", 0.0); v = r.get("vsol", 0.0)
        age = (pd.Timestamp(r["ts"]).value - lt) / 1e9
        if a["p0"] is None and pr > 0: a["p0"] = pr
        if pr > a["peak"]: a["peak"] = pr
        if pr > 0: a["final"] = pr
        if v > a["maxv"]: a["maxv"] = v
        if (not a["rug"]) and r.get("side") == "buy" and age <= 60 and r.get("trader") in ruggers:
            a["rug"] = True
rows = [dict(rug=a["rug"], peak=a["peak"]/a["p0"], final=a["final"]/a["p0"], grad=a["maxv"]>=GRAD)
        for a in tok.values() if a["p0"] and a["p0"] > 0 and a["final"]]
df = pd.DataFrame(rows)

print(f"\n=== AVOIDANCE VALUE — tokens with an early rugger vs without (TEST) ===")
print(f"  {'cohort':>18} {'n':>8} {'grad%':>7} {'med peak':>9} {'med final':>10} {'%dead(<0.1x)':>13} {'%>=5x':>7}")
for lbl, sub in [("rugger present", df[df.rug]), ("clean (no rugger)", df[~df.rug])]:
    print(f"  {lbl:>18} {len(sub):>8,} {sub.grad.mean()*100:>6.2f} {sub.peak.median():>9.2f} "
          f"{sub.final.median():>10.2f} {(sub.final<0.1).mean()*100:>12.1f} {(sub.peak>=5).mean()*100:>6.1f}")
print(f"\n  rugger-touched tokens = {df.rug.mean()*100:.0f}% of all. If they die/fade MORE, a frozen")
print(f"  rugger blocklist is a latency-tolerant AVOIDANCE edge (don't hold what they're dumping).")

# ── the exploit test: does rugger-FILTERING turn a hold basket positive? ──
def basket(sub, tp, fee=0.01):
    mult = np.where(sub.peak >= tp, tp, sub.final)   # TP limit-fill (optimistic) else ride to final
    return (mult * (1 - fee) / (1 + fee) - 1).mean() * 100
print(f"\n=== HOLD-BASKET PnL by cohort (equal-weight, TP-or-final, OPTIMISTIC fills) ===")
print(f"  {'TP':>5} {'ALL':>9} {'rugger-only':>12} {'CLEAN(filtered)':>16}")
for tp in [3, 5, 10]:
    print(f"  {tp:>4}x {basket(df,tp):>8.1f}% {basket(df[df.rug],tp):>11.1f}% {basket(df[~df.rug],tp):>15.1f}%")
print(f"\n  If CLEAN >= ALL and > 0 => rugger-avoidance is a real latency-tolerant edge.")
print(f"  If CLEAN < ALL => filtering removed the moonshots too; avoidance backfires.")
