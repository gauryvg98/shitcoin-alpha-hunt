"""What do the coordinated FLEETS buy? Do the linked clusters converge on high-value
tokens (graduators / moonshots) in lockstep — a coordinated-pump signature — or just
spray? Take the clean fleets (bot_lib), then measure their targeted tokens' graduation
& peak multiple vs baseline, and how concentrated their targeting is."""
import gzip, json
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS = ["20260710", "20260711", "20260712"]
GRAD = 115.0

print("classify + build clean fleets...", flush=True)
c = B.classify(B.wallet_features(DAYS))
omni = set(c[c.n_mints > 3000].wallet)
mset = set(c[(c.n_mints >= 50) & (~c.wallet.isin(omni))].wallet)
edges = B.cooccurrence_graph(DAYS, mset, early_secs=60, first_k=40, dt_secs=1.0)
br = edges.groupby("a").weight.sum().add(edges.groupby("b").weight.sum(), fill_value=0)
edges["ov"] = edges.apply(lambda r: r.weight / min(br.get(r.a, 1), br.get(r.b, 1)), axis=1)
strong = edges[(edges.weight >= 8) & (edges.ov > 0.15)]
fleets = [f for f in B.fleets(strong, min_weight=8) if len(f) >= 3]     # real clusters only
fleet_wallets = set().union(*fleets) if fleets else set()
wallet_fleet = {w: i for i, f in enumerate(fleets) for w in f}
print(f"clean fleets (>=3 wallets): {len(fleets)} | wallets in fleets: {len(fleet_wallets):,}")

# launch t0
t0 = {}
for d in DAYS:
    p = DATA / f"launches_all-{d}.jsonl.gz"
    if p.exists():
        for r in W._safe(p):
            if r.get("mint"): t0[r["mint"]] = pd.Timestamp(r["ts"]).value

print("stream: per-token fleet targeting + peak/graduation...", flush=True)
tok = defaultdict(lambda: dict(maxv=0.0, p0=None, peak=0.0, fleets=set(), fleet_buys=0))
for d in DAYS + ["20260713"]:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): continue
    for r in W._safe(p):
        m = r.get("mint")
        if m not in t0: continue
        a = tok[m]; v = r.get("vsol", 0.0); pr = r.get("price", 0.0)
        if a["p0"] is None and pr > 0: a["p0"] = pr
        if v > a["maxv"]: a["maxv"] = v
        if pr > a["peak"]: a["peak"] = pr
        w = r.get("trader")
        if r.get("side") == "buy" and w in wallet_fleet:
            a["fleets"].add(wallet_fleet[w]); a["fleet_buys"] += 1

rows = []
for m, a in tok.items():
    if a["p0"] is None or a["p0"] <= 0: continue
    rows.append(dict(mint=m, grad=a["maxv"] >= GRAD, peak_mult=a["peak"] / a["p0"],
                     n_fleets=len(a["fleets"]), fleet_targeted=len(a["fleets"]) > 0,
                     multi_fleet=len(a["fleets"]) >= 2))
df = pd.DataFrame(rows)
base_g = df.grad.mean(); base_m = (df.peak_mult >= 5).mean()

def line(lbl, sub):
    print(f"  {lbl:34} n={len(sub):>7,} | grad {sub.grad.mean()*100:5.2f}% ({sub.grad.mean()/base_g:4.1f}x) "
          f"| >=5x {((sub.peak_mult>=5).mean())*100:5.2f}% ({(sub.peak_mult>=5).mean()/max(base_m,1e-9):4.1f}x)")

print(f"\n=== WHAT FLEETS TARGET vs baseline (base grad {base_g*100:.2f}%, base >=5x {base_m*100:.2f}%) ===")
line("ALL launches (baseline)", df)
line("fleet-targeted (>=1 fleet)", df[df.fleet_targeted])
line("MULTI-fleet (>=2 clusters converge)", df[df.multi_fleet])
print(f"\nfleet-targeted tokens: {df.fleet_targeted.mean()*100:.1f}% of all | "
      f"multi-fleet convergence: {df.multi_fleet.sum():,} tokens")
print("high grad/moonshot lift on fleet-targeted => clusters converge on winners (coordinated);")
print("~1x lift => they spray indiscriminately (no selection in the coordination).")
