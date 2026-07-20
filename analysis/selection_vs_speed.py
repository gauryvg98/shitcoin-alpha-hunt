"""Is the edge SPEED or SELECTION? Take tokens the verified winners pick, and compare
forward returns when entered FAST (5s) vs SLOW (60s), against a random baseline at the
same ages. Selection held-constant-on-speed = (selected minus baseline) at a fixed age.
If selected beats baseline at 60s AND clears ~1 after costs -> selection is a real,
latency-TOLERANT edge. If it fades / matches baseline when slow -> the edge was speed."""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W, features as F

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]
TEST  = [f"202607{d:02d}" for d in range(8, 15)]
FWD = 300  # forward window (s) after entry


def decompose(days, wallets):
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists(): continue
        for r in W._safe(p):
            w = r.get("trader")
            if w not in wallets: continue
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


print("build verified winner set from TRAIN...", flush=True)
c = B.classify(B.wallet_features(TRAIN))
cohort = set(c[c.archetype.isin(["follower_bot", "likely_bot"])].wallet)
tr = decompose(TRAIN, cohort)
tr["phantom_frac"] = tr.sellonly / (tr.sellonly + tr.rt.clip(lower=0)).clip(lower=1e-9)
smart = set(tr[(tr.raw > 0) & (tr.rt > 0) & (tr.phantom_frac < 0.5)].wallet)
print(f"verified winner wallets: {len(smart):,}")

# launch t0 + p0
t0 = {}
for d in TEST:
    p = DATA / f"launches_all-{d}.jsonl.gz"
    if not p.exists(): p = DATA / f"launches_all-{d}.jsonl"
    if p.exists():
        for r in W._safe(p):
            if r.get("mint"): t0[r["mint"]] = pd.Timestamp(r["ts"]).value

print("capture per-token entry states (5s, 60s) + forward returns in TEST...", flush=True)
acc = {}
for d in TEST + [(pd.Timestamp(TEST[-1]) + pd.Timedelta(days=1)).strftime("%Y%m%d")]:
    p = DATA / f"trades_stream-{d}.jsonl.gz"
    if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
    if not p.exists(): continue
    for r in W._safe(p):
        m = r.get("mint"); lt = t0.get(m)
        if lt is None: continue
        age = (pd.Timestamp(r["ts"]).value - lt) / 1e9
        if age < 0: continue
        a = acc.get(m)
        if a is None:
            a = acc[m] = dict(e5=None, e60=None, fmax=0.0, flast=None, sel=False)
        pr = r.get("price", 0.0); v = r.get("vsol", 0.0); vt = r.get("vtokens", 0.0)
        if a["e5"] is None and age >= 5 and pr > 0:
            a["e5"] = (pr, v, vt)
        if a["e60"] is None and age >= 60 and pr > 0:
            a["e60"] = (pr, v, vt)
        if a["e60"] is not None and 60 < age <= 60 + FWD and pr > 0:
            if pr > a["fmax"]: a["fmax"] = pr
            a["flast"] = pr
        if (not a["sel"]) and r.get("side") == "buy" and age <= 90 and r.get("trader") in smart:
            a["sel"] = True

rows = []
for m, a in acc.items():
    if a["e60"] is None or a["flast"] is None: continue
    p60 = a["e60"][0]
    # entry impact of a 0.1 SOL buy at 60s (fill realism)
    imp = F.entry_impact_pct(a["e60"][1], a["e60"][2], buy_sol=0.1) if a["e60"][1] > 0 else np.nan
    row = dict(sel=a["sel"], p60=p60,
               final_mult=a["flast"] / p60, max_mult=a["fmax"] / p60,
               impact60=imp)
    if a["e5"] is not None:
        row["fast_final"] = a["flast"] / a["e5"][0]   # entered at 5s, same forward exit
    rows.append(row)
df = pd.DataFrame(rows)

def summ(x, col):
    s = x[col].dropna()
    return f"median {s.median():.3f} | mean {s.mean():.3f} | %>1.5x {(s>=1.5).mean()*100:4.1f}"

print(f"\ntokens: {len(df):,}  ({df.sel.sum():,} selected by verified winners, "
      f"{(~df.sel).sum():,} baseline)")
print(f"\n=== SELECTION held at a SLOW 60s entry (speed removed) ===")
for lbl, sub in [("SELECTED (winners' picks)", df[df.sel]), ("BASELINE (all launches)", df[~df.sel])]:
    print(f"  {lbl:26} final: {summ(sub,'final_mult')}")
    print(f"  {'':26} max  : {summ(sub,'max_mult')}")
print(f"  entry impact of 0.1 SOL at 60s: selected {df[df.sel].impact60.median():.2f}% | "
      f"baseline {df[~df.sel].impact60.median():.2f}%")
print(f"\n=== SPEED effect on the SAME selected tokens (5s vs 60s entry, same exit) ===")
sd = df[df.sel]
print(f"  entered  5s: final {summ(sd,'fast_final')}")
print(f"  entered 60s: final {summ(sd,'final_mult')}")
print(f"\nREAD: if SELECTED>BASELINE at 60s -> selection predicts. If SELECTED_final<1 at 60s -> not")
print(f"monetizable when slow (fades). If 5s>>60s on same tokens -> the edge was SPEED, not the pick.")
