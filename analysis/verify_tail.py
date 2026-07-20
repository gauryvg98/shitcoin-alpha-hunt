"""Verify the profitable follower/likely-bot tail: real repeatable edge, or net-flow
boundary artifact? Three legs:
  A) decompose PnL into real round-trips vs sell-only phantom (pre-window bags)
  B) does profitability PERSIST train -> strictly-later test window?
  C) if survives, what do the winners do differently (entry age / hold / selection)?
"""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [f"202607{d:02d}" for d in range(1, 8)]     # 0701-0707
TEST  = [f"202607{d:02d}" for d in range(8, 15)]    # 0708-0714


def decompose(days, wallets):
    """Per (wallet,mint) buy/sell within window -> per-wallet PnL breakdown:
       raw = roundtrip_pnl + sellonly_proceeds - buyonly_cost."""
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists():
            p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists():
            continue
        for r in W._safe(p):        # truncation-tolerant reader
            w = r.get("trader")
            if w not in wallets:
                continue
            k = (w, r.get("mint"))
            a = acc.get(k)
            if a is None:
                a = acc[k] = [0.0, 0.0]      # buy_sol, sell_sol
            s = abs(r.get("sol", 0.0))
            if r.get("side") == "buy":
                a[0] += s
            else:
                a[1] += s
    per = {}
    for (w, m), (b, s) in acc.items():
        d = per.get(w)
        if d is None:
            d = per[w] = dict(raw=0.0, rt=0.0, sellonly=0.0, buyonly=0.0, n_rt=0, n_pos=0)
        d["raw"] += s - b
        if b > 0 and s > 0:
            d["rt"] += s - b; d["n_rt"] += 1
        elif s > 0:               # sold, never bought in-window = phantom positive (pre-window bag)
            d["sellonly"] += s
        elif b > 0:               # bought, not sold in-window = open position (phantom negative)
            d["buyonly"] += b
    return pd.DataFrame([dict(wallet=w, **v) for w, v in per.items()])


print("classifying train...", flush=True)
c = B.classify(B.wallet_features(TRAIN))
cohort = set(c[c.archetype.isin(["follower_bot", "likely_bot"])].wallet)
print(f"cohort (follower_bot + likely_bot): {len(cohort):,} wallets")

print("decomposing train...", flush=True)
tr = decompose(TRAIN, cohort)
print("decomposing test...", flush=True)
te = decompose(TEST, cohort)

# ── LEG A: artifact decomposition of the profitable tail ──────────────────
win = tr[tr.raw > 0].copy()
print(f"\n=== LEG A: is the tail's profit real round-trips or sell-only phantom? ===")
print(f"profitable-in-train cohort wallets: {len(win):,}, total raw PnL {win.raw.sum():,.0f} SOL")
print(f"  from real round-trips : {win.rt.clip(lower=0).sum():>10,.0f} SOL")
print(f"  from sell-only phantom: {win.sellonly.sum():>10,.0f} SOL  <-- boundary artifact")
print(f"  (open buy-only cost   : {win.buyonly.sum():>10,.0f} SOL held, not in raw-positive)")
share = win.sellonly.sum() / (win.rt.clip(lower=0).sum() + win.sellonly.sum())
print(f"  => sell-only share of gross positive: {share*100:.0f}%")
# per-wallet: how many winners are phantom-driven?
win["phantom_frac"] = win.sellonly / (win.sellonly + win.rt.clip(lower=0)).clip(lower=1e-9)
print(f"  winners that are >50% phantom: {(win.phantom_frac>0.5).mean()*100:.0f}% of them")
# the CLEAN tail = winners whose profit is round-trip driven
clean = win[(win.rt > 0) & (win.phantom_frac < 0.5)]
print(f"  CLEAN winners (round-trip-driven): {len(clean):,}  (total rt PnL {clean.rt.sum():,.0f} SOL)")

# ── LEG B: does clean profitability PERSIST into the later window? ─────────
m = tr.merge(te[["wallet", "raw", "rt"]].rename(columns={"raw": "te_raw", "rt": "te_rt"}),
             on="wallet", how="left")
m["te_raw"] = m.te_raw.fillna(0.0); m["te_rt"] = m.te_rt.fillna(0.0)
print(f"\n=== LEG B: persistence train -> strictly-later test ===")
# raw-based (contaminated) vs round-trip-based (clean)
for col, tcol, lbl in [("raw", "te_raw", "raw net-flow"), ("rt", "te_rt", "round-trip only")]:
    prof = m[m[col] > 0]
    both = prof[prof.wallet.isin(te.wallet)]
    rho = both[col].corr(both[tcol], method="spearman") if len(both) > 5 else float("nan")
    print(f"  [{lbl:16}] train-profitable: {len(prof):,} | "
          f"stay profitable in test: {(prof[tcol]>0).mean()*100:.0f}% | "
          f"median test {tcol}: {prof[tcol].median():+.2f} SOL | Spearman(train,test): {rho:.3f}")

# clean tail specifically
cln = m[m.wallet.isin(clean.wallet)]
print(f"\n  CLEAN tail ({len(cln)} round-trip winners) in test:")
print(f"    stay profitable (round-trip): {(cln.te_rt>0).mean()*100:.0f}% | "
      f"median test rt PnL: {cln.te_rt.median():+.2f} SOL | total {cln.te_rt.sum():+,.0f} SOL")
print(f"    >0.2 Spearman & majority-green => real repeatable edge; ~0 & coin-flip => luck/survivorship")

# ── LEG C: are the clean winners FAST (uncopyable) or SLOW (accessible)? ───
cf = clean.merge(c[["wallet", "archetype", "n_mints", "med_entry_lat_s",
                    "round_trip_rate", "modal_size_frac", "med_buy_sol"]], on="wallet", how="left")
cf = cf.merge(m[["wallet", "te_rt"]], on="wallet", how="left")
print(f"\n=== LEG C: what do the {len(cf)} clean winners look like? ===")
print("archetype mix:", cf.archetype.value_counts().to_dict())
print(f"entry latency: median {cf.med_entry_lat_s.median():.1f}s | "
      f"<5s {(cf.med_entry_lat_s<5).mean()*100:.0f}% | 5-30s {((cf.med_entry_lat_s>=5)&(cf.med_entry_lat_s<30)).mean()*100:.0f}% | "
      f">30s {(cf.med_entry_lat_s>=30).mean()*100:.0f}%")
print(f"\npersistence by ENTRY-SPEED bucket (does the edge survive at reachable latency?):")
for lo, hi, lbl in [(0, 5, "<5s   (wall)"), (5, 30, "5-30s (edge?)"), (30, 1e9, ">30s  (reachable)")]:
    b = cf[(cf.med_entry_lat_s >= lo) & (cf.med_entry_lat_s < hi)]
    if len(b) < 5:
        print(f"  {lbl:20}: n={len(b)} (too few)"); continue
    print(f"  {lbl:20}: n={len(b):>3} | train rt {b.rt.sum():>7,.0f} SOL | "
          f"test stay-green {(b.te_rt>0).mean()*100:>3.0f}% | median test {b.te_rt.median():+.2f} | total test {b.te_rt.sum():+,.0f} SOL")
