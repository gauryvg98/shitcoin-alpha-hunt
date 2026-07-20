"""Consolidated top-wallet walkthrough: merge behavioral classification (bot_lib) with
realized PnL + token-flow (insider/rug signature), over one window. Tag each top wallet
with the pattern it exemplifies, and surface archetype exemplars."""
import numpy as np, pandas as pd
from pathlib import Path
import bot_lib as B, wallet_lib as W

DATA = Path(__file__).resolve().parent.parent / "data"
DAYS = [f"202607{d:02d}" for d in range(1, 8)]   # 7-day window
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)


def token_flows(days):
    acc = {}
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists(): p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists(): continue
        for r in W._safe(p):
            w = r.get("trader")
            if not w: continue
            a = acc.get(w) or acc.setdefault(w, [0.0, 0.0, 0.0, 0.0])  # btok,stok,bsol,ssol
            tk = abs(r.get("tokens", 0.0)); sol = abs(r.get("sol", 0.0))
            if r.get("side") == "buy": a[0] += tk; a[2] += sol
            else: a[1] += tk; a[3] += sol
    return pd.DataFrame([dict(wallet=w, buy_tok=a[0], sell_tok=a[1], buy_sol=a[2], sell_sol=a[3])
                        for w, a in acc.items()])


print("classify + flows...", flush=True)
c = B.classify(B.wallet_features(DAYS))
f = token_flows(DAYS)
f["realized"] = f.sell_sol - f.buy_sol
f["roi"] = f.realized / f.buy_sol.clip(lower=1e-9)
f["tok_ratio"] = f.sell_tok / f.buy_tok.clip(lower=1.0)
m = c.merge(f, on="wallet", how="left")


def pattern(r):
    if r.tok_ratio >= 1.3 and r.realized > 2 and r.n_mints >= 5:
        return "INSIDER/rug (dumps free allocation)"
    if r.archetype == "spray_bot": return "spray-bot (buys the whole market)"
    if r.archetype == "sniper_bot": return "same-block sniper (sub-second)"
    if r.archetype == "follower_bot": return "follower (late momentum)"
    if r.archetype == "likely_bot": return "scalper-bot"
    return r.archetype


m["pattern"] = m.apply(pattern, axis=1)
m["w"] = m.wallet.str[:6] + ".." + m.wallet.str[-4:]

print(f"\n=== TOP 15 WALLETS BY REALIZED SOL (7 days) ===")
top = m.nlargest(15, "realized")[
    ["w", "pattern", "realized", "roi", "n_mints", "med_entry_lat_s", "tok_ratio", "buy_sol"]]
print(top.to_string(index=False,
    formatters={"realized": "{:,.0f}".format, "roi": "{:,.1f}".format,
                "med_entry_lat_s": "{:.2f}".format, "tok_ratio": "{:.1f}".format,
                "buy_sol": "{:.1f}".format}))

print(f"\n=== ARCHETYPE EXEMPLARS ===")
spray = m.nlargest(1, "n_mints").iloc[0]
print(f"  SPRAY monster : {spray.w} — {int(spray.n_mints):,} distinct tokens, "
      f"{int(spray.n_buys):,} buys, active {int(spray.active_hours)}h/{len(DAYS)*24}")
fast = m[(m.n_buys >= 50) & (m.med_entry_lat_s.notna())].nsmallest(1, "med_entry_lat_s").iloc[0]
print(f"  FASTEST sniper: {fast.w} — {fast.med_entry_lat_s*1000:.0f}ms median entry, "
      f"{int(fast.n_mints):,} tokens, size fixed {fast.modal_size_frac*100:.0f}%")
ins = m[m.pattern.str.startswith("INSIDER")].nlargest(1, "realized").iloc[0]
print(f"  BIGGEST insider: {ins.w} — extracted {ins.realized:,.0f} SOL, "
      f"sold {ins.tok_ratio:.1f}x more tokens than bought, {int(ins.n_mints):,} tokens")

print(f"\n=== PATTERN SHARE OF THE TOP-500 EARNERS ===")
t500 = m.nlargest(500, "realized")
print(t500.pattern.value_counts().to_string())
print(f"\n  insider share of top-500 extracted SOL: "
      f"{t500[t500.pattern.str.startswith('INSIDER')].realized.sum()/t500.realized.sum()*100:.0f}%")
