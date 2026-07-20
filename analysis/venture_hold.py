"""The one latency-TOLERANT test: a venture moonshot-HOLD basket on the fleet-convergence
trigger. Buy where >=2 coordinated clusters converge, hold for the long-horizon peak, don't
scalp. If the rare monsters pay for the many losers, this escapes the speed wall. Uses
moonshot_lib long-horizon peak/trough/final (incl post-grad AMM). NOTE: portfolio_sim fills
at the TP limit and ignores entry impact -> OPTIMISTIC upper bound (real exit craters the
spike). If even the upper bound is negative, the door is shut."""
import numpy as np, pandas as pd
import bot_lib as B, wallet_lib as W, moonshot_lib as M

DAYS = ["20260710", "20260711", "20260712"]

print("classify + fleets...", flush=True)
c = B.classify(B.wallet_features(DAYS))
omni = set(c[c.n_mints > 3000].wallet)
mset = set(c[(c.n_mints >= 50) & (~c.wallet.isin(omni))].wallet)
edges = B.cooccurrence_graph(DAYS, mset, early_secs=60, first_k=40, dt_secs=1.0)
br = edges.groupby("a").weight.sum().add(edges.groupby("b").weight.sum(), fill_value=0)
edges["ov"] = edges.apply(lambda r: r.weight / min(br.get(r.a, 1), br.get(r.b, 1)), axis=1)
strong = edges[(edges.weight >= 8) & (edges.ov > 0.15)]
fleets = [f for f in B.fleets(strong, min_weight=8) if len(f) >= 3]
wallet_fleet = {w: i for i, f in enumerate(fleets) for w in f}
print(f"fleets: {len(fleets)}", flush=True)

print("moonshot long-horizon (decide 60s, 6h peak window)...", flush=True)
md = M.load_range(DAYS, decide_secs=60, label_hours=6)
print(f"tokens with full window: {len(md):,}", flush=True)
md["n_fleets"] = md.early_buyers.apply(
    lambda bs: len({wallet_fleet[w] for w in bs if w in wallet_fleet}))
md["multi_fleet"] = md.n_fleets >= 2
print(f"multi-fleet-convergence tokens: {md.multi_fleet.sum():,}")

print(f"\n=== VENTURE MOONSHOT-HOLD BASKET (equal-weight, hold to TP or 6h timeout) ===")
print(f"{'basket':>14} {'TP':>5} {'mean/tok':>9} {'median':>8} {'win%':>6} {'best-hit%':>9}")
for name, sub in [("all launches", md), ("multi-fleet", md[md.multi_fleet])]:
    for tp in [5, 10, 25, 50]:
        pnl, reason = M.portfolio_sim(sub, take_profit=tp, stop_loss=None, fee=0.01)
        pnl = np.array(pnl)
        hit = np.mean([r == "take_profit" for r in reason]) * 100
        print(f"{name:>14} {tp:>4}x {pnl.mean()*100:>8.1f}% {np.median(pnl)*100:>7.1f}% "
              f"{(pnl>0).mean()*100:>5.0f} {hit:>8.2f}")
print(f"\nmean/tok > 0 => basket profitable at the OPTIMISTIC upper bound (before entry impact +")
print(f"priority fees + the sell-into-spike crater). If <=0 here, the moonshot-hold door is shut.")
