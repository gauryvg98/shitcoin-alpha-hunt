"""Wallet-level realized-PnL reconstruction — the 'successful bots' engine.

For every wallet, sum the SOL it spent buying and received selling, from the
per-trade stream (we have both sides). realized_pnl = sells - buys is the SOL it
actually extracted. This is the truest 'successful bot' measure (vs. the
pump-rate reputation we used before).

CAVEAT (important): net SOL flow ignores UNREALIZED holdings. A wallet still
holding winners shows negative flow but may be up; a dev dumping free tokens
shows huge positive flow with no skill. We filter to wallets that actually buy
(n_buys ≥ min, buy_sol ≥ min) so free-token dumpers don't score as geniuses.
For scalpers (buy+sell fast — exactly the bots we'd copy) realized flow is
accurate.

Aggregation is per-day, cached, then combined — memory-safe over months.
"""

import glob
import gzip
import json
import zlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def _safe(path):
    op = gzip.open if str(path).endswith(".gz") else open
    try:
        with op(path, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error):
        return


def aggregate_day(day, rebuild=False):
    """Per-wallet SOL flow for one day. Columns: wallet, buy_sol, sell_sol,
    n_buys, n_sells."""
    cache = DATA / f"cache_wallet-{day}.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    src = DATA / f"trades_stream-{day}.jsonl.gz"
    if not src.exists():
        src = DATA / f"trades_stream-{day}.jsonl"
    if not src.exists():
        return pd.DataFrame(columns=["wallet", "buy_sol", "sell_sol", "n_buys", "n_sells"])
    acc = {}
    for r in _safe(src):
        w = r.get("trader")
        if not w:
            continue
        a = acc.get(w)
        if a is None:
            a = acc[w] = [0.0, 0.0, 0, 0]   # buy_sol, sell_sol, n_buys, n_sells
        sol = abs(r.get("sol", 0.0))
        if r.get("side") == "buy":
            a[0] += sol; a[2] += 1
        else:
            a[1] += sol; a[3] += 1
    df = pd.DataFrame(
        [(w, *v) for w, v in acc.items()],
        columns=["wallet", "buy_sol", "sell_sol", "n_buys", "n_sells"],
    )
    if not df.empty:
        df.to_parquet(cache)
    print(f"  {day}: {len(df):,} wallets", flush=True)
    return df


def combine(days, rebuild=False):
    """Sum per-wallet flows across days -> one row per wallet with realized_pnl."""
    frames = [aggregate_day(d, rebuild) for d in days]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    g = (pd.concat(frames)
         .groupby("wallet", as_index=False)
         .agg(buy_sol=("buy_sol", "sum"), sell_sol=("sell_sol", "sum"),
              n_buys=("n_buys", "sum"), n_sells=("n_sells", "sum")))
    g["realized_pnl"] = g.sell_sol - g.buy_sol
    g["roi"] = g.realized_pnl / g.buy_sol.clip(lower=1e-9)
    return g


def _launch_t0(day):
    out = {}
    for suf in (".jsonl.gz", ".jsonl"):
        p = DATA / f"launches_all-{day}{suf}"
        if p.exists():
            for r in _safe(p):
                if r.get("mint"):
                    out[r["mint"]] = pd.Timestamp(r["ts"]).value
    return out


def trade_behavior(days, target):
    """Pure data analysis — reconstruct each target wallet's per-token trades:
    entry age (how fast after launch they buy) and hold time (buy->last sell).
    Only pump.fun activity is visible; a sell on another venue is invisible, so
    a missing sell (`round_trip=False`) may be a true hold OR an off-venue exit."""
    t0s = {}
    prev = (pd.Timestamp(days[0]) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    for d in [prev] + list(days):
        t0s.update(_launch_t0(d))
    nxt = (pd.Timestamp(days[-1]) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    rec = {}
    for d in list(days) + [nxt]:
        src = DATA / f"trades_stream-{d}.jsonl.gz"
        if not src.exists():
            src = DATA / f"trades_stream-{d}.jsonl"
        if not src.exists():
            continue
        for r in _safe(src):
            w = r.get("trader")
            if w not in target:
                continue
            m = r.get("mint")
            ts = pd.Timestamp(r["ts"]).value
            a = rec.get((w, m))
            if a is None:
                a = rec[(w, m)] = [None, None, 0, 0, 0.0, 0.0]  # fbuy, lsell, nb, ns, buysol, sellsol
            if r.get("side") == "buy":
                if a[0] is None:
                    a[0] = ts
                a[2] += 1; a[4] += abs(r.get("sol", 0.0))
            else:
                a[1] = ts; a[3] += 1; a[5] += abs(r.get("sol", 0.0))
    rows = []
    for (w, m), a in rec.items():
        if a[0] is None:      # sells only (no buy seen) — skip, ambiguous
            continue
        t0 = t0s.get(m)
        rows.append(dict(
            wallet=w, mint=m,
            entry_age_s=((a[0] - t0) / 1e9) if t0 else None,
            hold_s=((a[1] - a[0]) / 1e9) if a[1] else None,
            round_trip=a[1] is not None, n_buys=a[2], n_sells=a[3],
            buy_sol=a[4], sell_sol=a[5]))
    return pd.DataFrame(rows)


def expand_days(spec):
    allc = sorted(Path(p).name.split("-")[-1].split(".")[0]
                  for p in glob.glob(str(DATA / "trades_stream-*.jsonl*")))
    out = []
    for s in spec:
        if ".." in s:
            a, b = s.split(".."); out += [d for d in allc if a <= d <= b]
        else:
            out.append(s)
    return sorted(set(out))


# ── refined "copyable picker" filter ─────────────────────────────────────

def refine_pickers(train, min_buy_sol=3.0, roi_lo=0.2, roi_hi=50.0,
                   min_buys=20, max_buys=3000, min_sell_frac=0.5):
    """From the train wallet table, keep only wallets that look like *copyable
    traders* (not insiders, not spray-bots):
      - buy_sol ≥ min_buy_sol    : deploys real capital
      - realized_pnl > 0         : actually profitable
      - roi_lo ≤ roi ≤ roi_hi    : excludes the 164,000× free-token insiders AND
                                   the ~0 ROI churn-bots
      - min_buys ≤ n_buys ≤ max_buys : active, but not a spray-everything sniper
      - sell_sol ≥ frac·buy_sol  : actually round-trips (realizes), not a dumper
    Returns (set of wallets, filtered DataFrame)."""
    d = train
    m = ((d.buy_sol >= min_buy_sol) & (d.realized_pnl > 0)
         & (d.roi >= roi_lo) & (d.roi <= roi_hi)
         & (d.n_buys >= min_buys) & (d.n_buys <= max_buys)
         & (d.sell_sol >= min_sell_frac * d.buy_sol))
    sub = d[m].copy()
    return set(sub.wallet), sub


# ── copy-trade simulation ────────────────────────────────────────────────

def _launch_t0(day):
    out = {}
    for suf in (".jsonl.gz", ".jsonl"):
        p = DATA / f"launches_all-{day}{suf}"
        if p.exists():
            for r in _safe(p):
                m = r.get("mint")
                if m:
                    out[m] = pd.Timestamp(r["ts"]).value
    return out


def copy_trade_day(day, smart, latency_secs=2, hold_secs=15 * 60,
                   early_secs=120, path_cap=400):
    """Stream one day. For each token, find the FIRST time a `smart` wallet buys
    it within `early_secs` of launch, then enter `latency_secs` LATER (at the
    price their buy — and the copiers behind them — pushed the curve to), and
    capture the post-entry price path. Returns per-triggered-token entry state +
    path, ready for the fill sim. This is the honest 'we follow them, a beat
    behind' model."""
    t0s = _launch_t0(day)
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    lat = latency_secs * 1_000_000_000
    early = early_secs * 1_000_000_000
    hold = hold_secs * 1_000_000_000
    acc = {}
    for src in (DATA / f"trades_stream-{day}.jsonl.gz", DATA / f"trades_stream-{nxt}.jsonl.gz"):
        if not src.exists():
            continue
        for r in _safe(src):
            m = r.get("mint")
            t0 = t0s.get(m)
            if t0 is None:
                continue
            ts = pd.Timestamp(r["ts"]).value
            a = acc.get(m)
            if a is None:
                a = acc[m] = dict(state="watch", trig_ts=None, entry=None, path=[])
            if a["state"] == "watch":
                if (r.get("side") == "buy" and r.get("trader") in smart
                        and 0 <= ts - t0 <= early):
                    a["state"] = "armed"; a["trig_ts"] = ts
                    # fallback entry = their own buy's resulting state
                    a["entry"] = (r["price"], r["vsol"], r["vtokens"], ts)
            elif a["state"] == "armed":
                if ts >= a["trig_ts"] + lat:      # first print past our latency
                    a["entry"] = (r["price"], r["vsol"], r["vtokens"], ts)
                    a["state"] = "in"
            elif a["state"] == "in":
                et = a["entry"][3]
                if ts <= et + hold and len(a["path"]) < path_cap:
                    a["path"].append((r["price"], r["vsol"], r["vtokens"]))
    rows = []
    for m, a in acc.items():
        if a["entry"] is None or a["state"] == "watch":
            continue
        price, vsol, vtokens, _ = a["entry"]
        rows.append(dict(mint=m, entry_price=price, vsol_enter=vsol,
                         vtokens_enter=vtokens,
                         path_price=[p for p, _, _ in a["path"]],
                         path_vsol=[v for _, v, _ in a["path"]],
                         path_vtokens=[t for _, _, t in a["path"]]))
    print(f"  {day}: {len(rows):,} tokens with a smart-picker early buy", flush=True)
    return pd.DataFrame(rows)


def copy_trade_day_full(day, smart, hold_secs=15 * 60, early_secs=120, path_cap=400):
    """Like copy_trade_day but anchors the captured path at the picker's BUY
    (the trigger) and stores each print's age-from-trigger. This lets us pick
    the entry at ANY latency afterwards from one stream — for a latency sweep."""
    t0s = _launch_t0(day)
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    early = early_secs * 1_000_000_000
    hold = hold_secs * 1_000_000_000
    acc = {}
    for src in (DATA / f"trades_stream-{day}.jsonl.gz", DATA / f"trades_stream-{nxt}.jsonl.gz"):
        if not src.exists():
            continue
        for r in _safe(src):
            m = r.get("mint")
            t0 = t0s.get(m)
            if t0 is None:
                continue
            ts = pd.Timestamp(r["ts"]).value
            a = acc.get(m)
            if a is None:
                a = acc[m] = dict(trig=None, age=[], price=[], vsol=[], vtokens=[])
            if a["trig"] is None:
                if (r.get("side") == "buy" and r.get("trader") in smart
                        and 0 <= ts - t0 <= early):
                    a["trig"] = ts
                    a["age"].append(0.0); a["price"].append(r["price"])
                    a["vsol"].append(r["vsol"]); a["vtokens"].append(r["vtokens"])
            else:
                if ts <= a["trig"] + hold and len(a["age"]) < path_cap:
                    a["age"].append((ts - a["trig"]) / 1e9); a["price"].append(r["price"])
                    a["vsol"].append(r["vsol"]); a["vtokens"].append(r["vtokens"])
    rows = [dict(mint=m, age=a["age"], price=a["price"], vsol=a["vsol"], vtokens=a["vtokens"])
            for m, a in acc.items() if a["trig"] is not None]
    print(f"  {day}: {len(rows):,} trigger events", flush=True)
    return pd.DataFrame(rows)


def sim_at_latency(full, latency_secs, buy_sol=0.5, take_profit=1.5, stop_loss=None, fee=0.01):
    """Pick the entry at `latency_secs` after the picker's buy, from the
    trigger-anchored path, then run the fill sim. Fast — no re-streaming."""
    import features as F
    pnl, reason = [], []
    for row in full.itertuples():
        ages = row.age
        ei = next((i for i, ag in enumerate(ages) if ag >= latency_secs), None)
        if ei is None:                      # token died before our entry
            pnl.append(-100.0 * fee); reason.append("no_entry"); continue
        path = [{"price": row.price[i], "vsol": row.vsol[i], "vtokens": row.vtokens[i]}
                for i in range(ei + 1, len(ages))]
        sim = F.simulate_trade(path, p_enter=row.price[ei], vsol_enter=row.vsol[ei],
                               vtokens_enter=row.vtokens[ei], buy_sol=buy_sol,
                               take_profit=take_profit, stop_loss=stop_loss, fee=fee)
        pnl.append(sim["pnl_pct"]); reason.append(sim["exit_reason"])
    return pd.Series(pnl), pd.Series(reason)


def simulate_copy(df, buy_sol=0.5, take_profit=1.5, stop_loss=None,
                  fee=0.01, pump=1.5):
    """Run the bonding-curve fill sim over copy-trade entries/paths."""
    import features as F
    pnl, reason, futm, impact = [], [], [], []
    for row in df.itertuples():
        path = [{"price": p, "vsol": v, "vtokens": t}
                for p, v, t in zip(row.path_price, row.path_vsol, row.path_vtokens)]
        sim = F.simulate_trade(path, p_enter=row.entry_price, vsol_enter=row.vsol_enter,
                               vtokens_enter=row.vtokens_enter, buy_sol=buy_sol,
                               take_profit=take_profit, stop_loss=stop_loss, fee=fee)
        pnl.append(sim["pnl_pct"]); reason.append(sim["exit_reason"])
        futm.append(sim["fut_max"]); impact.append(sim["entry_impact_pct"])
    out = df.copy()
    out["pnl_pct"] = pnl; out["exit_reason"] = reason
    out["fut_max"] = futm; out["entry_impact_pct"] = impact
    return out
