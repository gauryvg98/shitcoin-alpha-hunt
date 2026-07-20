"""Configurable pump.fun strategy backtest engine (used by strategy_lab.ipynb).

Split into an expensive step and a cheap step so the notebook is interactive:

  build_paths(day, enter_secs)  — streams one day of trades ONCE, extracts
      order-flow features at <= enter_secs, the entry curve state, the first-30s
      buyers (for smart-money), the label, and the POST-DECISION PRICE PATH (up
      to MAX_HOLD, capped). Cached per (day, enter_secs) as parquet. This is the
      slow part; it only re-runs when enter_secs changes.

  resimulate(df, cfg)           — runs the bonding-curve fill sim over the cached
      paths at ANY size / take-profit / stop-loss / hold. Sub-second. This is
      what you sweep.

Leak-free throughout: features use only trades <= enter_secs; labels/paths use
only trades after; smart-money reputation is frozen from the train window.
"""

import glob
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import features as F

DATA = Path(__file__).resolve().parent.parent / "data"
MAX_HOLD_S = 30 * 60      # cache post-decision path up to 30 min
PATH_CAP = 400            # max prints stored per launch (bounds memory/disk)
EARLY_CAP = 200
ORDER_FLOW = F.FEATURES
SMART = ["smart_hits", "smart_best_rate"]


def _safe(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    try:
        with op(path, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error):
        return


def _launches(day):
    out = {}
    for suf in (".jsonl.gz", ".jsonl"):
        p = DATA / f"launches_all-{day}{suf}"
        if p.exists():
            for r in _safe(p):
                m, v, vt = r.get("mint"), r.get("vsol"), r.get("vtokens")
                if m and v and vt:
                    out[m] = (pd.Timestamp(r["ts"]).value, v, vt, r.get("dev_buy_sol") or 0.0)
    return out


def build_paths(day, enter_secs, rebuild=False):
    """Per-launch features + entry state + post-decision path, cached."""
    cache = DATA / f"cache_paths-{day}-e{enter_secs}.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    launches = _launches(day)
    if not launches:
        return pd.DataFrame()
    E = enter_secs * 1_000_000_000
    HMAX = (enter_secs + MAX_HOLD_S) * 1_000_000_000
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    acc, max_ts = {}, 0
    for src in (DATA / f"trades_stream-{day}.jsonl.gz", DATA / f"trades_stream-{nxt}.jsonl.gz"):
        if not src.exists():
            continue
        for r in _safe(src):
            m = r.get("mint"); info = launches.get(m)
            if info is None:
                continue
            t0 = info[0]; ts = pd.Timestamp(r["ts"]).value
            if ts > max_ts:
                max_ts = ts
            age = ts - t0
            if age < 0:
                continue
            a = acc.get(m)
            if a is None:
                a = acc[m] = dict(n=0, nb=0, bv=0.0, sv=0.0, sabs=0.0, mx=0.0, lg=0,
                                  early=0, recent=0, lpt=-1, lpv=0.0, lpp=0.0,
                                  b30=set(), pa=[], pp=[], pv=[], pt=[])
            if age <= E:
                d = r["delta_sol"]; sz = abs(d)
                a["n"] += 1
                if d > 0:
                    a["nb"] += 1; a["bv"] += d
                else:
                    a["sv"] += -d
                a["sabs"] += sz
                a["mx"] = max(a["mx"], sz)
                if sz >= 0.5:
                    a["lg"] += 1
                if age <= E / 2:
                    a["early"] += 1
                else:
                    a["recent"] += 1
                if ts > a["lpt"]:
                    a["lpt"] = ts; a["lpv"] = r["vsol"]; a["lpp"] = r["price"]
                if r["side"] == "buy" and age <= 30_000_000_000 and len(a["b30"]) < EARLY_CAP:
                    a["b30"].add(r["trader"])
            elif age <= HMAX and len(a["pa"]) < PATH_CAP:
                a["pa"].append(age / 1e9); a["pp"].append(r["price"])
                a["pv"].append(r["vsol"]); a["pt"].append(r["vtokens"])

    cutoff = max_ts - HMAX
    rows = []
    for m, (t0, vsol0, vtokens0, dev_buy) in launches.items():
        if t0 > cutoff:
            continue
        a = acc.get(m)
        p0 = vsol0 / vtokens0
        if a is None:
            f = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0, sell_vol=0.0,
                     vol_imbalance=0.0, mean_size=0.0, max_size=0.0, large_frac=0.0,
                     accel=0.0, m2=1.0, dev_buy=dev_buy)
            f.update(vsol_enter=vsol0, vtokens_enter=vtokens0, p_enter=p0,
                     path_age=[], path_price=[], path_vsol=[], path_vtokens=[], b30=[])
        else:
            n = a["n"]; bv, sv = a["bv"], a["sv"]
            f = dict(
                n_trades=n, buy_ratio=a["nb"] / n if n else 0.0, net_inflow=bv - sv,
                buy_vol=bv, sell_vol=sv,
                vol_imbalance=(bv - sv) / (bv + sv) if (bv + sv) > 0 else 0.0,
                mean_size=a["sabs"] / n if n else 0.0, max_size=a["mx"],
                large_frac=a["lg"] / n if n else 0.0, accel=a["recent"] - a["early"],
                m2=a["lpv"] / vsol0 if a["lpv"] else 1.0, dev_buy=dev_buy,
                vsol_enter=a["lpv"] if a["lpv"] else vsol0,
                vtokens_enter=(a["lpv"] / a["lpp"]) if a["lpp"] else vtokens0,
                p_enter=a["lpp"] if a["lpp"] else p0,
                path_age=a["pa"], path_price=a["pp"], path_vsol=a["pv"], path_vtokens=a["pt"],
                b30=list(a["b30"]),
            )
        f.update(mint=m, t0=t0)
        rows.append(f)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache)
    return df


def resimulate(df, buy_sol=0.5, take_profit=1.5, stop_loss=0.5, hold_secs=15 * 60,
               fee=0.01, pump=1.5):
    """Fast: run curve-fill sim over cached paths at the given config."""
    pnl, reason, futm, impact, label = [], [], [], [], []
    for row in df.itertuples():
        ages = np.asarray(row.path_age, dtype=float)
        keep = ages <= hold_secs
        path = [{"price": p, "vsol": v, "vtokens": t}
                for p, v, t, k in zip(row.path_price, row.path_vsol, row.path_vtokens, keep) if k]
        sim = F.simulate_trade(path, p_enter=row.p_enter, vsol_enter=row.vsol_enter,
                               vtokens_enter=row.vtokens_enter, buy_sol=buy_sol,
                               take_profit=take_profit, stop_loss=stop_loss, fee=fee)
        pnl.append(sim["pnl_pct"]); reason.append(sim["exit_reason"])
        futm.append(sim["fut_max"]); impact.append(sim["entry_impact_pct"])
        label.append(int(sim["fut_max"] >= pump))
    out = df.copy()
    out["pnl_pct"] = pnl; out["exit_reason"] = reason; out["fut_max"] = futm
    out["entry_impact_pct"] = impact; out["label"] = label
    return out


def freeze_reputation(train, min_count=8, min_rate=0.12, max_share=0.05):
    n = len(train); ec, pc = {}, {}
    for buyers, lab in zip(train.b30, train.label):
        for w in buyers:
            ec[w] = ec.get(w, 0) + 1; pc[w] = pc.get(w, 0) + lab
    return {w: pc[w] / c for w, c in ec.items()
            if min_count <= c <= max_share * n and pc[w] / c >= min_rate}


def add_smart(df, rep):
    hits = [sum(1 for w in b if w in rep) for b in df.b30]
    best = [max([rep[w] for w in b if w in rep], default=0.0) for b in df.b30]
    out = df.copy(); out["smart_hits"] = hits; out["smart_best_rate"] = best
    return out


def expand_days(spec):
    allc = sorted(Path(p).name.split("-")[-1].split(".")[0]
                  for p in glob.glob(str(DATA / "launches_all-*.jsonl*")))
    out = []
    for s in spec:
        if ".." in s:
            a, b = s.split(".."); out += [d for d in allc if a <= d <= b]
        else:
            out.append(s)
    return sorted(set(out))


def load_range(days, enter_secs, rebuild=False):
    fr = [build_paths(d, enter_secs, rebuild) for d in days]
    fr = [f for f in fr if not f.empty]
    return pd.concat(fr).sort_values("t0") if fr else pd.DataFrame()


def run(cfg):
    """End-to-end: build (cached) → resimulate → train → holdout sweep.
    Returns (train_df, test_df, sweep_df, model)."""
    train_days = expand_days(cfg["train"]); test_days = expand_days(cfg["test"])
    tr = load_range(train_days, cfg["enter_secs"], cfg.get("rebuild", False))
    te = load_range(test_days, cfg["enter_secs"], cfg.get("rebuild", False))

    sim_kw = dict(buy_sol=cfg["buy_sol"], take_profit=cfg["take_profit"],
                  stop_loss=cfg["stop_loss"], hold_secs=cfg["hold_secs"],
                  fee=cfg["fee"], pump=cfg["pump"])
    tr = resimulate(tr, **sim_kw); te = resimulate(te, **sim_kw)

    feats = list(ORDER_FLOW)
    if cfg.get("use_smart"):
        rep = freeze_reputation(tr)
        tr = add_smart(tr, rep); te = add_smart(te, rep)
        feats += SMART

    m = GradientBoostingClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"])
    m.fit(tr[feats].fillna(0), tr.label)
    te = te.copy(); te["score"] = m.predict_proba(te[feats].fillna(0))[:, 1]

    base = te.pnl_pct.mean()
    rows = []
    for q in cfg["thresholds"]:
        pick = te[te.score >= np.quantile(te.score, q)]
        if len(pick) < 10:
            continue
        rows.append(dict(top_pct=round((1 - q) * 100, 1), n=len(pick),
                         hit=round((pick.fut_max >= cfg["pump"]).mean(), 3),
                         pnl=round(pick.pnl_pct.mean(), 2),
                         vs_base=round(pick.pnl_pct.mean() - base, 2),
                         med_impact=round(pick.entry_impact_pct.median(), 2)))
    sweep = pd.DataFrame(rows)
    sweep.attrs["baseline"] = base
    sweep.attrs["features"] = feats
    sweep.attrs["model"] = m
    return tr, te, sweep, m


def sweep_entry_times(base_cfg, entry_grid):
    """Model entry time as a hyperparameter: run the full pipeline at each
    enter_secs and return the PnL-vs-entry-time curve. The first pass at each
    entry time rebuilds its path cache (slow); reruns are fast.

    Returns a DataFrame: one row per entry time with the baseline and the best
    pick-slice PnL. PnL/trade is the common currency across entry times (the
    label changes with entry price, so AUC is not comparable, but SOL made is)."""
    rows = []
    for e in entry_grid:
        cfg = {**base_cfg, "enter_secs": e}
        _, _, sw, _ = run(cfg)
        if sw.empty:
            continue
        best = sw.loc[sw.pnl.idxmax()]
        rows.append(dict(
            enter_secs=e, baseline=round(sw.attrs["baseline"], 2),
            best_slice=f"top {best.top_pct}%", best_pnl=best.pnl,
            vs_base=best.vs_base, hit=best.hit, med_impact=best.med_impact,
        ))
        print(f"  enter {e:>3}s: baseline {sw.attrs['baseline']:+.2f}%  "
              f"best pick {best.pnl:+.2f}% ({best.top_pct}% slice, vs base {best.vs_base:+.2f})",
              flush=True)
    return pd.DataFrame(rows)
