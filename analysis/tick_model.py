"""Order-flow model: can tick-level features at T+120s predict a pump afterward?

The hypothesis this tests: in an attention-driven market, order flow (who is
buying, how aggressively, accelerating or fading) is the most direct proxy for
real demand we can measure at our latency. If a detectable edge exists, it
should live here.

Pipeline
  1. Features known at DECISION time (T=120s after launch) from the tick stream:
     order-flow counts/volumes/imbalance, trade-size shape, acceleration, price.
     Plus dev_buy (known at t=0). NO information from after T leaks into features.
  2. Label: did price make a tradeable move (>=1.5x) in (T, T+15min]?
  3. Time-split: train on the earlier launches, test on the untouched later ones.
     Trading data punishes shuffle-splits — the future must never train the past.
  4. Models: gradient boosting + logistic baseline. Report holdout AUC.
  5. THE VERDICT metric: paper PnL of trading the model's positive calls on the
     TEST set, with pessimistic fills (5% entry slippage, 1% fee each way).
  6. Feature importances — what the model actually leaned on.

Run: analysis/.venv/bin/python analysis/tick_model.py
"""

import glob
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import features as F

DATA = Path(__file__).resolve().parent.parent / "data"
T_DECIDE = F.T_DECIDE
HORIZON = F.HORIZON
PUMP = F.PUMP
FEE, SLIP = F.FEE, F.FLAT_SLIP


def read_lines(path):
    op = gzip.open if str(path).endswith(".gz") else open
    try:
        with op(path, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass
    except (EOFError, OSError, zlib.error):
        # A .gz still being appended to (backfill in progress) can end in a
        # truncated/corrupt member; keep what parsed and move on.
        return


def load(pattern):
    return pd.DataFrame(r for p in sorted(glob.glob(str(DATA / pattern))) for r in read_lines(p))


def day_of(path):
    """YYYYMMDD from a data file name like trades_stream-20260709.jsonl.gz."""
    stem = Path(path).name
    return stem.split("-")[-1].split(".")[0]


def build_dataset():
    """Feature/label rows for every fully-covered launch, across all days.

    Completed days are immutable, so their feature rows are cached as parquet
    (data/cache_features-YYYYMMDD.parquet) — a retrain reparses only today's
    growing files instead of the entire backfill."""
    today = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d")
    days = sorted({day_of(p) for p in glob.glob(str(DATA / "launches_all-*.jsonl*"))})
    frames = []
    for day in days:
        cache = DATA / f"cache_features-{day}.parquet"
        if day < today and cache.exists():
            cached = pd.read_parquet(cache)
            # Rebuild when fill math changes (SIM_VERSION) or PnL cols missing.
            if (
                "pnl_pct" in cached.columns
                and "exit_reason" in cached.columns
                and cached.attrs.get("sim_version") == F.SIM_VERSION
            ):
                frames.append(cached)
                continue
            # attrs don't always survive parquet — also check a column tag
            if (
                "sim_version" in cached.columns
                and cached["sim_version"].iloc[0] == F.SIM_VERSION
                and "pnl_pct" in cached.columns
            ):
                frames.append(cached)
                continue
        df = build_day(day)
        if df.empty:
            continue
        if day < today:
            df.to_parquet(cache)
        frames.append(df)
    if not frames:
        raise SystemExit("no tick data yet")
    return pd.concat(frames).sort_values("t0")


def build_day(day):
    """Rows for launches whose launch record is in `day`'s file. Trades are
    loaded from `day` and the following day, since a watch window started
    late in the day resolves after midnight."""
    launches = load(f"launches_all-{day}.jsonl*").drop_duplicates("mint")
    if launches.empty:
        return pd.DataFrame()
    launches["ts"] = pd.to_datetime(launches.ts, utc=True, format="ISO8601")
    next_day = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    ticks = load(f"trades_stream-{day}.jsonl*")
    tick_next = load(f"trades_stream-{next_day}.jsonl*")
    if not tick_next.empty:
        ticks = pd.concat([ticks, tick_next])
    if ticks.empty:
        return pd.DataFrame()
    ticks["ts"] = pd.to_datetime(ticks.ts, utc=True, format="ISO8601")
    ticks["price"] = ticks.vsol / ticks.vtokens

    tick_start = ticks.ts.min()
    tick_end = ticks.ts.max()
    # Only launches with full tick coverage AND a complete post-decision window.
    covered = launches[
        (launches.ts >= tick_start)
        & (launches.ts <= tick_end - pd.Timedelta(seconds=T_DECIDE + HORIZON))
    ].copy()

    by_mint = {m: g.sort_values("ts") for m, g in ticks.groupby("mint")}
    rows = []
    for lc in covered.itertuples():
        t0 = lc.ts
        p0 = lc.vsol / lc.vtokens
        g = by_mint.get(lc.mint)
        if g is None:
            pre = post = g  # no trades at all
            age = None
        else:
            age = (g.ts - t0).dt.total_seconds()
        # --- features strictly at/under T_DECIDE ---
        if g is None:
            f = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0,
                     sell_vol=0.0, vol_imbalance=0.0, mean_size=0.0, max_size=0.0,
                     large_frac=0.0, accel=0.0, m2=1.0, p_enter=p0,
                     vsol_enter=float(lc.vsol), vtokens_enter=float(lc.vtokens))
        else:
            pre = g[age <= T_DECIDE]
            if pre.empty:
                f = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0,
                         sell_vol=0.0, vol_imbalance=0.0, mean_size=0.0, max_size=0.0,
                         large_frac=0.0, accel=0.0, m2=1.0, p_enter=p0,
                         vsol_enter=float(lc.vsol), vtokens_enter=float(lc.vtokens))
            else:
                d = pre.delta_sol
                buys, sells = d[d > 0], d[d < 0]
                bv, sv = buys.sum(), -sells.sum()
                age_pre = age[age <= T_DECIDE]
                early = (age_pre <= 60).sum()
                recent = ((age_pre > 60) & (age_pre <= T_DECIDE)).sum()
                f = dict(
                    n_trades=len(pre),
                    buy_ratio=len(buys) / len(pre),
                    net_inflow=d.sum(),
                    buy_vol=bv,
                    sell_vol=sv,
                    vol_imbalance=(bv - sv) / (bv + sv) if (bv + sv) > 0 else 0.0,
                    mean_size=d.abs().mean(),
                    max_size=d.abs().max(),
                    large_frac=(d.abs() >= 0.5).mean(),   # whale-trade proxy
                    accel=recent - early,                  # building vs fading
                    m2=pre.vsol.iloc[-1] / lc.vsol,
                    p_enter=pre.price.iloc[-1],
                    vsol_enter=float(pre.vsol.iloc[-1]),
                    vtokens_enter=float(pre.vtokens.iloc[-1]),
                )
        f.setdefault("vsol_enter", None)
        f.setdefault("vtokens_enter", None)
        # --- label + path-aware PnL strictly after T_DECIDE ---
        if g is None:
            post = None
        else:
            post = g[(age > T_DECIDE) & (age <= T_DECIDE + HORIZON)]
            if post is not None and post.empty:
                post = None
        sim = F.simulate_trade(
            post,
            p_enter=f["p_enter"],
            vsol_enter=f.get("vsol_enter"),
            vtokens_enter=f.get("vtokens_enter"),
        )
        f["mint"] = lc.mint
        f["t0"] = t0
        f["dev_buy"] = lc.dev_buy_sol or 0.0
        f["fut_max"] = sim["fut_max"]
        f["label"] = int(sim["fut_max"] >= PUMP)
        f["pnl_pct"] = sim["pnl_pct"]
        f["exit_reason"] = sim["exit_reason"]
        f["entry_impact_pct"] = sim["entry_impact_pct"]
        f["sim_version"] = F.SIM_VERSION
        rows.append(f)
    return pd.DataFrame(rows)


FEATURES = F.FEATURES


def paper_pnl(df):
    """Path-simulated PnL (TP / SL / timeout) computed at dataset build time."""
    return df.pnl_pct


def main():
    df = build_dataset()
    n, pos = len(df), int(df.label.sum())
    print(f"dataset: {n} tokens | {pos} pumps ({pos/n:.1%}) | "
          f"tick window {df.t0.min():%H:%M}–{df.t0.max():%H:%M} UTC\n")
    if pos < 8 or n < 40:
        print("⚠️  SAMPLE FAR TOO SMALL FOR AN ALPHA VERDICT.")
        print("    This run verifies the pipeline only. Trustworthy results need")
        print("    days of tick data (target: >=300 pumps). Numbers below are noise.\n")

    split = df.t0.quantile(0.6)
    tr, te = df[df.t0 <= split], df[df.t0 > split]
    Xtr, ytr = tr[FEATURES].fillna(0), tr.label
    Xte, yte = te[FEATURES].fillna(0), te.label
    print(f"train {len(tr)} ({ytr.sum()} pumps) | test {len(te)} ({yte.sum()} pumps)\n")

    if ytr.sum() < 2 or yte.sum() < 1:
        print("not enough positive examples in a split to train/eval yet — "
              "let the tick feed run and rerun.")
        df.to_csv(DATA / "tick_features.csv", index=False)
        return

    scaler = StandardScaler().fit(Xtr)
    models = {
        "logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "grad_boost": GradientBoostingClassifier(n_estimators=100, max_depth=3),
    }
    for name, m in models.items():
        Xt = scaler.transform(Xtr) if name == "logistic" else Xtr
        Xv = scaler.transform(Xte) if name == "logistic" else Xte
        m.fit(Xt, ytr)
        proba = m.predict_proba(Xv)[:, 1]
        auc = roc_auc_score(yte, proba) if yte.nunique() > 1 else float("nan")
        # Strategy: trade the top-scored quintile of the holdout.
        thr = np.quantile(proba, 0.8)
        picks = te[proba >= thr]
        base = paper_pnl(te).mean()
        pnl = paper_pnl(picks).mean() if len(picks) else float("nan")
        print(f"{name:11s} AUC={auc:.3f} | model picks n={len(picks):3d} "
              f"avg_pnl={pnl:+.1f}%/trade  vs  baseline(all) {base:+.1f}%")

    gb = models["grad_boost"]
    imp = pd.Series(gb.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\ntop features (grad_boost):")
    print(imp.head(8).round(3).to_string())

    df.to_csv(DATA / "tick_features.csv", index=False)
    print(f"\nwrote {DATA/'tick_features.csv'} ({n} rows) — reusable for the notebook")


if __name__ == "__main__":
    main()
