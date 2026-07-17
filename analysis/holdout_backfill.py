"""Batch time-split holdout on the backfilled week — the honest verdict.

Isolated from the live run: reads only stable backfilled .gz days, writes only
holdout_features.csv + holdout_report.txt, and NEVER touches model_latest.joblib
or live_predictions.jsonl. Streams each day one trade at a time (constant
memory) and accumulates per-mint order-flow features incrementally — never
holds a whole day of trades in RAM.

Method:
  - features at T+120s per launch, identical definitions to the live model
    (imported from features.py) so this holdout matches what's deployed
  - label: >=1.5x move in (T, T+15m], measured from the price at T
  - train on the earlier days, TEST on strictly-later days (a real time gap)
  - verdict = pessimistic-fill PnL of the model's picks on the TEST days vs
    baseline, plus AUC and feature importance

Run: analysis/.venv/bin/python analysis/holdout_backfill.py \
        --train 20260709 20260710 20260711 20260712 --test 20260713
"""

import argparse
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import FEATURES, FEE, HORIZON, PUMP, T_DECIDE
from features import FLAT_SLIP as SLIP

DATA = Path(__file__).resolve().parent.parent / "data"
FEATS_CSV = DATA / "holdout_features.csv"
REPORT = DATA / "holdout_report.txt"


def safe_lines(path: Path):
    """Yield JSON lines, tolerating streaming-gzip files the still-running
    backfill left without a clean end-marker: read every valid line, then stop
    at the truncation instead of crashing. Reports how much was lost."""
    op = gzip.open if path.suffix == ".gz" else open
    n, truncated = 0, False
    try:
        with op(path, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                    n += 1
                except json.JSONDecodeError:
                    continue
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error):
        truncated = True
    if truncated:
        print(f"    ⚠️ {path.name}: read {n:,} rows then hit truncation (backfill still finalizing)")


def launches_for_day(day: str) -> dict:
    """mint -> (t0, vsol0, p0, dev_buy) for that day's launches."""
    out = {}
    for suffix in (".jsonl.gz", ".jsonl"):
        p = DATA / f"launches_all-{day}{suffix}"
        if not p.exists():
            continue
        for r in safe_lines(p):
            m, v, vt = r.get("mint"), r.get("vsol"), r.get("vtokens")
            if not m or not v or not vt:
                continue
            out[m] = (pd.Timestamp(r["ts"]).value, v, v / vt, r.get("dev_buy_sol") or 0.0)
    return out


def extract_day(day: str) -> list:
    """Stream one day's trades, accumulate per-mint features incrementally."""
    launches = launches_for_day(day)
    if not launches:
        return []
    T_NS = T_DECIDE * 1_000_000_000
    H_NS = (T_DECIDE + HORIZON) * 1_000_000_000
    acc = {}   # mint -> stats dict
    max_ts = 0

    trade_path = DATA / f"trades_stream-{day}.jsonl.gz"
    if not trade_path.exists():
        return []
    for r in safe_lines(trade_path):
        m = r.get("mint")
        info = launches.get(m)
        if info is None:
            continue
        t0 = info[0]
        ts = pd.Timestamp(r["ts"]).value
        if ts > max_ts:
            max_ts = ts
        age = ts - t0
        if age < 0:
            continue
        a = acc.get(m)
        if a is None:
            a = acc[m] = dict(n=0, nb=0, bv=0.0, sv=0.0, sabs=0.0, mx=0.0,
                              lg=0, early=0, recent=0, lpt=-1, lpv=0.0, lpp=0.0, pmax=0.0)
        if age <= T_NS:
            d = r["delta_sol"]
            sz = abs(d)
            a["n"] += 1
            if d > 0:
                a["nb"] += 1; a["bv"] += d
            else:
                a["sv"] += -d
            a["sabs"] += sz
            if sz > a["mx"]:
                a["mx"] = sz
            if sz >= 0.5:
                a["lg"] += 1
            if age <= 60_000_000_000:
                a["early"] += 1
            else:
                a["recent"] += 1
            if ts > a["lpt"]:
                a["lpt"] = ts; a["lpv"] = r["vsol"]; a["lpp"] = r["price"]
        elif age <= H_NS:
            if r["price"] > a["pmax"]:
                a["pmax"] = r["price"]

    cutoff = max_ts - H_NS  # only launches with a complete post-window
    rows = []
    for m, (t0, vsol0, p0, dev_buy) in launches.items():
        if t0 > cutoff:
            continue
        a = acc.get(m)
        if a is None:  # launched, zero trades in window
            feat = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0,
                        sell_vol=0.0, vol_imbalance=0.0, mean_size=0.0, max_size=0.0,
                        large_frac=0.0, accel=0.0, m2=1.0, dev_buy=dev_buy)
            fut_max = 1.0
        else:
            n = a["n"]
            bv, sv = a["bv"], a["sv"]
            p_enter = a["lpp"] if a["lpt"] > 0 else p0
            feat = dict(
                n_trades=n,
                buy_ratio=a["nb"] / n if n else 0.0,
                net_inflow=bv - sv,
                buy_vol=bv, sell_vol=sv,
                vol_imbalance=(bv - sv) / (bv + sv) if (bv + sv) > 0 else 0.0,
                mean_size=a["sabs"] / n if n else 0.0,
                max_size=a["mx"],
                large_frac=a["lg"] / n if n else 0.0,
                accel=a["recent"] - a["early"],
                m2=a["lpv"] / vsol0 if a["lpv"] else 1.0,
                dev_buy=dev_buy,
            )
            fut_max = a["pmax"] / p_enter if a["pmax"] > 0 else 1.0
        feat.update(mint=m, day=day, t0=t0, fut_max=fut_max, label=int(fut_max >= PUMP))
        rows.append(feat)
    print(f"  {day}: {len(launches):,} launches -> {len(rows):,} with full window, "
          f"{sum(r['label'] for r in rows):,} pumps")
    return rows


def paper_pnl(fut_max):
    entry = (1 + SLIP) * (1 + FEE)
    exit_mult = np.where(np.asarray(fut_max) >= PUMP * (1 + SLIP), PUMP, 1.0)
    return ((exit_mult * (1 - FEE)) / entry - 1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["20260709", "20260710", "20260711", "20260712"])
    ap.add_argument("--test", nargs="+", default=["20260713"])
    ap.add_argument("--reuse", action="store_true", help="reuse holdout_features.csv if present")
    args = ap.parse_args()

    if args.reuse and FEATS_CSV.exists():
        df = pd.read_csv(FEATS_CSV)
        print(f"reused {FEATS_CSV} ({len(df):,} rows)")
    else:
        print(f"extracting train days {args.train} + test days {args.test} (streaming)...")
        rows = []
        for d in args.train + args.test:
            rows += extract_day(d)
        df = pd.DataFrame(rows)
        df.to_csv(FEATS_CSV, index=False)
        print(f"wrote {FEATS_CSV} ({len(df):,} rows)")

    tr = df[df.day.astype(str).isin(args.train)]
    te = df[df.day.astype(str).isin(args.test)]
    lines = []

    def out(s=""):
        print(s); lines.append(s)

    out("=" * 68)
    out("BATCH HOLDOUT — backfilled week, strict time split")
    out("=" * 68)
    out(f"train days {args.train}: {len(tr):,} launches, {int(tr.label.sum()):,} pumps "
        f"({tr.label.mean():.1%})")
    out(f"test  days {args.test}: {len(te):,} launches, {int(te.label.sum()):,} pumps "
        f"({te.label.mean():.1%})")
    out()

    Xtr, ytr = tr[FEATURES].fillna(0), tr.label
    Xte, yte = te[FEATURES].fillna(0), te.label
    base_pnl = paper_pnl(te.fut_max).mean()
    out(f"baseline — enter EVERY test launch: {base_pnl:+.2f}% / trade "
        f"(this is what the model must beat)")
    out()

    scaler = StandardScaler().fit(Xtr)
    models = {
        "logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "grad_boost": GradientBoostingClassifier(n_estimators=200, max_depth=3),
    }
    for name, m in models.items():
        Xt = scaler.transform(Xtr) if name == "logistic" else Xtr
        Xv = scaler.transform(Xte) if name == "logistic" else Xte
        m.fit(Xt, ytr)
        proba = m.predict_proba(Xv)[:, 1]
        auc = roc_auc_score(yte, proba)
        ap_score = average_precision_score(yte, proba)
        out(f"[{name}] holdout AUC={auc:.3f}  avg-precision={ap_score:.3f} "
            f"(base rate {yte.mean():.3f})")
        # trade the top-scored slices; pessimistic fills
        for q in (0.99, 0.95, 0.90):
            thr = np.quantile(proba, q)
            pick = te[proba >= thr]
            if len(pick) < 10:
                continue
            pnl = paper_pnl(pick.fut_max).mean()
            hit = (pick.fut_max >= PUMP).mean()
            out(f"    top {(1-q)*100:>4.0f}%: n={len(pick):>5d}  hit-rate={hit:.1%}  "
                f"PnL={pnl:+.2f}%/trade  (edge vs base {pnl - base_pnl:+.2f}%)")
        out()

    gb = models["grad_boost"]
    imp = pd.Series(gb.feature_importances_, index=FEATURES).sort_values(ascending=False)
    out("feature importance (grad_boost):")
    for k, v in imp.items():
        out(f"    {k:14s} {v:.3f}")

    REPORT.write_text("\n".join(lines))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
