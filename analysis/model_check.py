"""Inspect the model under REALISTIC curve fills, multi-day holdout.

Reads the per-day parquet feature caches (already built with the bonding-curve
fill sim — pnl_pct is curve-based, not flat slippage) and asks the only
question that matters: does the model's edge survive realistic fills, on days
it never trained on?

Train on the earlier days, TEST on strictly-later days. Verdict = curve-fill
PnL of the model's top-scored picks vs entering everything.

Run: analysis/.venv/bin/python analysis/model_check.py \
        --train 20260701..20260713 --test 20260714 20260715
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import features as F

DATA = Path(__file__).resolve().parent.parent / "data"


def expand(days):
    out = []
    for d in days:
        if ".." in d:
            a, b = d.split("..")
            allc = sorted(Path(p).name.split("-")[-1].split(".")[0]
                          for p in glob.glob(str(DATA / "cache_features-*.parquet")))
            out += [c for c in allc if a <= c <= b]
        else:
            out.append(d)
    return sorted(set(out))


def load_days(days):
    frames = []
    for d in days:
        p = DATA / f"cache_features-{d}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["day"] = d
            frames.append(df)
    return pd.concat(frames) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["20260701..20260713"])
    ap.add_argument("--test", nargs="+", default=["20260714", "20260715"])
    args = ap.parse_args()
    train_days, test_days = expand(args.train), expand(args.test)

    tr, te = load_days(train_days), load_days(test_days)
    if tr.empty or te.empty:
        raise SystemExit("missing caches for requested days")

    print(f"train {train_days[0]}..{train_days[-1]}: {len(tr):,} launches, "
          f"{int(tr.label.sum()):,} pumps ({tr.label.mean():.1%})")
    print(f"test  {test_days}: {len(te):,} launches, "
          f"{int(te.label.sum()):,} pumps ({te.label.mean():.1%})\n")

    Xtr, ytr = tr[F.FEATURES].fillna(0), tr.label
    Xte, yte = te[F.FEATURES].fillna(0), te.label

    base = te.pnl_pct.mean()
    print(f"BASELINE (enter every test launch, curve fills): {base:+.2f}% / trade")
    print(f"  exit mix (all): {te.exit_reason.value_counts(normalize=True).round(2).to_dict()}\n")

    m = GradientBoostingClassifier(n_estimators=200, max_depth=3)
    m.fit(Xtr, ytr)
    proba = m.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, proba)
    ap_score = average_precision_score(yte, proba)
    print(f"grad_boost holdout AUC={auc:.3f}  avg-precision={ap_score:.3f} "
          f"(base rate {yte.mean():.3f})\n")

    print("model picks (curve-fill PnL — THE verdict):")
    for q in (0.99, 0.97, 0.95, 0.90):
        thr = np.quantile(proba, q)
        pick = te[proba >= thr]
        if len(pick) < 20:
            continue
        pnl = pick.pnl_pct.mean()
        hit = (pick.fut_max >= F.PUMP).mean()
        tp = (pick.exit_reason == "take_profit").mean()
        print(f"  top {(1-q)*100:>4.1f}%  n={len(pick):>5d}  hit={hit:.1%}  "
              f"TP-exits={tp:.1%}  PnL={pnl:+.2f}%/trade  (edge vs base {pnl-base:+.2f})")

    imp = pd.Series(m.feature_importances_, index=F.FEATURES).sort_values(ascending=False)
    print("\nfeature importance:")
    for k, v in imp.head(8).items():
        print(f"  {k:14s} {v:.3f}")


if __name__ == "__main__":
    main()
