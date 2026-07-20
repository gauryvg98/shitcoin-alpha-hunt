"""Early-entry tradeability test: does deciding at t=30s (fresher, deeper curve
= lower impact) with smart-money make the strategy tradeable where order flow
at t=120s could not?

Compares, on the SAME held-out days, curve-fill PnL of:
  - order-flow @120s (the prior verdict's config)  [reference]
  - order-flow @30s
  - order-flow + smart-money @30s
all at 0.05 SOL, no stop-loss, TP 1.5x, 15-min hold (the least-bad order-flow
config). Smart-money reputation is frozen from the train window (leak-free),
reusing the first-30s buyer lists already cached by hype_model.

Run: analysis/.venv/bin/python analysis/early_test.py --train 20260701..20260706 --test 20260707..20260709
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import features as F

# --- force the tradeable config through the fill sim (call-time injection) ---
_orig_sim = F.simulate_trade
def _sim(path, **kw):
    kw.setdefault("buy_sol", 0.05)
    kw.setdefault("stop_loss", None)      # no SL: hold to TP or timeout
    kw.setdefault("take_profit", 1.5)
    return _orig_sim(path, **kw)
F.simulate_trade = _sim

import tick_model as TM                    # noqa: E402
import hype_model as HM                    # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
OF = F.FEATURES


def build_at(day, enter_secs):
    """tick_model.build_day at a chosen decision time (re-streams; no cache
    collision since build_day always rebuilds). Sets the module-level decision
    window build_day reads."""
    TM.T_DECIDE = enter_secs
    F.T_DECIDE = enter_secs
    TM.HORIZON = 15 * 60
    return TM.build_day(day)


def load_early_buyers(days):
    """Reuse hype_model's cached first-30s buyer lists (mint -> [wallets])."""
    frames = []
    for d in days:
        c = DATA / f"cache_hype-{d}.parquet"
        if c.exists():
            frames.append(pd.read_parquet(c, columns=["mint", "early_buyers"]))
    return pd.concat(frames) if frames else pd.DataFrame(columns=["mint", "early_buyers"])


def add_smart(df, rep):
    eb = df.early_buyers if "early_buyers" in df else [[]] * len(df)
    hits, best = [], []
    for buyers in eb:
        rates = [rep[w] for w in (buyers if isinstance(buyers, (list, np.ndarray)) else []) if w in rep]
        hits.append(len(rates)); best.append(max(rates) if rates else 0.0)
    df = df.copy()
    df["smart_hits"] = hits
    df["smart_best_rate"] = best
    return df


def sweep(name, feats, tr, te, log):
    m = GradientBoostingClassifier(n_estimators=200, max_depth=3).fit(tr[feats].fillna(0), tr.label)
    proba = m.predict_proba(te[feats].fillna(0))[:, 1]
    base = te.pnl_pct.mean()
    log(f"\n[{name}]  baseline(enter all) {base:+.2f}%  | median entry impact "
        f"{te.entry_impact_pct.median():.2f}%")
    for q in (0.99, 0.97, 0.95, 0.90):
        thr = np.quantile(proba, q)
        pick = te[proba >= thr]
        if len(pick) < 20:
            continue
        log(f"    top {(1-q)*100:>4.1f}%  n={len(pick):>5d}  hit={ (pick.fut_max>=F.PUMP).mean():>5.1%}  "
            f"PnL={pick.pnl_pct.mean():>+7.2f}%  (vs base {pick.pnl_pct.mean()-base:>+6.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["20260701..20260706"])
    ap.add_argument("--test", nargs="+", default=["20260707..20260709"])
    args = ap.parse_args()
    train_days, test_days = HM.expand_days(args.train), HM.expand_days(args.test)
    log_lines = []
    def log(s=""):
        print(s, flush=True); log_lines.append(s)

    log(f"EARLY-ENTRY TEST  train {train_days[0]}..{train_days[-1]}  test {test_days[0]}..{test_days[-1]}")
    log("config: 0.05 SOL, no stop-loss, TP 1.5x, 15-min hold\n")

    # reputation frozen from train (leak-free), from first-30s buyers + @30s label
    log("building @30s for reputation + train...", )
    tr30 = pd.concat([build_at(d, 30) for d in train_days]).sort_values("t0")
    te30 = pd.concat([build_at(d, 30) for d in test_days]).sort_values("t0")
    eb = load_early_buyers(train_days + test_days).drop_duplicates("mint").set_index("mint")
    tr30 = tr30.join(eb, on="mint")
    te30 = te30.join(eb, on="mint")

    rep = HM.freeze_reputation(
        pd.DataFrame({"early_buyers": tr30.early_buyers.apply(lambda x: x if isinstance(x, (list, np.ndarray)) else []),
                      "label": tr30.label}))
    log(f"frozen smart wallets: {len(rep):,}\n")
    tr30 = add_smart(tr30, rep); te30 = add_smart(te30, rep)

    log(f"@30s: train {len(tr30):,} ({int(tr30.label.sum()):,} pumps)  "
        f"test {len(te30):,} ({int(te30.label.sum()):,} pumps)")

    sweep("order-flow @30s", OF, tr30, te30, log)
    sweep("order-flow + smart @30s", OF + ["smart_hits", "smart_best_rate"], tr30, te30, log)

    # reference: order flow @120s on the same test days
    log("\n--- reference: order-flow @120s (prior config) ---")
    tr120 = pd.concat([build_at(d, 120) for d in train_days]).sort_values("t0")
    te120 = pd.concat([build_at(d, 120) for d in test_days]).sort_values("t0")
    sweep("order-flow @120s", OF, tr120, te120, log)

    (DATA / "early_test_result.txt").write_text("\n".join(log_lines))
    log(f"\nwrote {DATA/'early_test_result.txt'}")


if __name__ == "__main__":
    main()
