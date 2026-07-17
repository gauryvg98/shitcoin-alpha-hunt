"""Clobber-proof 0.05-SOL check. Standalone, no notebook, no CONFIG cell:
buy_sol is forced in code before any sim runs, and results go to a plain .txt
nothing else writes. Bypasses the 0.5-SOL parquet caches (rebuilds fills at
0.05 from raw trades). Scoped to a few days for speed.

Run: analysis/.venv/bin/python analysis/dust_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import features as F

# `simulate_trade(..., buy_sol=BUY_SOL)` binds the default ONCE at import, so
# setting F.BUY_SOL afterwards does nothing. Wrap it to inject the size at CALL
# time — this is what actually forces dust fills through build_day.
DUST = 0.05
STOP = None            # no stop-loss: hold to take-profit or timeout
TAKE_PROFIT = 1.3      # <<< last lever: tighter TP to capture winners before they fade
HOLD_SECS = 5 * 60     # <<< shorter hold to cut timeout bleed on faders
_orig_sim = F.simulate_trade
def _sim(path, **kw):
    kw.setdefault("buy_sol", DUST)
    kw.setdefault("stop_loss", STOP)
    kw.setdefault("take_profit", TAKE_PROFIT)
    return _orig_sim(path, **kw)
F.simulate_trade = _sim
F.BUY_SOL = DUST
F.HORIZON = HOLD_SECS

import tick_model as TM               # noqa: E402  (imported after the override)
TM.HORIZON = HOLD_SECS   # build_day windows the post-decision path by TM.HORIZON

TRAIN = ["20260709", "20260710", "20260711"]
TEST = ["20260712", "20260713"]
OUT = Path(__file__).resolve().parent.parent / "data" / "dust_check_result.txt"


def build(days):
    frames = [TM.build_day(d) for d in days]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames).sort_values("t0") if frames else pd.DataFrame()


def main():
    log = []

    def out(s=""):
        print(s, flush=True)
        log.append(s)

    out(f"DUST CHECK — buy_sol={F.BUY_SOL} SOL, TP={TAKE_PROFIT}x, stop_loss={STOP}, "
        f"hold={HOLD_SECS//60}min, fee={F.FEE}")
    out(f"train {TRAIN}  test {TEST}\n")

    tr, te = build(TRAIN), build(TEST)
    if tr.empty or te.empty:
        out("no data built — trades_stream missing for these days")
        OUT.write_text("\n".join(log))
        return

    out(f"train {len(tr):,} launches, {int(tr.label.sum()):,} pumps ({tr.label.mean():.1%})")
    out(f"test  {len(te):,} launches, {int(te.label.sum()):,} pumps ({te.label.mean():.1%})")
    base = te.pnl_pct.mean()
    out(f"baseline (enter all, {DUST} SOL): {base:+.2f}%/trade")
    med_impact = te.entry_impact_pct.median()
    out(f"entry impact — median {med_impact:.3f}%  "
        f"p90 {te.entry_impact_pct.quantile(0.9):.2f}%\n")
    # GUARD vs a silent size-override failure. The impact metric has a ~1% floor
    # (the fee shows up as "impact vs mid"), so valid 0.05 reads ~1.2%; a stuck
    # 0.5 run reads ~2.68%. Threshold 2.0% separates them cleanly.
    if med_impact > 2.0:
        out(f"❌ ABORT: median impact {med_impact:.3f}% too high for {DUST} SOL — "
            f"size override did NOT take effect. Results would be mislabeled.")
        OUT.write_text("\n".join(log))
        sys.exit(1)

    m = GradientBoostingClassifier(n_estimators=200, max_depth=3).fit(
        tr[F.FEATURES].fillna(0), tr.label)
    proba = m.predict_proba(te[F.FEATURES].fillna(0))[:, 1]
    out(f"holdout AUC = {roc_auc_score(te.label, proba):.3f}\n")

    out("threshold sweep (THE question: does PnL go positive / un-invert?)")
    out(f"{'thr':>5} {'n':>6} {'hit':>6} {'avg_pnl':>9} {'vs_base':>9} {'med_impact':>11}")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        pick = te[proba >= thr]
        if len(pick) < 20:
            continue
        out(f"{thr:>5.1f} {len(pick):>6d} {(pick.fut_max>=F.PUMP).mean():>5.1%} "
            f"{pick.pnl_pct.mean():>+8.1f}% {pick.pnl_pct.mean()-base:>+8.1f}% "
            f"{pick.entry_impact_pct.median():>10.2f}%")

    OUT.write_text("\n".join(log))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
