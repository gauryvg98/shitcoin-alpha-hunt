"""Live forward-scorer with CONTINUOUS retraining — the honest out-of-sample
test, running in real time and improving (or drifting) as data rolls in.

Every RETRAIN_SECS it retrains on all currently-complete data and freezes a new
model VERSION. Between retrains it watches the live data files and, per launch:
  * at T+120s  -> features, score with the CURRENT frozen model, log the
                  PREDICTION stamped with model_version (before the outcome
                  exists — this is what keeps it out-of-sample for that version)
  * at T+120s+15m -> realized move, log the RESOLUTION
It prints a forward-tested tally AND a per-version breakdown, so we can see
whether newer models actually beat older ones on data they never trained on.
Writes data/live_predictions.jsonl and data/model_latest.joblib.

Does NOT trade and does NOT touch the sniper. Early versions trained on few
pumps pick ~randomly by construction — the loop is what makes them improve as
the tick feed accumulates. A model version is only judged on launches that
occurred AFTER its training cutoff, so retraining never contaminates a verdict.

Run: analysis/.venv/bin/python analysis/live_scorer.py
"""

import glob
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import features as F

DATA = Path(__file__).resolve().parent.parent / "data"
PRED_LOG = DATA / "live_predictions.jsonl"
MODEL_PATH = DATA / "model_latest.joblib"
POLL_SECS = 20
RETRAIN_SECS = 1800    # retrain + new model version every 30 min
PICK_THRESHOLD = 0.5   # score above which the model would "enter"


def read_lines(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def load(pattern):
    return pd.DataFrame(r for p in sorted(glob.glob(str(DATA / pattern))) for r in read_lines(p))


def train_frozen_model(version):
    """Train on all launches whose full label window has already closed.
    Returns (model, trained_through_ts) or (None, None) if not trainable yet."""
    from tick_model import build_dataset
    df = build_dataset()
    if df.empty:
        return None, None
    pos = int(df.label.sum())
    now = datetime.now(timezone.utc)
    print(f"[{now:%H:%M}] retrain v{version}: {len(df)} complete tokens, {pos} pumps "
          f"(through {df.t0.max():%H:%M} UTC)"
          + ("  ⚠️ few pumps — still a placeholder" if pos < 20 else ""))
    if pos < 1:
        return None, None
    m = GradientBoostingClassifier(n_estimators=100, max_depth=3)
    m.fit(df[F.FEATURES].fillna(0), df.label)
    joblib.dump({"model": m, "version": version, "trained_through": df.t0.max().isoformat(),
                 "n_train": len(df), "n_pumps": pos}, MODEL_PATH)
    return m, df.t0.max()


def main():
    version = 1
    model, trained_through = train_frozen_model(version)
    last_retrain = time.monotonic()
    scored, resolved = {}, {}
    # resume any prior predictions so a restart doesn't double-log
    if PRED_LOG.exists():
        for r in read_lines(PRED_LOG):
            if r.get("kind") == "prediction":
                scored[r["mint"]] = r
            elif r.get("kind") == "resolution":
                resolved[r["mint"]] = r
    log = open(PRED_LOG, "a")
    print(f"live scorer started — retrain every {RETRAIN_SECS//60} min, "
          f"watching for launches past T+{F.T_DECIDE}s\n")

    while True:
        now = datetime.now(timezone.utc)

        # --- periodic retrain: freeze a new model version ---
        if time.monotonic() - last_retrain >= RETRAIN_SECS:
            try:
                new_model, new_through = train_frozen_model(version + 1)
                if new_model is not None:
                    version += 1
                    model, trained_through = new_model, new_through
            except Exception as e:
                print(f"  retrain failed (keeping v{version}): {e}")
            last_retrain = time.monotonic()
        # The scoring loop only needs LIVE data (today's files, which backfill
        # never touches) — full history is only reloaded at retrain time.
        # Loading everything here would reread the whole backfill every 20s.
        day = f"{now:%Y%m%d}"
        launches = load(f"launches_all-{day}.jsonl*").drop_duplicates("mint")
        if launches.empty:
            time.sleep(POLL_SECS)
            continue
        launches["ts"] = pd.to_datetime(launches.ts, utc=True, format="ISO8601")
        ticks = load(f"trades_stream-{day}.jsonl*")
        if not ticks.empty:
            ticks["ts"] = pd.to_datetime(ticks.ts, utc=True, format="ISO8601")
            ticks["price"] = ticks.vsol / ticks.vtokens
            by_mint = {m: g.sort_values("ts") for m, g in ticks.groupby("mint")}
        else:
            by_mint = {}

        if model is None:  # not trainable yet — wait for the first pumps
            time.sleep(POLL_SECS)
            continue

        for lc in launches.itertuples():
            age = (now - lc.ts).total_seconds()
            # --- score at the decision moment (once) ---
            if lc.mint not in scored and age >= F.T_DECIDE and lc.ts >= trained_through:
                p0 = lc.vsol / lc.vtokens
                feat, p_enter = F.features_at_decision(
                    by_mint.get(lc.mint), lc.ts, lc.vsol, p0, lc.dev_buy_sol or 0.0)
                score = float(model.predict_proba(pd.DataFrame([feat])[F.FEATURES])[:, 1][0])
                rec = dict(kind="prediction", mint=lc.mint, t0=lc.ts.isoformat(),
                           scored_ts=now.isoformat(), score=score, model_version=version,
                           pick=bool(score >= PICK_THRESHOLD), p_enter=p_enter)
                scored[lc.mint] = rec
                log.write(json.dumps(rec) + "\n"); log.flush()
                sym = lc.symbol if isinstance(lc.symbol, str) and lc.symbol else lc.mint[:8]
                print(f"  scored {sym:12s} score={score:.2f} "
                      f"{'PICK' if score >= PICK_THRESHOLD else '-'}")
            # --- resolve after the horizon (once) ---
            if lc.mint in scored and lc.mint not in resolved and age >= F.T_DECIDE + F.HORIZON:
                g = by_mint.get(lc.mint)
                p_enter = scored[lc.mint]["p_enter"]
                vsol_e = vtok_e = None
                post = None
                if g is not None:
                    a = (g.ts - lc.ts).dt.total_seconds()
                    pre = g[a <= F.T_DECIDE]
                    if not pre.empty:
                        vsol_e = float(pre.vsol.iloc[-1])
                        vtok_e = float(pre.vtokens.iloc[-1])
                    post = g[(a > F.T_DECIDE) & (a <= F.T_DECIDE + F.HORIZON)]
                    if post.empty:
                        post = None
                sim = F.simulate_trade(
                    post, p_enter=p_enter, vsol_enter=vsol_e, vtokens_enter=vtok_e)
                rec = dict(kind="resolution", mint=lc.mint,
                           fut_max=sim["fut_max"],
                           label=int(sim["fut_max"] >= F.PUMP),
                           pnl_pct=sim["pnl_pct"],
                           exit_reason=sim["exit_reason"],
                           exit_mult=sim["exit_mult"],
                           entry_impact_pct=sim["entry_impact_pct"],
                           pick=scored[lc.mint]["pick"],
                           model_version=scored[lc.mint].get("model_version", 1))
                resolved[lc.mint] = rec
                log.write(json.dumps(rec) + "\n"); log.flush()

        # running forward-tested tally + per-version breakdown (is it improving?)
        res = pd.DataFrame(resolved.values())
        if not res.empty:
            picks = res[res.pick]
            line = (f"[{now:%H:%M}] v{version} live | forward-test: {len(res)} resolved, "
                    f"{int(res.label.sum())} pumps | ")
            line += (f"picks n={len(picks)} avg {picks.pnl_pct.mean():+.1f}% | "
                     if len(picks) else "no picks yet | ")
            line += f"baseline(all) {res.pnl_pct.mean():+.1f}%"
            print(line)
            if "model_version" in res and res.model_version.nunique() > 1:
                by_v = res.groupby("model_version").agg(
                    n=("label", "size"), pumps=("label", "sum"),
                    picks=("pick", "sum"),
                    pick_pnl=("pnl_pct", lambda s: s[res.loc[s.index, "pick"]].mean()),
                )
                print("    by model version (out-of-sample per version):")
                print(by_v.round(2).to_string().replace("\n", "\n    "))
        time.sleep(POLL_SECS)


if __name__ == "__main__":
    main()
