"""Hype signals beyond order flow: early-wallet reputation ("smart money"),
breadth (unique buyers), and name/symbol text features. Leak-free by design.

THE LEAKAGE GUARD (make-or-break for this experiment):
Wallet reputation is built ONLY from training-period launches whose outcomes
were already resolved, then FROZEN and applied forward to the test period. A
test launch's smart-money feature therefore uses only information that existed
before it launched. Order-flow and breadth features use only trades in the
first 120s (as before). The holdout is a strict time split.

Two phases:
  build_day() streams one day of trades (constant memory) → per-launch rows:
     order-flow features, breadth (unique buyers @30/60/120s), name features,
     the first-30s buyer wallets, and the label. Cached per day as parquet.
  main() loads a day range, freezes wallet reputation from the train window,
     computes smart-money features, and runs the holdout comparing feature sets.

NOTE: true creator (dev) reputation is NOT buildable — the dev's pubkey isn't in
the data (the create+buy isn't a trades_stream row; the first trade is the
fastest sniper). Early-wallet reputation captures the tradeable essence: a dev
who buys their own launches surfaces here as a high-reputation wallet.

Run: analysis/.venv/bin/python analysis/hype_model.py --train 20260701..20260710 --test 20260711..20260713
"""

import argparse
import glob
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import features as F

DATA = Path(__file__).resolve().parent.parent / "data"
T_NS = F.T_DECIDE * 1_000_000_000
H_NS = (F.T_DECIDE + F.HORIZON) * 1_000_000_000
SET_CAP = 400          # cap unique-buyer sets to bound memory on hot tokens
EARLY_CAP = 200        # cap stored first-30s wallet list per launch

ORDER_FLOW = F.FEATURES                                   # 12 baseline features
BREADTH = ["uniq_b30", "uniq_b60", "uniq_b120", "buyers_per_sol"]
NAME = ["name_len", "sym_len", "sym_upper", "name_has_digit", "name_has_space"]
SMART = ["smart_hits", "smart_best_rate", "any_smart"]


def safe_lines(path: Path):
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


def launches_for_day(day: str) -> dict:
    out = {}
    for suf in (".jsonl.gz", ".jsonl"):
        p = DATA / f"launches_all-{day}{suf}"
        if p.exists():
            for r in safe_lines(p):
                m, v, vt = r.get("mint"), r.get("vsol"), r.get("vtokens")
                if not m or not v or not vt:
                    continue
                out[m] = (pd.Timestamp(r["ts"]).value, v, vt,
                          r.get("dev_buy_sol") or 0.0, r.get("name") or "", r.get("symbol") or "")
    return out


def name_feats(name, symbol):
    return dict(
        name_len=len(name), sym_len=len(symbol),
        sym_upper=int(symbol.isupper() and symbol.isalpha()),
        name_has_digit=int(any(c.isdigit() for c in name)),
        name_has_space=int(" " in name.strip()),
    )


def build_day(day: str) -> pd.DataFrame:
    cache = DATA / f"cache_hype-{day}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    launches = launches_for_day(day)
    if not launches:
        return pd.DataFrame()
    next_day = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    acc, max_ts = {}, 0
    for src in (DATA / f"trades_stream-{day}.jsonl.gz", DATA / f"trades_stream-{next_day}.jsonl.gz"):
        if not src.exists():
            continue
        for r in safe_lines(src):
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
                a = acc[m] = dict(n=0, nb=0, bv=0.0, sv=0.0, sabs=0.0, mx=0.0, lg=0,
                                  early=0, recent=0, lpt=-1, lpv=0.0, lpp=0.0, pmax=0.0,
                                  b30=set(), b60=set(), b120=set())
            buy = r["side"] == "buy"
            if age <= T_NS:
                d = r["delta_sol"]; sz = abs(d)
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
                if buy:
                    if age <= 30_000_000_000 and len(a["b30"]) < EARLY_CAP:
                        a["b30"].add(r["trader"])
                    if age <= 60_000_000_000 and len(a["b60"]) < SET_CAP:
                        a["b60"].add(r["trader"])
                    if len(a["b120"]) < SET_CAP:
                        a["b120"].add(r["trader"])
            elif age <= H_NS:
                if r["price"] > a["pmax"]:
                    a["pmax"] = r["price"]

    cutoff = max_ts - H_NS
    rows = []
    for m, (t0, vsol0, vtokens0, dev_buy, name, symbol) in launches.items():
        if t0 > cutoff:
            continue
        a = acc.get(m)
        p0 = vsol0 / vtokens0
        if a is None:
            f = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0, sell_vol=0.0,
                     vol_imbalance=0.0, mean_size=0.0, max_size=0.0, large_frac=0.0,
                     accel=0.0, m2=1.0, uniq_b30=0, uniq_b60=0, uniq_b120=0)
            p_enter, fut_max, early = p0, 1.0, []
        else:
            n = a["n"]; bv, sv = a["bv"], a["sv"]
            p_enter = a["lpp"] if a["lpt"] > 0 else p0
            f = dict(
                n_trades=n, buy_ratio=a["nb"] / n if n else 0.0, net_inflow=bv - sv,
                buy_vol=bv, sell_vol=sv,
                vol_imbalance=(bv - sv) / (bv + sv) if (bv + sv) > 0 else 0.0,
                mean_size=a["sabs"] / n if n else 0.0, max_size=a["mx"],
                large_frac=a["lg"] / n if n else 0.0, accel=a["recent"] - a["early"],
                m2=a["lpv"] / vsol0 if a["lpv"] else 1.0,
                uniq_b30=len(a["b30"]), uniq_b60=len(a["b60"]), uniq_b120=len(a["b120"]),
            )
            fut_max = a["pmax"] / p_enter if a["pmax"] > 0 else 1.0
            early = list(a["b30"])
        f["buyers_per_sol"] = f["uniq_b120"] / max(f["buy_vol"], 0.01)
        f.update(name_feats(name, symbol))
        f.update(mint=m, t0=t0, dev_buy=dev_buy, p_enter=p_enter, fut_max=fut_max,
                 label=int(fut_max >= F.PUMP), early_buyers=early)
        rows.append(f)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache)
    print(f"  {day}: {len(launches):,} launches -> {len(df):,} rows, "
          f"{int(df.label.sum()):,} pumps ({df.label.mean():.1%})", flush=True)
    return df


def expand_days(spec):
    alld = sorted(Path(p).name.split("-")[-1].split(".")[0]
                  for p in glob.glob(str(DATA / "launches_all-*.jsonl*")))
    out = []
    for s in spec:
        if ".." in s:
            a, b = s.split(".."); out += [d for d in alld if a <= d <= b]
        else:
            out.append(s)
    return sorted(set(out))


def freeze_reputation(train: pd.DataFrame, min_count=8, min_rate=0.12, max_share=0.05):
    """Wallet reputation from TRAIN launches only. A wallet earns a reputation
    if it bought early on >= min_count launches, pumped-rate >= min_rate, and it
    did NOT buy everything (early on <= max_share of all train launches — filters
    the buy-everything sniper bots whose presence is uninformative)."""
    n_launches = len(train)
    early_cnt, pump_cnt = {}, {}
    for buyers, label in zip(train.early_buyers, train.label):
        for w in buyers:
            early_cnt[w] = early_cnt.get(w, 0) + 1
            pump_cnt[w] = pump_cnt.get(w, 0) + label
    rep = {}
    for w, c in early_cnt.items():
        if c < min_count or c > max_share * n_launches:
            continue
        rate = pump_cnt[w] / c
        if rate >= min_rate:
            rep[w] = rate
    return rep


def smart_features(df, rep):
    hits, best = [], []
    for buyers in df.early_buyers:
        rates = [rep[w] for w in buyers if w in rep]
        hits.append(len(rates))
        best.append(max(rates) if rates else 0.0)
    out = df.copy()
    out["smart_hits"] = hits
    out["smart_best_rate"] = best
    out["any_smart"] = (out.smart_hits > 0).astype(int)
    return out


def evaluate(name, feats, tr, te, log):
    m = GradientBoostingClassifier(n_estimators=200, max_depth=3)
    m.fit(tr[feats].fillna(0), tr.label)
    proba = m.predict_proba(te[feats].fillna(0))[:, 1]
    auc = roc_auc_score(te.label, proba)
    ap = average_precision_score(te.label, proba)
    # precision in the top 1% by score (the would-be picks)
    thr = np.quantile(proba, 0.99)
    top = te[proba >= thr]
    lift = (top.label.mean() / te.label.mean()) if te.label.mean() else float("nan")
    log(f"  {name:28s} AUC={auc:.3f}  AP={ap:.3f}  top1%%_hit={top.label.mean():.1%} (lift {lift:.1f}x)")
    return auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["20260701..20260710"])
    ap.add_argument("--test", nargs="+", default=["20260711..20260713"])
    args = ap.parse_args()
    train_days, test_days = expand_days(args.train), expand_days(args.test)
    print(f"building train {train_days[0]}..{train_days[-1]} + test {test_days[0]}..{test_days[-1]}", flush=True)

    tr = pd.concat([build_day(d) for d in train_days]).sort_values("t0")
    te = pd.concat([build_day(d) for d in test_days]).sort_values("t0")

    log_lines = []
    def log(s=""):
        print(s, flush=True); log_lines.append(s)

    log("\n" + "=" * 70)
    log("HYPE SIGNALS — leak-free holdout (reputation frozen from train only)")
    log("=" * 70)
    log(f"train {len(tr):,} launches, {int(tr.label.sum()):,} pumps ({tr.label.mean():.1%})")
    log(f"test  {len(te):,} launches, {int(te.label.sum()):,} pumps ({te.label.mean():.1%})\n")

    rep = freeze_reputation(tr)
    log(f"reputation: {len(rep):,} 'smart' wallets frozen from train "
        f"(≥8 early-buys, ≥12% pump-rate, ≤5% of launches)\n")
    tr = smart_features(tr, rep)
    te = smart_features(te, rep)

    # does smart-money presence alone move the pump rate? (leak-free, on test)
    log("smart-money sanity (test launches):")
    log(f"  any smart wallet early:  pump rate {te[te.any_smart==1].label.mean():.1%} "
        f"(n={int((te.any_smart==1).sum()):,})")
    log(f"  no smart wallet early:   pump rate {te[te.any_smart==0].label.mean():.1%} "
        f"(n={int((te.any_smart==0).sum()):,})")
    log(f"  base rate:               {te.label.mean():.1%}\n")

    log("PREDICTION — holdout AUC by feature set (does hype ADD to order flow?):")
    evaluate("order-flow only (baseline)", ORDER_FLOW, tr, te, log)
    evaluate("breadth only", BREADTH, tr, te, log)
    evaluate("smart-money only", SMART, tr, te, log)
    evaluate("name/symbol only", NAME, tr, te, log)
    evaluate("order-flow + breadth", ORDER_FLOW + BREADTH, tr, te, log)
    evaluate("order-flow + smart", ORDER_FLOW + SMART, tr, te, log)
    evaluate("EVERYTHING", ORDER_FLOW + BREADTH + SMART + NAME, tr, te, log)

    (DATA / "hype_report.txt").write_text("\n".join(log_lines))
    print(f"\nwrote {DATA/'hype_report.txt'}", flush=True)


if __name__ == "__main__":
    main()
