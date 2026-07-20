"""Moonshot selector engine. Different game from the scalper:

  - decide EARLY (first few minutes — latency-tolerant, minutes not milliseconds)
  - LABEL = peak price multiple over a LONG window (hours), using the FULL
    trajectory INCLUDING post-graduation PumpSwap AMM trades (which flow through
    trades_stream as high-vsol prints, price = vsol/vtokens continuous through
    migration)
  - store the CONTINUOUS peak_mult so the moonshot threshold (5x/10x/20x) is a
    free knob at analysis time

Leak-free: features use only trades ≤ decide_secs; peak uses only trades after;
moonshot-hunter wallet reputation is frozen from the train window.
"""

import glob
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
GRAD_VSOL = 115.0          # bonding curve completes ~here; above = AMM (PumpSwap)
SET_CAP = 600
EARLY_CAP = 200
ORDER_FLOW = ["n_trades", "buy_ratio", "net_inflow", "buy_vol", "sell_vol",
              "vol_imbalance", "mean_size", "max_size", "large_frac", "accel",
              "m2", "dev_buy"]
BREADTH = ["uniq_buyers", "buyers_per_sol", "reached_vsol", "grad_by_decide"]
WALLET = ["moon_hits", "moon_best_rate"]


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


def build_day(day, decide_secs=300, label_hours=6, rebuild=False):
    """Per-launch early features + continuous peak_mult over the long window."""
    cache = DATA / f"cache_moon-{day}-d{decide_secs}-h{label_hours}-v2.parquet"
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    launches = _launches(day)
    if not launches:
        return pd.DataFrame()
    D = decide_secs * 1_000_000_000
    L = D + label_hours * 3600 * 1_000_000_000
    days = [day, (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y%m%d")]
    acc, max_ts = {}, 0
    for d in days:
        src = DATA / f"trades_stream-{d}.jsonl.gz"
        if not src.exists():
            src = DATA / f"trades_stream-{d}.jsonl"
        if not src.exists():
            continue
        for r in _safe(src):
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
                                  early=0, recent=0, lpt=-1, lpv=0.0, lpp=0.0,
                                  b=set(), peak=0.0, trough=1e30, lastp=0.0, mvsol=0.0)
            if age <= D:
                d_ = r["delta_sol"]; sz = abs(d_)
                a["n"] += 1
                if d_ > 0:
                    a["nb"] += 1; a["bv"] += d_
                else:
                    a["sv"] += -d_
                a["sabs"] += sz
                if sz > a["mx"]:
                    a["mx"] = sz
                if sz >= 0.5:
                    a["lg"] += 1
                if age <= D / 2:
                    a["early"] += 1
                else:
                    a["recent"] += 1
                if ts > a["lpt"]:
                    a["lpt"] = ts; a["lpv"] = r["vsol"]; a["lpp"] = r["price"]
                if r["vsol"] > a["mvsol"]:
                    a["mvsol"] = r["vsol"]
                if r["side"] == "buy" and len(a["b"]) < SET_CAP:
                    a["b"].add(r["trader"])
            elif age <= L:
                if r["price"] > a["peak"]:
                    a["peak"] = r["price"]
                if r["price"] < a["trough"]:
                    a["trough"] = r["price"]
                a["lastp"] = r["price"]
                if r["vsol"] > a["mvsol"]:
                    a["mvsol"] = r["vsol"]

    rows = []
    for m, (t0, vsol0, vtokens0, dev_buy) in launches.items():
        if t0 + L > max_ts:          # incomplete label window
            continue
        a = acc.get(m)
        p0 = vsol0 / vtokens0
        if a is None or a["lpt"] < 0:
            f = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0, sell_vol=0.0,
                     vol_imbalance=0.0, mean_size=0.0, max_size=0.0, large_frac=0.0,
                     accel=0.0, m2=1.0, dev_buy=dev_buy, uniq_buyers=0,
                     reached_vsol=vsol0, grad_by_decide=0)
            p_enter, peak_mult, early = p0, 1.0, []
        else:
            n = a["n"]; bv, sv = a["bv"], a["sv"]
            p_enter = a["lpp"]
            f = dict(
                n_trades=n, buy_ratio=a["nb"] / n if n else 0.0, net_inflow=bv - sv,
                buy_vol=bv, sell_vol=sv,
                vol_imbalance=(bv - sv) / (bv + sv) if (bv + sv) > 0 else 0.0,
                mean_size=a["sabs"] / n if n else 0.0, max_size=a["mx"],
                large_frac=a["lg"] / n if n else 0.0, accel=a["recent"] - a["early"],
                m2=a["lpv"] / vsol0 if a["lpv"] else 1.0, dev_buy=dev_buy,
                uniq_buyers=len(a["b"]), reached_vsol=a["lpv"],
                grad_by_decide=int(a["lpv"] >= GRAD_VSOL),
            )
            peak_mult = a["peak"] / p_enter if (a["peak"] > 0 and p_enter > 0) else 1.0
            trough_mult = a["trough"] / p_enter if (a["trough"] < 1e30 and p_enter > 0) else 1.0
            final_mult = a["lastp"] / p_enter if (a["lastp"] > 0 and p_enter > 0) else 1.0
            early = list(a["b"])
        f["buyers_per_sol"] = f["uniq_buyers"] / max(f["buy_vol"], 0.01)
        f.update(mint=m, t0=t0, peak_mult=peak_mult,
                 trough_mult=(trough_mult if a and a["lpt"] >= 0 else 1.0),
                 final_mult=(final_mult if a and a["lpt"] >= 0 else 1.0),
                 graduated=int((a["mvsol"] if a else vsol0) >= GRAD_VSOL),
                 early_buyers=early)
        rows.append(f)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache)
    print(f"  {day}: {len(df):,} launches w/ full {label_hours}h window "
          f"(median peak {df.peak_mult.median():.2f}x, "
          f">=10x {(df.peak_mult>=10).mean()*100:.2f}%)", flush=True)
    return df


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


def load_range(days, decide_secs, label_hours, rebuild=False):
    fr = [build_day(d, decide_secs, label_hours, rebuild) for d in days]
    fr = [f for f in fr if not f.empty]
    return pd.concat(fr).sort_values("t0") if fr else pd.DataFrame()


def freeze_moon_wallets(train, moonshot_x, min_count=8, min_rate=None, max_share=0.05):
    """Wallets whose early buys preceded MOONSHOTS (frozen from train). min_rate
    defaults to 3x the base moonshot rate (a lift filter)."""
    lab = (train.peak_mult >= moonshot_x).astype(int)
    base = lab.mean()
    if min_rate is None:
        min_rate = max(3 * base, 0.02)
    n = len(train)
    ec, mc = {}, {}
    for buyers, y in zip(train.early_buyers, lab):
        for w in buyers:
            ec[w] = ec.get(w, 0) + 1
            mc[w] = mc.get(w, 0) + y
    return {w: mc[w] / c for w, c in ec.items()
            if min_count <= c <= max_share * n and mc[w] / c >= min_rate}


def add_wallet(df, rep):
    hits = [sum(1 for w in b if w in rep) for b in df.early_buyers]
    best = [max([rep[w] for w in b if w in rep], default=0.0) for b in df.early_buyers]
    out = df.copy(); out["moon_hits"] = hits; out["moon_best_rate"] = best
    return out


def portfolio_sim(picks, take_profit, stop_loss=None, fee=0.01):
    """Basket return of buying `picks` equal-weight with a moonshot exit policy,
    from peak/trough/final multiples. A take-profit LIMIT fills if the price ever
    crosses it (peak >= TP), so peak_mult is the correct win test. Losers stop
    out (trough <= SL) or ride to the window's end (final). Fees both ways; entry
    IMPACT ignored — the thesis is deep post-grad AMM liquidity makes it
    negligible (verify per-token if entering pre-graduation)."""
    import numpy as np
    pnl = np.empty(len(picks)); reason = []
    for i, r in enumerate(picks.itertuples()):
        if r.peak_mult >= take_profit:
            mult = take_profit; why = "take_profit"
        elif stop_loss is not None and r.trough_mult <= stop_loss:
            mult = stop_loss; why = "stop_loss"
        else:
            mult = r.final_mult; why = "timeout"
        pnl[i] = mult * (1 - fee) / (1 + fee) - 1.0
        reason.append(why)
    return pnl, reason
