"""Bot / human behavioral classifier + wallet-linkage engine.

No on-chain pipeline: everything here is reconstructed from the existing per-trade
stream, which carries trader, chain_ts_ms, block, side, sol, and the launch time.

There is NO ground-truth 'bot' label in the data, so this is heuristic-anchored,
not supervised. But the behavioral separation is stark enough that a few physical
impossibilities (a human cannot buy 60ms after launch, cannot touch 14k tokens,
cannot trade 48/48 hours) give near-certain anchors. We compute per-wallet
behavioral features, assign a rule-based archetype, and a 0-1 bot_score.

Two notions of 'connected':
  - behavioral  : wallets that repeatedly co-buy the SAME token within the same
                  launch window (cooccurrence_graph / fleets) — no pipeline.
  - funding     : who funded whom — NOT here; needs the light RPC enrichment.
"""

import gzip
import json
import zlib
from pathlib import Path
from collections import defaultdict

import numpy as np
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


def _launch_t0(days):
    t0 = {}
    for d in days:
        for suf in (".jsonl.gz", ".jsonl"):
            p = DATA / f"launches_all-{d}{suf}"
            if p.exists():
                for r in _safe(p):
                    if r.get("mint"):
                        t0[r["mint"]] = pd.Timestamp(r["ts"]).value
                break
    return t0


# ── per-wallet behavioral features ───────────────────────────────────────

def wallet_features(days, min_buys=1):
    """One row per wallet over the window. Streaming single pass.

    Features (all behavioral, no price/PnL):
      n_mints        distinct tokens bought           (breadth)
      n_buys/n_sells trade counts
      round_trip_rate frac of bought mints later sold  (scalper vs bag-holder)
      active_hours   distinct wall-clock hours active  (24/7 => machine)
      span_hours     first->last trade hours
      med_entry_lat_s median seconds after launch it first buys (speed)
      frac_sub1s / frac_sub5s  share of first-buys that fast
      modal_size_frac frac of buys at the single most common rounded size (fixed-size bot)
      size_cv        coeff of variation of buy size (0 => robotic)
      med_iti_s      median inter-trade interval; iti_cv its regularity
    """
    t0 = _launch_t0(days)
    W = {}

    def wa(w):
        a = W.get(w)
        if a is None:
            a = W[w] = dict(bought=set(), sold=set(), nbuy=0, nsell=0,
                            sols=[], hours=set(), tmin=None, tmax=None,
                            lats=[], seen=set(), tss=[])
        return a

    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists():
            p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists():
            continue
        for r in _safe(p):
            w = r.get("trader")
            if not w:
                continue
            a = wa(w)
            m = r.get("mint")
            ts = pd.Timestamp(r["ts"]).value
            a["hours"].add(ts // 3_600_000_000_000)
            a["tmin"] = ts if a["tmin"] is None else min(a["tmin"], ts)
            a["tmax"] = ts if a["tmax"] is None else max(a["tmax"], ts)
            if len(a["tss"]) < 5000:
                a["tss"].append(ts)
            if r.get("side") == "buy":
                a["nbuy"] += 1
                a["bought"].add(m)
                a["sols"].append(abs(r.get("sol", 0.0)))
                if (w, m) not in a["seen"]:
                    a["seen"].add((w, m))
                    lt = t0.get(m)
                    if lt is not None:
                        a["lats"].append((ts - lt) / 1e9)
            else:
                a["nsell"] += 1
                a["sold"].add(m)

    rows = []
    for w, a in W.items():
        if a["nbuy"] < min_buys:
            continue
        sols = np.array(a["sols"]) if a["sols"] else np.array([0.0])
        lats = np.array(a["lats"]) if a["lats"] else np.array([np.nan])
        if len(sols) >= 3:
            vals, cnts = np.unique(np.round(sols, 2), return_counts=True)
            modal = cnts.max() / len(sols)
        else:
            modal = np.nan
        size_cv = float(sols.std() / sols.mean()) if sols.mean() > 0 else np.nan
        tss = np.sort(np.array(a["tss"]))
        if len(tss) >= 3:
            iti = np.diff(tss) / 1e9
            med_iti = float(np.median(iti))
            iti_cv = float(iti.std() / iti.mean()) if iti.mean() > 0 else np.nan
        else:
            med_iti = iti_cv = np.nan
        nb_mints = len(a["bought"])
        rows.append(dict(
            wallet=w, n_mints=nb_mints, n_buys=a["nbuy"], n_sells=a["nsell"],
            round_trip_rate=len(a["bought"] & a["sold"]) / max(nb_mints, 1),
            active_hours=len(a["hours"]),
            span_hours=(a["tmax"] - a["tmin"]) / 3.6e12 if a["tmax"] else 0.0,
            med_entry_lat_s=float(np.nanmedian(lats)),
            frac_sub1s=float(np.mean(lats < 1.0)) if a["lats"] else np.nan,
            frac_sub5s=float(np.mean(lats < 5.0)) if a["lats"] else np.nan,
            modal_size_frac=modal, size_cv=size_cv,
            med_iti_s=med_iti, iti_cv=iti_cv,
            med_buy_sol=float(np.median(sols)),
        ))
    return pd.DataFrame(rows)


# ── rule-based archetype + continuous bot score ──────────────────────────

def classify(df):
    """Assign archetype + bot_score in [0,1]. Anchored on physical impossibilities
    for a human, then graded. Returns a copy with 'archetype' and 'bot_score'."""
    d = df.copy()
    hrs = d.active_hours.clip(upper=48)

    # component signals in [0,1]
    breadth = np.clip((np.log10(d.n_mints.clip(lower=1)) - 1) / 2, 0, 1)   # 10..1000 mints
    speed = d.frac_sub5s.fillna(0.0)                                       # snipe fraction
    nonstop = np.clip((hrs - 12) / 24, 0, 1)                               # round-the-clock
    fixed = np.clip((d.modal_size_frac.fillna(0.0) - 0.3) / 0.5, 0, 1)     # fixed size
    regular = np.clip((0.6 - d.iti_cv.fillna(2.0)) / 0.6, 0, 1)            # metronomic cadence
    d["bot_score"] = (0.30 * breadth + 0.25 * speed + 0.20 * nonstop
                      + 0.15 * fixed + 0.10 * regular).clip(0, 1)

    def arch(r):
        # near-certain machine anchors first
        if r.med_entry_lat_s == r.med_entry_lat_s and r.med_entry_lat_s < 1.0 \
                and r.frac_sub5s and r.frac_sub5s > 0.5:
            return "sniper_bot"          # sub-second, same-block
        if r.n_mints >= 500 and r.active_hours >= 36:
            return "spray_bot"           # buys the whole market, never sleeps
        if r.n_mints >= 200 and r.med_entry_lat_s == r.med_entry_lat_s \
                and r.med_entry_lat_s > 30:
            return "follower_bot"        # broad but late — copy/dump machine
        if r.bot_score >= 0.5:
            return "likely_bot"
        if r.n_buys <= 3 and r.n_mints <= 3:
            return "one_off"             # dabbler / human tourist
        return "humanish"

    d["archetype"] = d.apply(arch, axis=1)
    return d


# ── behavioral linkage: wallets that co-buy the same launches in lockstep ─

def cooccurrence_graph(days, wallets, early_secs=60, first_k=40, dt_secs=3.0):
    """Edge weight = number of DISTINCT tokens on which two wallets both bought
    within `early_secs` of launch AND within `dt_secs` of each other. Restricted
    to `wallets` (a set) and the first `first_k` early buyers per token to stay
    tractable. High weight => a coordinated fleet (one operator, or a cartel).

    Returns (edges_df[a,b,weight], per_mint_groups)."""
    t0 = _launch_t0(days)
    # gather early buys per mint: list of (ts, wallet)
    perm = defaultdict(list)
    for d in days:
        p = DATA / f"trades_stream-{d}.jsonl.gz"
        if not p.exists():
            p = DATA / f"trades_stream-{d}.jsonl"
        if not p.exists():
            continue
        for r in _safe(p):
            if r.get("side") != "buy":
                continue
            w = r.get("trader")
            if w not in wallets:
                continue
            m = r.get("mint")
            lt = t0.get(m)
            if lt is None:
                continue
            age = (pd.Timestamp(r["ts"]).value - lt) / 1e9
            if 0 <= age <= early_secs:
                perm[m].append((age, w))

    pair = defaultdict(int)
    for m, lst in perm.items():
        lst.sort()
        lst = lst[:first_k]
        # any two wallets within dt_secs on this token co-occur once
        for i in range(len(lst)):
            ai, wi = lst[i]
            for j in range(i + 1, len(lst)):
                aj, wj = lst[j]
                if aj - ai > dt_secs:
                    break
                if wi != wj:
                    key = (wi, wj) if wi < wj else (wj, wi)
                    pair[key] += 1
    edges = pd.DataFrame([(a, b, w) for (a, b), w in pair.items()],
                         columns=["a", "b", "weight"])
    return edges.sort_values("weight", ascending=False).reset_index(drop=True)


def fleets(edges, min_weight=5):
    """Connected components of the co-buy graph above a weight threshold =
    candidate wallet fleets. Returns list of wallet-sets, largest first."""
    e = edges[edges.weight >= min_weight]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for r in e.itertuples():
        union(r.a, r.b)
    comp = defaultdict(set)
    for w in parent:
        comp[find(w)].add(w)
    return sorted(comp.values(), key=len, reverse=True)
