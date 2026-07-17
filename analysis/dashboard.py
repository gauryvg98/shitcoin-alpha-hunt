"""pump-sniper live dashboard (v3 — pumpapi feed + backfill).

Reads what the processes write — status.json heartbeats, JSONL logs, the frozen
model artifact — and renders a live view. No coupling: this can crash, restart,
or be rewritten without the collectors noticing. Run:

    analysis/.venv/bin/streamlit run analysis/dashboard.py

Architecture reflected here: the pumpapi.io firehose (via the local relay)
feeds sniper + recorder with per-trade events incl. trader wallets; the RPC
tick stream is the independent fallback; replay backfill supplies weeks of
history in the same trades_stream format the model trains on.

Layout, most-relevant first:
  1. Order-flow MODEL forward-test — the current experiment (is there edge?)
  2. Market context — recorder base rates (what any strategy is fighting)
  3. Baseline — the t=0 sniper the model must beat (collapsed)
"""

import glob
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REFRESH_SECS = 15
SHOW_SIGNALS = False  # Telegram layer parked 2026-07-16; flip to re-enable

BLUE, AQUA, YELLOW, VIOLET, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#008300"
REASON_COLORS = {
    "take_profit": BLUE, "stop_loss": VIOLET, "timeout": YELLOW,
    "migrated": AQUA, "no_activity": GREEN,
}

st.set_page_config(page_title="pump-sniper", page_icon="📡", layout="wide")


# ── loaders ──────────────────────────────────────────────────────────────
def read_lines(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass  # historic corruption + torn tails


@st.cache_data(ttl=REFRESH_SECS)
def load(pattern: str, dedupe: str | None = None) -> pd.DataFrame:
    rows = [r for p in sorted(glob.glob(str(DATA / pattern))) for r in read_lines(p)]
    df = pd.DataFrame(rows)
    if dedupe and not df.empty:
        df = df.drop_duplicates(dedupe, keep="first")
    return df


def read_status(name: str) -> dict | None:
    try:
        return json.loads((DATA / name).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def badge(col, label: str, status: dict | None, max_age: float = 30, extra: str = ""):
    if status is None:
        col.error(f"**{label}** — no status")
        return
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(status["ts"])).total_seconds()
    up_h = status.get("uptime_secs", 0) / 3600
    msg = f"**{label}** — live ({age:.0f}s, up {up_h:.1f}h){extra}"
    (col.success if age < max_age else col.error)(
        msg if age < max_age else f"**{label}** — STALE {age/60:.0f}m ago"
    )


def feed_badge(col):
    """pumpapi feed (relay → recorder) liveness, proxied by the freshness of
    today's trades_stream file: it only grows while the whole chain is alive.
    Uses mtime, not content — the file reaches hundreds of MB by day's end."""
    today = f"{datetime.now(timezone.utc):%Y%m%d}"
    path = DATA / f"trades_stream-{today}.jsonl"
    if not path.exists():
        col.warning("**pumpapi feed** — no trades file today")
        return
    age = time.time() - path.stat().st_mtime
    (col.success if age < 60 else col.error)(
        f"**pumpapi feed** — trade {age:.0f}s ago"
        if age < 60 else f"**pumpapi feed** — SILENT {age/60:.0f}m (relay/upstream down?)"
    )


def coverage_table() -> pd.DataFrame:
    """Training-data coverage by day, from file listings (cheap — no parsing).
    Backfilled days are .jsonl.gz (immutable), the live day is plain .jsonl."""
    rows = []
    for p in sorted(glob.glob(str(DATA / "trades_stream-*.jsonl*"))):
        name = Path(p).name
        day = name.split("-")[-1].split(".")[0]
        rows.append({
            "day": f"{day[:4]}-{day[4:6]}-{day[6:]}",
            "source": "backfill" if name.endswith(".gz") else "live",
            "size_mb": round(Path(p).stat().st_size / 1e6, 1),
        })
    return pd.DataFrame(rows)


def model_badge(col, preds: pd.DataFrame):
    """Scorer liveness from the freshest prediction timestamp (it writes no status.json)."""
    art = DATA / "model_latest.joblib"
    if preds.empty or not art.exists():
        col.warning("**model** — no predictions yet")
        return
    last = pd.to_datetime(preds.scored_ts).max()
    age = (datetime.now(timezone.utc) - last).total_seconds()
    (col.success if age < 300 else col.error)(
        f"**model scorer** — last score {age:.0f}s ago"
        if age < 300 else f"**model scorer** — STALE {age/60:.0f}m ago"
    )


def version_table(preds: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Per-version out-of-sample scorecard, built from PREDICTIONS so a new
    version shows up the instant it starts scoring — resolved metrics fill in
    as outcomes land. Legacy pre-versioning rows (NaN) are dropped."""
    if preds.empty or "model_version" not in preds:
        return pd.DataFrame({"(no predictions yet)": []})
    p = preds.dropna(subset=["model_version"]).copy()
    if p.empty:
        return pd.DataFrame({"(no versioned predictions yet)": []})
    p["v"] = p.model_version.astype(int)
    tbl = p.groupby("v").size().rename("scored").to_frame()

    r = res.dropna(subset=["model_version"]).copy() if not res.empty else pd.DataFrame()
    if not r.empty:
        r["v"] = r.model_version.astype(int)
        def _pick_hits(s):
            mask = r.loc[s.index, "pick"]
            return int(s[mask].sum()) if mask.any() else 0

        def _pick_pnl(s):
            mask = r.loc[s.index, "pick"]
            return round(s[mask].mean(), 1) if mask.any() else None

        agg = r.groupby("v").agg(
            resolved=("label", "size"),
            pumps=("label", "sum"),
            picks=("pick", "sum"),
            pick_hits=("label", _pick_hits),
            pick_pnl=("pnl_pct", _pick_pnl),
            base_pnl=("pnl_pct", lambda s: round(s.mean(), 1)),
        )
        tbl = tbl.join(agg)
    for c in ["resolved", "pumps", "picks", "pick_hits"]:
        tbl[c] = tbl.get(c, 0)
    tbl[["resolved", "pumps", "picks", "pick_hits"]] = (
        tbl[["resolved", "pumps", "picks", "pick_hits"]].fillna(0).astype(int)
    )
    tbl["pick_hit"] = tbl.apply(
        lambda row: f"{int(row.pick_hits)}/{int(row.picks)} ({row.pick_hits / row.picks:.0%})"
        if row.picks else "—",
        axis=1,
    )
    # clip: v1's resolved count is inflated by ~145 legacy pre-versioning
    # predictions that default to v1 on resolution — a one-time artifact.
    tbl["pending"] = (tbl.scored - tbl.resolved).clip(lower=0)
    cols = ["scored", "resolved", "pending", "pumps", "picks", "pick_hit", "pick_pnl", "base_pnl"]
    return tbl.reindex(columns=cols)


@st.fragment(run_every=REFRESH_SECS)
def live_view():
    st.title("pump-sniper — paper mode")
    sniper = read_status("sniper_status.json")
    recorder = read_status("recorder_status.json")
    preds_all = load("live_predictions.jsonl")
    preds = preds_all[preds_all.kind == "prediction"] if not preds_all.empty else pd.DataFrame()
    res = preds_all[preds_all.kind == "resolution"] if not preds_all.empty else pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    rec_extra = ""
    if recorder:
        if "trades" in recorder:
            rec_extra += f" · {recorder['trades']:,} trades"
        if "ticks" in recorder:
            rec_extra += f" · {recorder['ticks']:,} rpc ticks"
    badge(c1, "sniper", sniper)
    badge(c2, "recorder", recorder, extra=rec_extra)
    feed_badge(c3)
    model_badge(c4, preds)

    # ══ 1. MODEL FORWARD-TEST ════════════════════════════════════════════════
    st.header("Order-flow model — live forward-test")
    art = DATA / "model_latest.joblib"
    meta = joblib.load(art) if art.exists() else None
    if meta:
        st.caption(
            f"current model **v{meta['version']}** · trained on {meta['n_train']:,} tokens / "
            f"**{meta['n_pumps']} pumps** through {meta['trained_through'][11:16]} UTC · "
            f"retrains every 30 min. Each version is judged only on launches after its "
            f"training cutoff (true out-of-sample)."
        )

    k = st.columns(6)
    k[0].metric("scored (out-of-sample)", len(preds))
    k[1].metric("resolved", len(res))
    if not res.empty:
        picks = res[res.pick]
        n_pumps = int(res.label.sum())
        base = res.pnl_pct.mean()
        k[2].metric("market pumps (all)", f"{n_pumps}", f"{n_pumps / len(res):.1%} base rate")
        if len(picks):
            pick_hits = int(picks.label.sum())
            hit_rate = pick_hits / len(picks)
            k[3].metric(
                "picks that pumped",
                f"{pick_hits}/{len(picks)}",
                f"{hit_rate:.0%} hit rate · {n_pumps / len(res):.1%} base",
            )
            pick_pnl = picks.pnl_pct.mean()
            k[4].metric("model-pick PnL/trade", f"{pick_pnl:+.1f}%", f"{pick_pnl - base:+.1f}% vs base")
        else:
            k[3].metric("picks that pumped", "no picks")
            k[4].metric("model-pick PnL/trade", "no picks")
        k[5].metric("baseline (enter all)", f"{base:+.1f}%")
        st.caption(
            "PnL walks each token’s post-decision trade path: take-profit at **1.5x**, "
            "stop-loss at **0.5x**, else sell at the last print when the 15m window ends "
            "(5% slip + 1% fee each way). Peak≥1.5x (“pumped”) can still be a loser if "
            "price hit the stop first."
        )
        if len(picks) and "exit_reason" in picks.columns:
            by_x = picks.exit_reason.value_counts()
            st.caption(
                "Pick exits: " + " · ".join(f"{k} {v}" for k, v in by_x.items())
            )

    if len(res) < 30 or (not res.empty and res.label.sum() < 8):
        st.warning(
            "⚠️ Forward-test sample still small — the model trains on weeks of backfill, "
            "but the LIVE out-of-sample tally below only accumulates in real time. "
            "Judge the edge on resolved live picks, not on training metrics."
        )

    with st.expander("Training-data coverage (backfill + live)", expanded=False):
        cov = coverage_table()
        if cov.empty:
            st.info("No trades_stream files yet.")
        else:
            st.dataframe(cov, use_container_width=True, hide_index=True)
            st.caption(
                "Backfilled days come from pumpapi replay archives; the live day is "
                "written by the recorder from the same stream (incl. trader wallets). "
                "Retraining picks up new days automatically."
            )

    colL, colR = st.columns(2)
    with colL:
        st.caption("Model version — out-of-sample performance (is it improving?)")
        st.dataframe(version_table(preds, res), use_container_width=True)
        st.caption("A new version appears the moment it starts scoring; its metrics "
                   "fill in as predictions resolve (~17 min each). `pending` = scored "
                   "but not yet resolved.")
    with colR:
        st.caption("Score distribution (live predictions) — is the model discriminating?")
        if not preds.empty:
            st.bar_chart(
                pd.cut(preds.score, [0, .05, .2, .4, .6, .8, 1.0],
                       labels=["0-.05", ".05-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"])
                .value_counts().sort_index().rename("predictions"),
                color=BLUE, height=240,
            )

    if meta and hasattr(meta["model"], "feature_importances_"):
        st.caption("What the current model leans on (feature importance)")
        m = meta["model"]
        imp = pd.Series(m.feature_importances_, index=m.feature_names_in_).sort_values()
        st.bar_chart(imp.rename("importance"), color=AQUA, height=260, horizontal=True)

    # ══ 2. MARKET CONTEXT (recorder) ═════════════════════════════════════════
    st.header("Market context")
    outcomes = load("outcomes-*.jsonl*", dedupe="mint")
    if not outcomes.empty:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("launches recorded", f"{len(outcomes):,}")
        m2.metric("pumped ≥1.5x", f"{(outcomes.peak_vsol_mult >= 1.5).mean():.1%}")
        m3.metric("dead on arrival", f"{(outcomes.n_changes == 0).mean():.1%}")
        m4.metric("graduated", int(outcomes.migrated.sum()))
        buckets = pd.cut(
            outcomes.peak_vsol_mult, [1.0, 1.05, 1.25, 1.5, 2.0, 5.0, float("inf")],
            labels=["~flat", "1.05–1.25x", "1.25–1.5x", "1.5–2x", "2–5x", "5x+"],
        )
        st.bar_chart(buckets.value_counts().sort_index().rename("launches"), color=BLUE, height=200)
    else:
        st.info("No recorder outcomes yet.")

    # ══ 3. BASELINE (t=0 sniper — the control the model must beat) ════════════
    trades = load("trades.jsonl", dedupe="mint")
    if not trades.empty:
        trades["exit_ts"] = pd.to_datetime(trades["exit_ts"])
        trades = trades.sort_values("exit_ts")
    with st.expander("Baseline: naive t=0 sniper (the control group)", expanded=False):
        if trades.empty:
            st.info("No sniper trades yet.")
        else:
            b = st.columns(4)
            b[0].metric("paper PnL (SOL)", f"{trades.pnl_sol.sum():+.1f}")
            b[1].metric("win rate", f"{(trades.pnl_sol > 0).mean():.0%}")
            b[2].metric("closed trades", len(trades))
            if sniper:
                b[3].metric("open now", len(sniper["open_positions"]))
            st.caption("Cumulative paper PnL")
            st.line_chart(trades.set_index("exit_ts").pnl_sol.cumsum().rename("SOL"),
                          color=BLUE, height=220)
            by_reason = (trades.groupby("reason")
                         .agg(total_pnl=("pnl_sol", "sum"), n=("pnl_sol", "size")).reset_index())
            chart = (alt.Chart(by_reason).mark_bar(cornerRadiusEnd=4, height=18).encode(
                x=alt.X("total_pnl:Q", title="total PnL (SOL)"),
                y=alt.Y("reason:N", sort="-x", title=None),
                color=alt.Color("reason:N", scale=alt.Scale(
                    domain=list(REASON_COLORS), range=list(REASON_COLORS.values())), legend=None),
                tooltip=["reason", alt.Tooltip("total_pnl:Q", format="+.2f"), "n"],
            ).properties(height=170))
            st.altair_chart(chart, use_container_width=True)

    if SHOW_SIGNALS:
        render_signals()  # parked; defined below, only called when flag on

    st.caption(
        f"auto-refreshes every {REFRESH_SECS}s · data dir: {DATA} · "
        "feed: pumpapi.io via local relay (RPC ticks as fallback) · "
        "paper mode — no real transactions exist anywhere in this system"
    )


def render_signals():
    st.header("KOL signals (Telegram)")
    sig = load("signals-*.jsonl*")
    if sig.empty:
        st.info("No signals collected yet.")
        return
    sig["ts"] = pd.to_datetime(sig.ts, utc=True)
    st.caption("Calls per channel")
    st.bar_chart(sig.channel.value_counts().rename("calls"), color=BLUE, height=220, horizontal=True)
    report_csv = DATA / "signals_report.csv"
    if report_csv.exists():
        st.dataframe(pd.read_csv(report_csv), use_container_width=True)


live_view()
