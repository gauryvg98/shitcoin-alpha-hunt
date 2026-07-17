"""Shared order-flow features + paper-trade simulation.

Feature extraction is used by tick_model.py and live_scorer.py.
Fills prefer constant-product bonding-curve math (same as the Rust sniper)
when virtual reserves are available; flat % slippage is the fallback.
"""

import numpy as np

T_DECIDE = 120          # decision moment, seconds after launch
HORIZON = 15 * 60       # judge the move within this window after T
PUMP = 1.5              # default label / take-profit mark multiple
STOP_LOSS = 0.5         # default stop-loss mark multiple (None to disable)
FEE = 0.01              # pump.fun fee each way
BUY_SOL = 0.5           # default paper size (matches sniper default)
# Flat-slip fallback when reserves are missing (legacy / no_path).
FLAT_SLIP = 0.05

FEATURES = ["n_trades", "buy_ratio", "net_inflow", "buy_vol", "sell_vol",
            "vol_imbalance", "mean_size", "max_size", "large_frac", "accel",
            "m2", "dev_buy"]

# Bump when fill math changes so day caches rebuild.
SIM_VERSION = "curve_v1"


def features_at_decision(tick_df, t0, vsol0, p0, dev_buy):
    """tick_df: this mint's ticks (columns ts[datetime], delta_sol, vsol, price),
    or None. Returns (feature_dict, p_enter). Uses only ticks at/under T_DECIDE."""
    empty = dict(n_trades=0, buy_ratio=0.0, net_inflow=0.0, buy_vol=0.0,
                 sell_vol=0.0, vol_imbalance=0.0, mean_size=0.0, max_size=0.0,
                 large_frac=0.0, accel=0.0, m2=1.0, dev_buy=dev_buy)
    if tick_df is None or tick_df.empty:
        return empty, p0
    age = (tick_df.ts - t0).dt.total_seconds()
    pre = tick_df[age <= T_DECIDE]
    if pre.empty:
        return empty, p0
    d = pre.delta_sol
    buys, sells = d[d > 0], d[d < 0]
    bv, sv = buys.sum(), -sells.sum()
    age_pre = age[age <= T_DECIDE]
    early = int((age_pre <= 60).sum())
    recent = int(((age_pre > 60) & (age_pre <= T_DECIDE)).sum())
    f = dict(
        n_trades=len(pre),
        buy_ratio=len(buys) / len(pre),
        net_inflow=float(d.sum()),
        buy_vol=float(bv),
        sell_vol=float(sv),
        vol_imbalance=float((bv - sv) / (bv + sv)) if (bv + sv) > 0 else 0.0,
        mean_size=float(d.abs().mean()),
        max_size=float(d.abs().max()),
        large_frac=float((d.abs() >= 0.5).mean()),
        accel=recent - early,
        m2=float(pre.vsol.iloc[-1] / vsol0),
        dev_buy=dev_buy,
    )
    return f, float(pre.price.iloc[-1])


# ── bonding-curve fills (x * y = k), matching src/engine.rs ───────────────

def buy_on_curve(vsol, vtokens, sol_gross, fee=FEE):
    """Market-buy `sol_gross` SOL. Fee comes out of the input.
    Returns (tokens_out, sol_spent) or (0, 0) if the curve is unusable."""
    if vsol <= 0 or vtokens <= 0 or sol_gross <= 0:
        return 0.0, 0.0
    sol_in = sol_gross * (1.0 - fee)
    if sol_in <= 0:
        return 0.0, 0.0
    k = vsol * vtokens
    tokens_out = vtokens - k / (vsol + sol_in)
    if tokens_out <= 0:
        return 0.0, 0.0
    return float(tokens_out), float(sol_gross)


def sell_on_curve(vsol, vtokens, tokens, fee=FEE):
    """Market-sell `tokens` into the curve. Fee comes out of the output.
    Returns SOL proceeds (net of fee)."""
    if vsol <= 0 or vtokens <= 0 or tokens <= 0:
        return 0.0
    k = vsol * vtokens
    sol_out = vsol - k / (vtokens + tokens)
    if sol_out <= 0:
        return 0.0
    return float(sol_out * (1.0 - fee))


def entry_impact_pct(vsol, vtokens, buy_sol=BUY_SOL, fee=FEE):
    """How much worse our buy fill is vs the pre-trade mid (percent)."""
    if vsol <= 0 or vtokens <= 0:
        return float("nan")
    mid = vsol / vtokens
    tokens, spent = buy_on_curve(vsol, vtokens, buy_sol, fee)
    if tokens <= 0:
        return float("nan")
    avg = spent / tokens
    return (avg / mid - 1.0) * 100


def simulate_trade(
    path,
    *,
    p_enter=None,
    vsol_enter=None,
    vtokens_enter=None,
    buy_sol=BUY_SOL,
    take_profit=PUMP,
    stop_loss=STOP_LOSS,
    fee=FEE,
    flat_slip=FLAT_SLIP,
):
    """Paper-trade one token from the decision moment.

    `path` — chronological post-decision prints. Prefer a DataFrame/list of
    dicts with `price`, `vsol`, `vtokens`. A bare price array falls back to
    flat slippage (legacy).

    Triggers use the mark multiple vs `p_enter` (pre-buy mid). Fills use the
    bonding curve at that print when reserves are present — so a 0.5 SOL buy
    into a thin curve pays real impact, and the sell does too.

    `stop_loss=None` disables the stop (hold to TP or timeout).

    Returns dict: pnl_pct, exit_reason, exit_mult, fut_max, entry_impact_pct,
    tokens, cost_sol, proceeds_sol.
    """
    bad = dict(pnl_pct=-100.0, exit_reason="bad_entry", exit_mult=0.0,
               fut_max=1.0, entry_impact_pct=float("nan"),
               tokens=0.0, cost_sol=0.0, proceeds_sol=0.0)

    rows = _normalize_path(path)
    # Resolve entry mid + reserves
    if vsol_enter and vtokens_enter and vsol_enter > 0 and vtokens_enter > 0:
        mid0 = vsol_enter / vtokens_enter
    elif p_enter and p_enter > 0:
        mid0 = float(p_enter)
        vsol_enter = vtokens_enter = None
    else:
        return bad

    use_curve = vsol_enter is not None and vtokens_enter is not None
    if use_curve:
        tokens, cost = buy_on_curve(vsol_enter, vtokens_enter, buy_sol, fee)
        if tokens <= 0:
            return bad
        impact = entry_impact_pct(vsol_enter, vtokens_enter, buy_sol, fee)
    else:
        # Flat-slip fallback: pay mid*(1+slip)*(1+fee) effectively via cost basis
        cost = buy_sol
        tokens = buy_sol / (mid0 * (1 + flat_slip) * (1 + fee))
        impact = flat_slip * 100

    if not rows:
        # No path: try to dump back into entry reserves (round-trip + fees),
        # else flat-slip forced exit.
        if use_curve:
            proceeds = sell_on_curve(vsol_enter, vtokens_enter, tokens, fee)
            reason = "no_path"
        else:
            proceeds = tokens * mid0 * (1 - flat_slip) * (1 - fee)
            reason = "no_path"
        pnl = (proceeds / cost - 1.0) * 100 if cost > 0 else -100.0
        return dict(pnl_pct=float(pnl), exit_reason=reason,
                    exit_mult=float(proceeds / (tokens * mid0)) if tokens and mid0 else 0.0,
                    fut_max=1.0, entry_impact_pct=float(impact),
                    tokens=float(tokens), cost_sol=float(cost),
                    proceeds_sol=float(proceeds))

    prices = np.array([r["price"] for r in rows], dtype=float)
    mults = prices / mid0
    fut_max = float(np.nanmax(mults)) if mults.size else 1.0

    def _fill_at(i):
        r = rows[i]
        if use_curve and r.get("vsol") and r.get("vtokens"):
            return sell_on_curve(r["vsol"], r["vtokens"], tokens, fee), "curve"
        # flat fallback at this mark
        return tokens * r["price"] * (1 - flat_slip) * (1 - fee), "flat"

    exit_i = None
    reason = None
    for i, m in enumerate(mults):
        if not np.isfinite(m):
            continue
        if take_profit is not None and m >= take_profit:
            # Require a little mark overshoot only in flat mode; curve fill
            # already embeds impact so trigger at the TP mark itself.
            if use_curve or m >= take_profit * (1 + flat_slip):
                exit_i, reason = i, "take_profit"
                break
        if stop_loss is not None and m <= stop_loss:
            exit_i, reason = i, "stop_loss"
            break
    if exit_i is None:
        exit_i, reason = len(rows) - 1, "timeout"

    proceeds, _ = _fill_at(exit_i)
    pnl = (proceeds / cost - 1.0) * 100 if cost > 0 else -100.0
    exit_mult = float(prices[exit_i] / mid0) if mid0 > 0 else 0.0
    return dict(
        pnl_pct=float(pnl), exit_reason=reason, exit_mult=exit_mult,
        fut_max=fut_max, entry_impact_pct=float(impact),
        tokens=float(tokens), cost_sol=float(cost), proceeds_sol=float(proceeds),
    )


def simulate_exit(p_enter, prices, **kwargs):
    """Backward-compatible wrapper (price path only → flat-slip fills)."""
    return simulate_trade(prices, p_enter=p_enter, **kwargs)


def paper_pnl_pct(p_enter, prices, **kwargs):
    return simulate_trade(prices, p_enter=p_enter, **kwargs)["pnl_pct"]


def _normalize_path(path):
    if path is None:
        return []
    # pandas DataFrame
    if hasattr(path, "iterrows") and hasattr(path, "columns"):
        cols = set(path.columns)
        out = []
        for _, r in path.iterrows():
            px = r["price"] if "price" in cols else np.nan
            if not np.isfinite(px) or px <= 0:
                if "vsol" in cols and "vtokens" in cols and r["vtokens"] > 0:
                    px = float(r["vsol"] / r["vtokens"])
                else:
                    continue
            rec = {"price": float(px)}
            if "vsol" in cols and "vtokens" in cols:
                rec["vsol"] = float(r["vsol"])
                rec["vtokens"] = float(r["vtokens"])
            out.append(rec)
        return out
    # list of dicts
    if len(path) and isinstance(path[0], dict):
        return [r for r in path if r.get("price", 0) and np.isfinite(r["price"])]
    # bare price array
    arr = np.asarray(path, dtype=float)
    return [{"price": float(p)} for p in arr if np.isfinite(p) and p > 0]
