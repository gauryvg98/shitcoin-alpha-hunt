"""Backfill training data from pumpapi.io historical replay archives.

Streams hourly archives (https://replay.pumpapi.io/YYYY/MM/DD/HH.jsonl.zst,
~400MB each) and distills them into the exact files the live recorder writes,
so the model pipeline consumes backfill and live data identically:

  data/launches_all-YYYYMMDD.jsonl.gz   one line per pump.fun launch
  data/trades_stream-YYYYMMDD.jsonl.gz  every trade in each launch's first
                                        WATCH_SECS, with trader identity

Mirrors the live recorder's design: only trades within a launch's watch window
are kept (that is the dataset definition), and only for launches whose create
we saw. Refuses to write files for today (UTC) so backfill can never collide
with what the live recorder is currently writing.

One semantic difference from live files, by construction: `ts` here is the
CHAIN timestamp, while the live recorder stamps local receive time (typically
<1s later). Fine for feature building; don't use it to measure latency.

Resumable: hours whose output is already marked done in data/backfill_state.json
are skipped.

Usage:
  analysis/.venv/bin/python analysis/backfill_replay.py --hours 24
  analysis/.venv/bin/python analysis/backfill_replay.py --start 2026-07-10 --end 2026-07-15
"""

import argparse
import gzip
import io
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from pathlib import Path

import requests
import zstandard
from urllib3.exceptions import ProtocolError

DATA = Path(__file__).resolve().parent.parent / "data"
STATE_PATH = DATA / "backfill_state.json"
BASE = "https://replay.pumpapi.io"
WATCH_SECS = 1800
# create-events carry these into launches_all (recorder schema)
ARCHIVE_EPOCH = datetime(2026, 4, 18, tzinfo=timezone.utc)


def hour_url(dt):
    return f"{BASE}/{dt:%Y/%m/%d/%H}.jsonl.zst"


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"done_hours": []}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state))


class DayWriters:
    """Append-mode gzip writers keyed by (base, YYYYMMDD)."""

    def __init__(self):
        self.open_files = {}

    def write(self, base, day, rec):
        key = (base, day)
        if key not in self.open_files:
            path = DATA / f"{base}-{day}.jsonl.gz"
            self.open_files[key] = gzip.open(path, "at")
        self.open_files[key].write(json.dumps(rec) + "\n")

    def close(self):
        for f in self.open_files.values():
            f.close()
        self.open_files = {}


def _coalesce(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def _download_hour(dt, creates):
    """Parse one hourly archive into buffered records (no disk writes yet).

    Returns None on 404, else (launch_recs, trade_recs, create_updates).
    Buffering lets us retry a broken download without appending partial junk.

    Schema note: older archives (≈May 2026 and earlier) expose `txType` /
    `solAmount` / `vSolInBondingCurve`; newer ones add `action` /
    `quoteAmount` / `vQuoteInBondingCurve`. We accept both.
    """
    url = hour_url(dt)
    resp = requests.get(url, stream=True, timeout=180)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    dctx = zstandard.ZstdDecompressor()
    reader = io.TextIOWrapper(
        dctx.stream_reader(resp.raw), encoding="utf-8", errors="replace")

    launches, trades = [], []
    create_updates = {}
    # Local view of creates so watch-window trades resolve within the hour
    # even before we commit to the shared map.
    local_creates = dict(creates)
    for line in reader:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("pool") != "pump":
            continue
        # Newer dumps have both; May-era dumps only have txType.
        action = ev.get("action") or ev.get("txType")
        ts_ms = ev.get("timestamp")
        mint = ev.get("mint")
        if not (ts_ms and mint):
            continue
        ts = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        day = f"{ts:%Y%m%d}"
        sol = _coalesce(ev.get("quoteAmount"), ev.get("solAmount")) or 0.0
        vsol = _coalesce(ev.get("vQuoteInBondingCurve"), ev.get("vSolInBondingCurve"))
        mcap = _coalesce(ev.get("marketCapQuote"), ev.get("marketCapSol"))

        if action == "create":
            create_updates[mint] = ts_ms
            local_creates[mint] = ts_ms
            launches.append((day, {
                "ts": ts.isoformat(),
                "mint": mint,
                "curve": ev.get("poolId"),
                "name": ev.get("name"),
                "symbol": ev.get("symbol"),
                "dev_buy_sol": sol,
                "initial_buy_tokens": ev.get("initialBuy"),
                "vsol": vsol,
                "vtokens": ev.get("vTokensInBondingCurve"),
                "market_cap_sol": mcap,
                "pool": "pump",
                "signature": ev.get("signature"),
            }))
        elif action in ("buy", "sell"):
            t0 = local_creates.get(mint)
            if t0 is None or ts_ms - t0 > WATCH_SECS * 1000:
                continue
            traders = ev.get("tradersInvolved") or {}
            trades.append((day, {
                "ts": ts.isoformat(),
                "chain_ts_ms": ts_ms,
                "mint": mint,
                "side": action,
                "delta_sol": sol if action == "buy" else -sol,
                "sol": sol,
                "tokens": ev.get("tokenAmount"),
                "trader": next(iter(traders), None),
                "vsol": vsol,
                "vtokens": ev.get("vTokensInBondingCurve"),
                "price": ev.get("price"),
                "signature": ev.get("signature"),
                "block": ev.get("block"),
            }))
    return launches, trades, create_updates


def process_hour(dt, writers, creates, retries=5):
    """Download one hour with retries; write only on full success."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            result = _download_hour(dt, creates)
            if result is None:
                return None
            launches, trades, create_updates = result
            for day, rec in launches:
                writers.write("launches_all", day, rec)
            for day, rec in trades:
                writers.write("trades_stream", day, rec)
            creates.update(create_updates)
            return len(launches), len(trades)
        except (requests.RequestException, ProtocolError, IncompleteRead, OSError) as e:
            last_err = e
            wait = min(60, 5 * attempt)
            print(f"  {dt:%Y-%m-%d %H}:00 — download failed "
                  f"(attempt {attempt}/{retries}): {e}; retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {dt:%Y-%m-%d %H}:00 after {retries} tries: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, help="backfill the last N complete hours (before today UTC)")
    ap.add_argument("--start", help="start date YYYY-MM-DD (UTC, inclusive)")
    ap.add_argument("--end", help="end date YYYY-MM-DD (UTC, inclusive)")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to sleep between archive hours; continuous "
                         "downloading resets the provider's live websocket "
                         "(observed ~every 3 min), so pausing protects the "
                         "relay feed at the cost of a slower backfill")
    args = ap.parse_args()

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    if args.start and args.end:
        start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) + timedelta(days=1)
    elif args.hours:
        end = today
        start = end - timedelta(hours=args.hours)
    else:
        ap.error("give --hours N or --start/--end")
    # Never touch today's files: the live recorder owns them.
    end = min(end, today)
    start = max(start, ARCHIVE_EPOCH)
    if start >= end:
        sys.exit("nothing to do: window is empty after clamping to [archive epoch, today)")

    hours = []
    h = start.replace(minute=0, second=0, microsecond=0)
    while h < end:
        hours.append(h)
        h += timedelta(hours=1)

    state = load_state()
    done = set(state["done_hours"])
    todo = [h for h in hours if f"{h:%Y-%m-%d %H}" not in done]
    print(f"backfilling {len(todo)} hours ({len(hours) - len(todo)} already done) "
          f"from {hours[0]:%Y-%m-%d %H:00} to {hours[-1]:%Y-%m-%d %H:00} UTC")

    writers = DayWriters()
    creates = {}  # mint -> create ts_ms, shared across consecutive hours
    total_l = total_t = 0
    try:
        for i, h in enumerate(todo):
            t_start = time.time()
            result = process_hour(h, writers, creates)
            if result is None:
                print(f"  {h:%Y-%m-%d %H}:00 — archive missing (404), skipped")
                continue
            nl, nt = result
            total_l += nl
            total_t += nt
            state["done_hours"].append(f"{h:%Y-%m-%d %H}")
            save_state(state)
            print(f"  [{i+1}/{len(todo)}] {h:%Y-%m-%d %H}:00 — {nl} launches, "
                  f"{nt} watch-window trades ({time.time()-t_start:.0f}s)")
            if args.pause:
                time.sleep(args.pause)
            # Trim the create map so memory stays bounded on long runs.
            cutoff = (h + timedelta(hours=1)).timestamp() * 1000 - WATCH_SECS * 1000
            creates = {m: t for m, t in creates.items() if t >= cutoff}
    finally:
        writers.close()
    print(f"\ndone: {total_l} launches, {total_t} trades written into data/ "
          f"(launches_all-*.jsonl.gz, trades_stream-*.jsonl.gz)")


if __name__ == "__main__":
    main()
