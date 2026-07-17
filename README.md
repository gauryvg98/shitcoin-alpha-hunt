# pump-sniper

Paper-trading sniper for Pump.fun launches. **Zero cost, zero risk**: it holds
no keys, sends no transactions, and runs entirely on the free PumpPortal
websocket plus rate-limited public Solana RPC. The point is to collect a week+
of data that answers, before spending anything on infra or capital:

1. **How far behind the chain is free-tier detection?** (`data/latency.jsonl`)
2. **Would the strategy have been profitable at that latency?** (`data/trades.jsonl`)
3. **Do the launch filters actually separate rugs from runners?** (`data/launches.jsonl`)

## Run

```sh
cargo run --release
# or with tuned parameters:
cargo run --release -- --buy-sol 0.25 --take-profit 3.0 --stop-loss 0.4 --max-hold-secs 300
```

`cargo run --release -- --help` lists all knobs (position size, TP/SL,
timeout, dev-buy filters, fee, latency sampling rate, data dir).

## How it works

```
PumpPortal websocket ──► launch source ──► Engine (paper trading) ──► JSONL logs
  subscribeNewToken       (pumpportal.rs)    filters → simulated        launches/
                                             curve fills → exits        trades/latency
                                                   ▲
public RPC ◄── curve poller (poller.rs) ◄── watch/unwatch held mints
           ◄── latency sampler (every Nth launch)
```

- **Detection** (`pumpportal.rs`): free PumpPortal websocket for token
  creations. Note: PumpPortal's *trade* subscriptions are paywalled (funded
  API key required), which is why price tracking doesn't use them.
- **Price tracking** (`poller.rs`): reads every held token's bonding-curve
  account directly from public RPC — `getMultipleAccounts` batches up to 100
  curves per call, so the whole book costs one free request every `--poll-secs`
  (default 3s). Exits therefore run on ~3s-sampled reserves, not per-trade
  events; fine for TP/SL/timeout, and `updates_seen` in trades.jsonl records
  how alive each token's curve was.
- **Fills** (`engine.rs`): buys and sells are simulated against the bonding
  curve's constant-product virtual reserves (x·y=k) from the event stream,
  including the 1% Pump.fun fee — so price impact of the entry is modeled, not
  assumed. Known approximation: the paper buy doesn't move the *real* curve,
  so later reserve updates come from a world where we never traded.
- **Exits**: take-profit on sell-proceeds multiple, stop-loss, max-hold
  timeout, and a no-activity early abort (recorder data showed a token quiet
  in its first minute never pumps — so don't pay 10 minutes of fee drag on it). All closes are logged with PnL and the peak proceeds seen, so
  better exit rules can be evaluated offline against the same data.
- **Latency** (`latency.rs`): every Nth launch, compares local receive time to
  the transaction's on-chain `blockTime`. Second-granularity, so read the
  distribution, not single samples. First live run measured ~0.8–1.7s.

## Interpreting a week of data

- `trades.jsonl` → equity curve and win rate by exit reason. Compare
  `peak_proceeds_sol` against actual exits to see what better exit logic could
  have captured.
- `launches.jsonl` → join rejected launches against what happened next to
  tune the dev-buy filters.
- If PnL is positive at ~1–2s detection latency, paid Geyser gRPC (~sub-100ms)
  only widens the edge — that's the trigger to upgrade infra and implement a
  real execution layer (Jito bundles, priority fees). If it's negative even
  with generous fills, the strategy dies here for free.

## Deploying to a server

`deploy/` has a systemd unit and a setup script for any cheap Ubuntu/Debian
VPS (Oracle Always Free ARM and Hetzner CX22 both work; EU regions get the
best latency to Solana RPC infra). Copy the repo to
`/home/sniper/pump-sniper`, then run `sudo bash deploy/setup.sh` — it creates
an unprivileged user, installs Rust, builds, and enables the service (boot
start + crash restart, logs in journald via
`journalctl -u pump-sniper -f`). Pull `data/*.jsonl` down for analysis with
rsync.

## Upgrade path (not built yet, by design)

1. Swap `pumpportal.rs` for a Yellowstone Geyser gRPC source (same `Event`
   enum — engine unchanged).
2. Add real safety checks via RPC (mint/freeze authority, holder
   concentration, simulated sell).
3. Add a live execution module behind an explicit `--live` flag.
