//! Market recorder: watches EVERY Pump.fun launch's bonding curve for its
//! first N minutes and records full price paths plus labeled outcomes.
//! Takes no positions, applies no filters — this is the research dataset
//! the strategy work replays against.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use clap::Parser;
use serde_json::json;
use tokio::sync::mpsc;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use pump_sniper::curve::{self, CurveRead};
use pump_sniper::pumpapi;
use pump_sniper::rotate::RotatingLog;
use pump_sniper::ticks::{self, Tick};
use pump_sniper::types::{Event, TradeMsg};

/// Cross-source dedupe: pumpapi reports reserves as SOL floats, RPC ticks as
/// lamport divisions — bit-identity isn't guaranteed. Real trades move vsol
/// by >=1e-6 SOL, so this epsilon loses nothing.
fn same_read(a: &CurveRead, b: &CurveRead) -> bool {
    (a.vsol - b.vsol).abs() <= 1e-6 && (a.vtokens - b.vtokens).abs() <= 1.0
}

#[derive(Parser, Clone, Debug)]
#[command(version, about = "Record every pump.fun launch's curve path")]
struct Cfg {
    /// JSON-RPC endpoint for curve polling.
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    rpc_url: String,

    /// RPC websocket endpoint for the real-time tick stream
    /// (programSubscribe on the pump.fun program).
    #[arg(long, default_value = "wss://api.mainnet-beta.solana.com")]
    ws_url: String,

    /// Local pumpapi relay to consume (the relay binary owns the single
    /// allowed upstream connection).
    #[arg(long, default_value = "ws://127.0.0.1:9500")]
    feed_url: String,

    /// Seconds between polls of the hot set.
    #[arg(long, default_value_t = 5)]
    poll_secs: u64,

    /// How long to watch each launch (seconds).
    #[arg(long, default_value_t = 1800)]
    watch_secs: u64,

    /// Curves unchanged for this long are demoted to the cold tier.
    #[arg(long, default_value_t = 300)]
    cold_after_secs: u64,

    /// Cold-tier curves are polled every Nth tick.
    #[arg(long, default_value_t = 6)]
    cold_every: u64,

    /// Hard cap on concurrently watched curves (drops are logged, never silent).
    #[arg(long, default_value_t = 2000)]
    max_watch: usize,

    /// Directory for JSONL output.
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
}

struct Watch {
    curve_key: String,
    source: &'static str, // "launch" | "signal"
    first_seen: DateTime<Utc>,
    last_change: DateTime<Utc>,
    /// 0.0 for signal-sourced watches until the first successful read.
    initial_vsol: f64,
    last: CurveRead,
    peak_vsol: f64,
    n_changes: u64,
    name: String,
    symbol: String,
    dev_buy_sol: f64,
}

struct Recorder {
    cfg: Cfg,
    started: DateTime<Utc>,
    watches: HashMap<String, Watch>,
    /// curve address → mint, for attributing pushed ticks (the tick stream
    /// only knows account pubkeys). Kept in lockstep with `watches`.
    curve_index: HashMap<String, String>,
    launches_log: RotatingLog,
    snapshots_log: RotatingLog,
    outcomes_log: RotatingLog,
    ticks_log: RotatingLog,
    trades_log: RotatingLog,
    _instance_lock: File,
    // counters for the periodic summary
    n_launches: u64,
    n_snapshots: u64,
    n_ticks: u64,
    n_trades: u64,
    n_outcomes: u64,
    n_dropped: u64,
    n_rpc_errors: u64,
    /// Read offset into watch_requests.jsonl (signals binary appends to it).
    req_offset: u64,
}

impl Recorder {
    fn new(cfg: Cfg) -> Result<Self> {
        std::fs::create_dir_all(&cfg.data_dir)?;
        let lock = File::create(cfg.data_dir.join(".recorder.lock"))?;
        if lock.try_lock().is_err() {
            anyhow::bail!("another recorder instance is already running (refusing to start)");
        }
        let open = |base: &str| -> Result<RotatingLog> {
            RotatingLog::open(&cfg.data_dir, base).with_context(|| format!("opening {base}"))
        };
        Ok(Self {
            launches_log: open("launches_all")?,
            snapshots_log: open("curve_snapshots")?,
            outcomes_log: open("outcomes")?,
            ticks_log: open("ticks")?,
            trades_log: open("trades_stream")?,
            _instance_lock: lock,
            cfg,
            started: Utc::now(),
            watches: HashMap::new(),
            curve_index: HashMap::new(),
            n_launches: 0,
            n_snapshots: 0,
            n_ticks: 0,
            n_trades: 0,
            n_outcomes: 0,
            n_dropped: 0,
            n_rpc_errors: 0,
            req_offset: 0,
        })
    }

    /// Pick up watch requests appended by the signals binary since last tick.
    fn ingest_watch_requests(&mut self) {
        use std::io::{BufRead, BufReader, Seek, SeekFrom};
        let path = self.cfg.data_dir.join("watch_requests.jsonl");
        let Ok(file) = File::open(&path) else { return };
        let mut reader = BufReader::new(file);
        if reader.seek(SeekFrom::Start(self.req_offset)).is_err() {
            return;
        }
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line) {
            if n == 0 {
                break;
            }
            self.req_offset += n as u64;
            if let Ok(req) = serde_json::from_str::<serde_json::Value>(&line) {
                if let (Some(mint), Some(curve)) = (req["mint"].as_str(), req["curve"].as_str()) {
                    if !self.watches.contains_key(mint) && self.watches.len() < self.cfg.max_watch {
                        let now = Utc::now();
                        self.curve_index.insert(curve.to_string(), mint.to_string());
                        self.watches.insert(
                            mint.to_string(),
                            Watch {
                                curve_key: curve.to_string(),
                                source: "signal",
                                first_seen: now,
                                last_change: now,
                                initial_vsol: 0.0,
                                last: CurveRead { vsol: 0.0, vtokens: 0.0, complete: false },
                                peak_vsol: 0.0,
                                n_changes: 0,
                                name: String::new(),
                                symbol: String::new(),
                                dev_buy_sol: 0.0,
                            },
                        );
                        info!("watching {mint} on signal request");
                    }
                }
            }
            line.clear();
        }
    }

    async fn run(
        mut self,
        mut events_rx: mpsc::Receiver<Event>,
        mut ticks_rx: mpsc::Receiver<Tick>,
    ) -> Result<()> {
        let client = reqwest::Client::new();
        let mut tick = tokio::time::interval(Duration::from_secs(self.cfg.poll_secs.max(1)));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut summary = tokio::time::interval(Duration::from_secs(60));
        let mut tick_n: u64 = 0;

        loop {
            tokio::select! {
                ev = events_rx.recv() => match ev {
                    Some(Event::NewToken(msg, at)) => self.on_launch(msg, at),
                    Some(Event::Trade(t)) => self.on_trade(t),
                    // pumpapi migration notice: flag completion so the
                    // window closes with the right label.
                    Some(Event::Curve { mint, complete: true, .. }) => {
                        if let Some(w) = self.watches.get_mut(&mint) {
                            w.last.complete = true;
                        }
                    }
                    Some(_) => {}
                    None => break,
                },
                t = ticks_rx.recv() => match t {
                    Some(t) => self.on_tick(t),
                    None => break,
                },
                _ = tick.tick() => {
                    tick_n += 1;
                    self.ingest_watch_requests();
                    self.poll_due(&client, tick_n).await;
                    self.expire_windows();
                    self.publish_status();
                }
                _ = summary.tick() => info!(
                    "RECORDER — watching: {} | launches: {} trades: {} snapshots: {} ticks: {} outcomes: {} dropped: {} rpc_errors: {}",
                    self.watches.len(), self.n_launches, self.n_trades, self.n_snapshots,
                    self.n_ticks, self.n_outcomes, self.n_dropped, self.n_rpc_errors
                ),
            }
        }
        Ok(())
    }

    /// An executed trade from the pumpapi stream (primary source). Logs the
    /// full trade — including the trader's wallet — for watched mints, and
    /// updates watch state so the RPC tick/poll fallbacks dedupe against it.
    fn on_trade(&mut self, t: TradeMsg) {
        let Some(w) = self.watches.get_mut(&t.mint) else {
            return; // not in our watch set
        };
        let rec = json!({
            "ts": t.recv.to_rfc3339(),
            "chain_ts_ms": t.chain_ts_ms,
            "mint": t.mint,
            "side": if t.is_buy { "buy" } else { "sell" },
            "delta_sol": if t.is_buy { t.sol } else { -t.sol },
            "sol": t.sol,
            "tokens": t.tokens,
            "trader": t.trader,
            "vsol": t.vsol,
            "vtokens": t.vtokens,
            "price": t.price,
            "signature": t.signature,
            "block": t.block,
        });
        let _ = self.trades_log.append(&rec);
        self.n_trades += 1;

        if t.vtokens <= 0.0 {
            return;
        }
        if w.initial_vsol == 0.0 {
            w.initial_vsol = t.vsol; // signal-sourced: baseline = first read
        }
        let read = CurveRead { vsol: t.vsol, vtokens: t.vtokens, complete: false };
        if same_read(&read, &w.last) {
            return; // RPC tick beat us to this state
        }
        w.last = read;
        w.last_change = t.recv;
        w.n_changes += 1;
        if t.vsol > w.peak_vsol {
            w.peak_vsol = t.vsol;
        }
        let snap = json!({
            "ts": t.recv.to_rfc3339(),
            "mint": t.mint,
            "vsol": t.vsol,
            "vtokens": t.vtokens,
            "complete": false,
        });
        let _ = self.snapshots_log.append(&snap);
        self.n_snapshots += 1;
    }

    /// A pushed bonding-curve write from the RPC websocket tick stream
    /// (independent fallback). The stream is global (every pump.fun token);
    /// only watched curves are recorded. Updates the same watch state as
    /// the pumpapi source, so whichever feed is faster wins and the other
    /// dedupes.
    fn on_tick(&mut self, t: Tick) {
        let Some(mint) = self.curve_index.get(&t.curve) else {
            return; // not in our watch set
        };
        let mint = mint.clone();
        let Some(w) = self.watches.get_mut(&mint) else {
            return;
        };
        let r = t.read;
        if r.vtokens <= 0.0 {
            if r.complete {
                w.last.complete = true;
            }
            return;
        }
        if w.initial_vsol == 0.0 {
            w.initial_vsol = r.vsol; // signal-sourced: baseline = first read
        }
        if same_read(&r, &w.last) {
            return; // duplicate push, or the pumpapi feed already saw this state
        }
        // Reserve delta = the trade's inferred side and size: vsol up means a
        // buy of that many SOL. Aggregates only if pushes were missed.
        let delta_sol = r.vsol - w.last.vsol;
        w.last = r;
        w.last_change = t.ts;
        w.n_changes += 1;
        if r.vsol > w.peak_vsol {
            w.peak_vsol = r.vsol;
        }
        let rec = json!({
            "ts": t.ts.to_rfc3339(),
            "mint": mint,
            "vsol": r.vsol,
            "vtokens": r.vtokens,
            "delta_sol": delta_sol,
            "complete": r.complete,
        });
        let _ = self.ticks_log.append(&rec);
        self.n_ticks += 1;
        // Mirror into snapshots so path-based analysis keeps working, at
        // tick resolution instead of poll resolution.
        let snap = json!({
            "ts": t.ts.to_rfc3339(),
            "mint": mint,
            "vsol": r.vsol,
            "vtokens": r.vtokens,
            "complete": r.complete,
        });
        let _ = self.snapshots_log.append(&snap);
        self.n_snapshots += 1;
    }

    fn on_launch(&mut self, msg: pump_sniper::types::PumpMsg, at: DateTime<Utc>) {
        let (Some(mint), Some(curve_key)) = (msg.mint.clone(), msg.bonding_curve_key.clone())
        else {
            return;
        };
        let (Some(vsol), Some(vtokens)) =
            (msg.v_sol_in_bonding_curve, msg.v_tokens_in_bonding_curve)
        else {
            return;
        };
        self.n_launches += 1;

        let rec = json!({
            "ts": at.to_rfc3339(),
            "mint": mint,
            "curve": curve_key,
            "name": msg.name,
            "symbol": msg.symbol,
            "dev_buy_sol": msg.sol_amount,
            "initial_buy_tokens": msg.initial_buy,
            "vsol": vsol,
            "vtokens": vtokens,
            "market_cap_sol": msg.market_cap_sol,
            "pool": msg.pool,
            "signature": msg.signature,
        });
        let _ = self.launches_log.append(&rec);

        if self.watches.len() >= self.cfg.max_watch {
            // Never truncate silently — dropped mints make the dataset biased
            // toward quiet hours, and analysis must know that.
            self.n_dropped += 1;
            warn!("watch set full ({}), dropping {mint}", self.cfg.max_watch);
            return;
        }
        self.curve_index.insert(curve_key.clone(), mint.clone());
        self.watches.insert(
            mint,
            Watch {
                curve_key,
                source: "launch",
                first_seen: at,
                last_change: at,
                initial_vsol: vsol,
                last: CurveRead { vsol, vtokens, complete: false },
                peak_vsol: vsol,
                n_changes: 0,
                name: msg.name.unwrap_or_default(),
                symbol: msg.symbol.unwrap_or_default(),
                dev_buy_sol: msg.sol_amount.unwrap_or(0.0),
            },
        );
    }

    async fn poll_due(&mut self, client: &reqwest::Client, tick_n: u64) {
        let now = Utc::now();
        let cold_cutoff = chrono::Duration::seconds(self.cfg.cold_after_secs as i64);
        let due: Vec<(String, String)> = self
            .watches
            .iter()
            .filter(|(_, w)| {
                let cold = now - w.last_change > cold_cutoff;
                !cold || tick_n % self.cfg.cold_every == 0
            })
            .map(|(m, w)| (m.clone(), w.curve_key.clone()))
            .collect();

        for chunk in due.chunks(100) {
            let keys: Vec<&str> = chunk.iter().map(|(_, c)| c.as_str()).collect();
            let reads = match curve::fetch_many(client, &self.cfg.rpc_url, &keys).await {
                Ok(r) => r,
                Err(e) => {
                    self.n_rpc_errors += 1;
                    warn!("poll failed ({} keys): {e}", keys.len());
                    // Back off for the rest of this tick; next tick retries.
                    break;
                }
            };
            let ts = Utc::now();
            for ((mint, _), read) in chunk.iter().zip(reads) {
                let Some(r) = read else { continue };
                let Some(w) = self.watches.get_mut(mint) else { continue };
                if r.vtokens <= 0.0 {
                    // Zero reserves + complete = graduated before we started
                    // watching; expire_windows labels it. Otherwise unreadable.
                    if r.complete {
                        w.last.complete = true;
                    }
                    continue;
                }
                if w.initial_vsol == 0.0 {
                    w.initial_vsol = r.vsol; // signal-sourced: baseline = first read
                }
                if same_read(&r, &w.last) {
                    continue;
                }
                w.last = r;
                w.last_change = ts;
                w.n_changes += 1;
                if r.vsol > w.peak_vsol {
                    w.peak_vsol = r.vsol;
                }
                let rec = json!({
                    "ts": ts.to_rfc3339(),
                    "mint": mint,
                    "vsol": r.vsol,
                    "vtokens": r.vtokens,
                    "complete": r.complete,
                });
                let _ = self.snapshots_log.append(&rec);
                self.n_snapshots += 1;
            }
        }
    }

    fn publish_status(&self) {
        let now = Utc::now();
        let snapshot = json!({
            "ts": now.to_rfc3339(),
            "uptime_secs": (now - self.started).num_seconds(),
            "watching": self.watches.len(),
            "launches": self.n_launches,
            "trades": self.n_trades,
            "snapshots": self.n_snapshots,
            "ticks": self.n_ticks,
            "outcomes": self.n_outcomes,
            "dropped": self.n_dropped,
            "rpc_errors": self.n_rpc_errors,
        });
        if let Err(e) = pump_sniper::status::write(&self.cfg.data_dir, "recorder_status.json", &snapshot) {
            warn!("status write failed: {e}");
        }
    }

    fn expire_windows(&mut self) {
        let now = Utc::now();
        let window = chrono::Duration::seconds(self.cfg.watch_secs as i64);
        let done: Vec<String> = self
            .watches
            .iter()
            .filter(|(_, w)| w.last.complete || now - w.first_seen > window)
            .map(|(m, _)| m.clone())
            .collect();
        for mint in done {
            let w = self.watches.remove(&mint).unwrap();
            self.curve_index.remove(&w.curve_key);
            let rec = json!({
                "mint": mint,
                "name": w.name,
                "symbol": w.symbol,
                "dev_buy_sol": w.dev_buy_sol,
                "first_seen": w.first_seen.to_rfc3339(),
                "watched_secs": (now - w.first_seen).num_seconds(),
                "initial_vsol": w.initial_vsol,
                "final_vsol": w.last.vsol,
                "final_vtokens": w.last.vtokens,
                "peak_vsol": w.peak_vsol,
                "source": w.source,
                "ended": if w.last.complete && w.initial_vsol == 0.0 {
                    "already_graduated" // called after leaving the curve; needs the AMM pool reader
                } else if w.last.complete {
                    "migrated"
                } else {
                    "window_end"
                },
                // Crude pump magnitude: peak SOL inflow relative to start.
                "peak_vsol_mult": if w.initial_vsol > 0.0 { w.peak_vsol / w.initial_vsol } else { 1.0 },
                "n_changes": w.n_changes,
                "migrated": w.last.complete,
            });
            let _ = self.outcomes_log.append(&rec);
            self.n_outcomes += 1;
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = Cfg::parse();
    info!(
        "recorder starting — watch {}s per launch, tick stream + fallback poll every {}s (cold: every {} ticks), data in {}",
        cfg.watch_secs,
        cfg.poll_secs,
        cfg.cold_every,
        cfg.data_dir.display()
    );

    // Global pump.fun trade flow peaks well above poll volume; size for bursts.
    let (events_tx, events_rx) = mpsc::channel(8192);
    let (ticks_tx, ticks_rx) = mpsc::channel(8192);
    // Primary: pumpapi via the local relay (launches + trades with trader
    // identity). Fallback: RPC programSubscribe ticks + the batched poller.
    tokio::spawn(pumpapi::run(cfg.feed_url.clone(), events_tx));
    tokio::spawn(ticks::run(cfg.ws_url.clone(), ticks_tx));
    Recorder::new(cfg)?.run(events_rx, ticks_rx).await
}
