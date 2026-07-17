use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;

/// Append one JSON record as a single write() syscall. `writeln!` issues one
/// write per format fragment, which interleaves if anything else ever appends
/// to the same file — a whole-line write with O_APPEND stays atomic.
fn append_line(file: &mut File, rec: &serde_json::Value) -> std::io::Result<()> {
    let mut line = rec.to_string();
    line.push('\n');
    file.write_all(line.as_bytes())
}
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde_json::json;
use tokio::sync::mpsc::{Receiver, Sender};
use tracing::{info, warn};

use crate::config::Cfg;
use pump_sniper::types::{Cmd, Event, PumpMsg};

/// An open paper position on a bonding-curve token.
///
/// Fills are simulated against the constant-product virtual reserves
/// (x*y=k) reported by trade events. Approximation: our paper buy does not
/// actually move the real curve, so reserves from subsequent trade events
/// reflect a world where we never traded. For small position sizes relative
/// to curve depth this error is minor, and it errs pessimistic on exits.
struct Position {
    mint: String,
    symbol: String,
    name: String,
    entry_time: DateTime<Utc>,
    tokens: f64,
    cost_sol: f64,
    entry_price: f64,
    vsol: f64,
    vtokens: f64,
    /// Last reserves as observed on-chain (no simulated buy), used to count
    /// real market activity. Comparing against `vsol`/`vtokens` would count a
    /// phantom first update, since our paper buy never hit the real curve.
    obs_vsol: f64,
    obs_vtokens: f64,
    peak_net: f64,
    updates_seen: u64,
}

impl Position {
    /// Net SOL we'd receive selling the whole position into the current curve.
    fn net_proceeds(&self, fee: f64) -> f64 {
        let k = self.vsol * self.vtokens;
        let gross = self.vsol - k / (self.vtokens + self.tokens);
        gross * (1.0 - fee)
    }
}

#[derive(Default)]
struct Stats {
    launches_seen: u64,
    accepted: u64,
    closed: u64,
    wins: u64,
    total_pnl_sol: f64,
}

pub struct Engine {
    cfg: Cfg,
    fee: f64,
    started: DateTime<Utc>,
    positions: HashMap<String, Position>,
    stats: Stats,
    cmd_tx: Sender<Cmd>,
    latency_tx: Sender<(String, i64)>,
    launches_log: File,
    trades_log: File,
    /// Held for the process lifetime; the OS lock prevents a second
    /// instance from interleaving writes into the same data files.
    _instance_lock: File,
}

impl Engine {
    pub fn new(cfg: Cfg, cmd_tx: Sender<Cmd>, latency_tx: Sender<(String, i64)>) -> Result<Self> {
        std::fs::create_dir_all(&cfg.data_dir)?;
        let lock = File::create(cfg.data_dir.join(".lock"))?;
        if lock.try_lock().is_err() {
            anyhow::bail!(
                "another pump-sniper instance is already writing to {} — \
                 running two corrupts the JSONL logs (refusing to start)",
                cfg.data_dir.display()
            );
        }
        let open = |name: &str| -> Result<File> {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(cfg.data_dir.join(name))
                .with_context(|| format!("opening {name}"))
        };
        Ok(Self {
            fee: cfg.fee_bps as f64 / 10_000.0,
            started: Utc::now(),
            launches_log: open("launches.jsonl")?,
            trades_log: open("trades.jsonl")?,
            _instance_lock: lock,
            cfg,
            positions: HashMap::new(),
            stats: Stats::default(),
            cmd_tx,
            latency_tx,
        })
    }

    pub async fn run(mut self, mut events_rx: Receiver<Event>) -> Result<()> {
        let mut tick = tokio::time::interval(Duration::from_secs(5));
        let mut summary = tokio::time::interval(Duration::from_secs(60));
        loop {
            tokio::select! {
                ev = events_rx.recv() => match ev {
                    Some(Event::NewToken(msg, at)) => self.on_new_token(msg, at).await,
                    Some(Event::Curve { mint, vsol, vtokens, complete }) =>
                        self.on_curve(mint, vsol, vtokens, complete).await,
                    // A pumpapi trade is a real-time curve update for held
                    // positions (trades only exist pre-migration).
                    Some(Event::Trade(t)) =>
                        self.on_curve(t.mint, t.vsol, t.vtokens, false).await,
                    None => break,
                },
                _ = tick.tick() => {
                    self.check_timeouts().await;
                    self.publish_status();
                }
                _ = summary.tick() => self.log_summary(),
            }
        }
        Ok(())
    }

    async fn on_new_token(&mut self, msg: PumpMsg, at: DateTime<Utc>) {
        self.stats.launches_seen += 1;

        // Periodically sample detection latency against on-chain block time.
        if self.stats.launches_seen % self.cfg.latency_sample_every == 0 {
            if let Some(sig) = msg.signature.clone() {
                let _ = self.latency_tx.try_send((sig, at.timestamp_millis()));
            }
        }

        let mint = match msg.mint.clone() {
            Some(m) => m,
            None => return,
        };
        let dev_buy = msg.sol_amount.unwrap_or(0.0);
        let reject_reason = self.filter(&msg, dev_buy);
        let accepted = reject_reason.is_none();

        let rec = json!({
            "ts": at.to_rfc3339(),
            "mint": mint,
            "name": msg.name,
            "symbol": msg.symbol,
            "dev_buy_sol": dev_buy,
            "market_cap_sol": msg.market_cap_sol,
            "accepted": accepted,
            "reject_reason": reject_reason,
        });
        let _ = append_line(&mut self.launches_log, &rec);

        let Some(reason) = reject_reason else {
            self.open_position(msg, mint, at).await;
            return;
        };
        tracing::debug!("rejected {mint}: {reason}");
    }

    /// Returns None if the launch passes all filters, else the reject reason.
    fn filter(&self, msg: &PumpMsg, dev_buy: f64) -> Option<&'static str> {
        if msg.pool.as_deref() != Some("pump") {
            return Some("not_pump_pool");
        }
        if self.positions.len() >= self.cfg.max_positions {
            return Some("max_positions");
        }
        if msg.v_sol_in_bonding_curve.is_none() || msg.v_tokens_in_bonding_curve.is_none() {
            return Some("missing_reserves");
        }
        if msg.bonding_curve_key.is_none() {
            return Some("missing_curve_key");
        }
        if dev_buy < self.cfg.min_dev_buy_sol {
            return Some("dev_buy_too_small");
        }
        if dev_buy > self.cfg.max_dev_buy_sol {
            return Some("dev_buy_too_large");
        }
        None
    }

    async fn open_position(&mut self, msg: PumpMsg, mint: String, at: DateTime<Utc>) {
        let vsol = msg.v_sol_in_bonding_curve.unwrap();
        let vtokens = msg.v_tokens_in_bonding_curve.unwrap();
        let curve = msg.bonding_curve_key.clone().unwrap();

        // Simulated buy against the constant-product curve.
        let k = vsol * vtokens;
        let sol_in = self.cfg.buy_sol * (1.0 - self.fee);
        let tokens_out = vtokens - k / (vsol + sol_in);
        if tokens_out <= 0.0 {
            return;
        }
        let entry_price = sol_in / tokens_out;

        let pos = Position {
            mint: mint.clone(),
            symbol: msg.symbol.unwrap_or_default(),
            name: msg.name.unwrap_or_default(),
            entry_time: at,
            tokens: tokens_out,
            cost_sol: self.cfg.buy_sol,
            entry_price,
            vsol: vsol + sol_in,
            vtokens: vtokens - tokens_out,
            obs_vsol: vsol,
            obs_vtokens: vtokens,
            peak_net: 0.0,
            updates_seen: 0,
        };
        info!(
            "OPEN  {} ({}) — {:.4} SOL for {:.0} tokens @ {:.3e} SOL/token",
            pos.symbol, mint, pos.cost_sol, pos.tokens, entry_price
        );
        self.stats.accepted += 1;
        self.positions.insert(mint.clone(), pos);
        let _ = self.cmd_tx.send(Cmd::Watch { mint, curve }).await;
    }

    async fn on_curve(&mut self, mint: String, vsol: f64, vtokens: f64, complete: bool) {
        let Some(pos) = self.positions.get_mut(&mint) else {
            return;
        };
        // Graduation zeroes the curve's reserves; keep the last real price so
        // the migrated close values the position at its final curve state,
        // not at zero.
        if vtokens > 0.0 && vsol > 0.0 {
            // Epsilon compare: the entry baseline comes from PumpPortal's floats,
            // polls from our own lamport division — bit-identity isn't guaranteed.
            // Real trades move vsol by >=1e-6 SOL, so this loses nothing.
            if (vsol - pos.obs_vsol).abs() > 1e-6 || (vtokens - pos.obs_vtokens).abs() > 1.0 {
                pos.updates_seen += 1;
                pos.obs_vsol = vsol;
                pos.obs_vtokens = vtokens;
            }
            pos.vsol = vsol;
            pos.vtokens = vtokens;
        }
        let net = pos.net_proceeds(self.fee);
        if net > pos.peak_net {
            pos.peak_net = net;
        }

        let cost = pos.cost_sol;
        if complete {
            // Curve completed: the token graduated off the bonding curve.
            // Our sell-into-curve model no longer applies; close at the
            // final curve state and count it as a (successful) migration.
            self.close(&mint, "migrated").await;
        } else if net >= cost * self.cfg.take_profit {
            self.close(&mint, "take_profit").await;
        } else if net <= cost * self.cfg.stop_loss {
            self.close(&mint, "stop_loss").await;
        }
    }

    async fn check_timeouts(&mut self) {
        let now = Utc::now();
        let due: Vec<(String, &'static str)> = self
            .positions
            .values()
            .filter_map(|p| {
                let age = (now - p.entry_time).num_seconds().max(0) as u64;
                if age > self.cfg.max_hold_secs {
                    Some((p.mint.clone(), "timeout"))
                } else if self.cfg.early_abort_secs > 0
                    && age > self.cfg.early_abort_secs
                    && p.updates_seen == 0
                {
                    Some((p.mint.clone(), "no_activity"))
                } else {
                    None
                }
            })
            .collect();
        for (mint, reason) in due {
            self.close(&mint, reason).await;
        }
    }

    async fn close(&mut self, mint: &str, reason: &str) {
        let Some(pos) = self.positions.remove(mint) else {
            return;
        };
        let proceeds = pos.net_proceeds(self.fee);
        let pnl = proceeds - pos.cost_sol;
        let now = Utc::now();
        let rec = json!({
            "mint": pos.mint,
            "symbol": pos.symbol,
            "name": pos.name,
            "entry_ts": pos.entry_time.to_rfc3339(),
            "exit_ts": now.to_rfc3339(),
            "hold_secs": (now - pos.entry_time).num_seconds(),
            "reason": reason,
            "cost_sol": pos.cost_sol,
            "proceeds_sol": proceeds,
            "pnl_sol": pnl,
            "pnl_pct": pnl / pos.cost_sol * 100.0,
            "peak_proceeds_sol": pos.peak_net,
            "entry_price": pos.entry_price,
            "updates_seen": pos.updates_seen,
        });
        if let Err(e) = append_line(&mut self.trades_log, &rec) {
            warn!("failed writing trade log: {e}");
        }

        self.stats.closed += 1;
        self.stats.total_pnl_sol += pnl;
        if pnl > 0.0 {
            self.stats.wins += 1;
        }
        info!(
            "CLOSE {} ({}) — {} after {}s: {:+.4} SOL ({:+.1}%)",
            pos.symbol,
            mint,
            reason,
            (now - pos.entry_time).num_seconds(),
            pnl,
            pnl / pos.cost_sol * 100.0
        );
        let _ = self.cmd_tx.send(Cmd::Unwatch { mint: mint.to_string() }).await;
    }

    fn publish_status(&self) {
        let now = Utc::now();
        let positions: Vec<serde_json::Value> = self
            .positions
            .values()
            .map(|p| {
                json!({
                    "mint": p.mint,
                    "symbol": p.symbol,
                    "entry_ts": p.entry_time.to_rfc3339(),
                    "cost_sol": p.cost_sol,
                    "net_now_sol": p.net_proceeds(self.fee),
                    "peak_net_sol": p.peak_net,
                    "updates_seen": p.updates_seen,
                })
            })
            .collect();
        let s = &self.stats;
        let snapshot = json!({
            "ts": now.to_rfc3339(),
            "uptime_secs": (now - self.started).num_seconds(),
            "stats": {
                "launches_seen": s.launches_seen,
                "accepted": s.accepted,
                "closed": s.closed,
                "wins": s.wins,
                "total_pnl_sol": s.total_pnl_sol,
            },
            "open_positions": positions,
        });
        if let Err(e) = pump_sniper::status::write(&self.cfg.data_dir, "sniper_status.json", &snapshot) {
            warn!("status write failed: {e}");
        }
    }

    fn log_summary(&self) {
        let s = &self.stats;
        let win_rate = if s.closed > 0 {
            s.wins as f64 / s.closed as f64 * 100.0
        } else {
            0.0
        };
        info!(
            "SUMMARY — launches: {}, accepted: {}, open: {}, closed: {}, win rate: {:.0}%, paper PnL: {:+.4} SOL",
            s.launches_seen,
            s.accepted,
            self.positions.len(),
            s.closed,
            win_rate,
            s.total_pnl_sol
        );
    }
}
