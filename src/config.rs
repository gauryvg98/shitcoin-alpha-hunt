use std::path::PathBuf;

use clap::Parser;

/// Pump.fun paper-trading sniper. Detects launches on the free PumpPortal
/// websocket, simulates bonding-curve fills, and logs everything to JSONL
/// for offline analysis. No keys, no funds, no paid infra.
#[derive(Parser, Clone, Debug)]
#[command(version, about)]
pub struct Cfg {
    /// Paper position size per snipe, in SOL.
    #[arg(long, default_value_t = 0.5)]
    pub buy_sol: f64,

    /// Take profit when sell proceeds reach this multiple of cost.
    #[arg(long, default_value_t = 2.0)]
    pub take_profit: f64,

    /// Stop loss when sell proceeds fall to this fraction of cost.
    #[arg(long, default_value_t = 0.5)]
    pub stop_loss: f64,

    /// Force-close positions after this many seconds.
    #[arg(long, default_value_t = 600)]
    pub max_hold_secs: u64,

    /// Close positions with zero curve activity after this many seconds
    /// (0 disables). Recorder data 2026-07-16: of 191 tokens quiet in their
    /// first minute, none ever pumped — a quiet minute is a death certificate.
    #[arg(long, default_value_t = 60)]
    pub early_abort_secs: u64,

    /// Maximum simultaneous open positions.
    #[arg(long, default_value_t = 5)]
    pub max_positions: usize,

    /// Reject launches where the dev's initial buy is below this (SOL).
    /// Zero-buy launches are usually spam.
    #[arg(long, default_value_t = 0.1)]
    pub min_dev_buy_sol: f64,

    /// Reject launches where the dev's initial buy exceeds this (SOL).
    /// A huge dev bag is a dump waiting to happen.
    #[arg(long, default_value_t = 5.0)]
    pub max_dev_buy_sol: f64,

    /// Pump.fun swap fee in basis points (applied on entry and exit).
    #[arg(long, default_value_t = 100)]
    pub fee_bps: u64,

    /// Sample detection latency on every Nth launch via public RPC.
    #[arg(long, default_value_t = 20)]
    pub latency_sample_every: u64,

    /// JSON-RPC endpoint used for bonding-curve polling and latency samples.
    /// Swap in a free Helius endpoint here if public RPC rate-limits.
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    pub rpc_url: String,

    /// Seconds between bonding-curve polls (one batched RPC call per tick).
    #[arg(long, default_value_t = 3)]
    pub poll_secs: u64,

    /// Local pumpapi relay to consume (the relay binary owns the single
    /// allowed upstream connection).
    #[arg(long, default_value = "ws://127.0.0.1:9500")]
    pub feed_url: String,

    /// Directory for JSONL logs (launches, trades, latency).
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,
}
