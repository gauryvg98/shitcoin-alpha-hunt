mod config;
mod engine;
mod latency;
mod poller;

use pump_sniper::pumpapi;

use anyhow::Result;
use clap::Parser;
use tokio::sync::mpsc;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = config::Cfg::parse();
    info!("starting in PAPER mode — no transactions are sent, ever");
    info!(
        "buy {} SOL, TP {}x, SL {}x, max hold {}s, logs in {}",
        cfg.buy_sol,
        cfg.take_profit,
        cfg.stop_loss,
        cfg.max_hold_secs,
        cfg.data_dir.display()
    );

    let (events_tx, events_rx) = mpsc::channel(4096);
    let (cmd_tx, cmd_rx) = mpsc::channel(256);
    let (latency_tx, latency_rx) = mpsc::channel(64);

    // Primary feed: pumpapi via the local relay (launches + per-trade curve
    // updates with trader identity). The RPC poller stays as an independent
    // fallback so exits still fire if the free stream degrades.
    tokio::spawn(pumpapi::run(cfg.feed_url.clone(), events_tx.clone()));
    tokio::spawn(poller::run(cmd_rx, events_tx, cfg.rpc_url.clone(), cfg.poll_secs));
    tokio::spawn(latency::run(latency_rx, cfg.data_dir.clone()));

    engine::Engine::new(cfg, cmd_tx, latency_tx)?.run(events_rx).await
}
