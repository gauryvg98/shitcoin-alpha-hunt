//! 30-second sanity probe for the real-time tick stream: connects to the RPC
//! websocket, subscribes to pump.fun curve writes, and prints a rate summary.
//!
//! Run: cargo run --release --example ticks_probe

use std::time::Duration;

use tokio::sync::mpsc;
use tracing_subscriber::EnvFilter;

use pump_sniper::ticks;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let ws_url =
        std::env::var("WS_URL").unwrap_or_else(|_| "wss://api.mainnet-beta.solana.com".into());
    println!("probing tick stream on {ws_url} for 30s…");

    let (tx, mut rx) = mpsc::channel(8192);
    tokio::spawn(ticks::run(ws_url, tx));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut n: u64 = 0;
    let mut distinct = std::collections::HashSet::new();
    let mut shown = 0;
    while let Ok(Some(t)) = tokio::time::timeout_at(deadline, rx.recv()).await {
        n += 1;
        distinct.insert(t.curve.clone());
        if shown < 5 {
            println!(
                "tick  curve={}  vsol={:.4}  vtokens={:.0}  complete={}",
                t.curve, t.read.vsol, t.read.vtokens, t.read.complete
            );
            shown += 1;
        }
    }
    println!("\n{n} ticks from {} distinct curves in 30s ({:.1}/s)", distinct.len(), n as f64 / 30.0);
    if n == 0 {
        println!("NO TICKS — subscription failed or endpoint doesn't support programSubscribe");
        std::process::exit(1);
    }
}
