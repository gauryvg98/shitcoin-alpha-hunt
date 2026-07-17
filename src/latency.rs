use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::json;
use tokio::sync::mpsc::Receiver;
use tracing::{debug, info};

const RPC_URL: &str = "https://api.mainnet-beta.solana.com";

/// Samples detection latency: for every Nth launch the engine forwards
/// (signature, local receive time in ms). We fetch the transaction's block
/// time from public RPC and log the difference.
///
/// blockTime has one-second granularity, so individual samples are ±1s;
/// the distribution over many samples is what matters. This tells you how
/// far behind the chain the free websocket feed is — and therefore what a
/// paid Geyser stream would actually buy.
pub async fn run(mut rx: Receiver<(String, i64)>, data_dir: PathBuf) {
    let client = reqwest::Client::new();
    let mut log = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(data_dir.join("latency.jsonl"))
    {
        Ok(f) => f,
        Err(e) => {
            debug!("latency log unavailable: {e}");
            return;
        }
    };

    while let Some((sig, recv_ms)) = rx.recv().await {
        // Give the transaction time to finalize before querying.
        tokio::time::sleep(Duration::from_secs(5)).await;
        match fetch_block_time(&client, &sig).await {
            Some(block_time) => {
                let latency_s = recv_ms as f64 / 1000.0 - block_time as f64;
                info!("detection latency ~{latency_s:.1}s (±1s granularity)");
                let rec = json!({
                    "signature": sig,
                    "block_time": block_time,
                    "recv_ms": recv_ms,
                    "latency_s": latency_s,
                });
                let mut line = rec.to_string();
                line.push('\n');
                let _ = log.write_all(line.as_bytes());
            }
            None => debug!("no blockTime for {sig}"),
        }
    }
}

async fn fetch_block_time(client: &reqwest::Client, sig: &str) -> Option<i64> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getTransaction",
        "params": [sig, {"maxSupportedTransactionVersion": 0, "commitment": "confirmed"}],
    });
    let resp: serde_json::Value = client
        .post(RPC_URL)
        .json(&body)
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    resp["result"]["blockTime"].as_i64()
}
