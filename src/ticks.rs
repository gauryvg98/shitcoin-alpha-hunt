//! Real-time bonding-curve ticks via Solana RPC websocket `programSubscribe`.
//!
//! One subscription on the Pump.fun program, filtered to bonding-curve
//! accounts by size, streams every curve write — i.e. every trade on every
//! token — pushed by the node at `processed` commitment. This is the free-tier
//! equivalent of a trade feed: the reserve delta between consecutive ticks
//! gives each trade's side and size. Trader identity needs paid infra
//! (PumpPortal trade stream / Geyser) and is deliberately out of scope.
//!
//! The stream is global (all pump.fun tokens, watched or not); consumers
//! filter to their watch set. Reconnects with backoff, and treats a silent
//! stream as dead — pump.fun global trade flow is never quiet for long.

use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::mpsc::Sender;
use tracing::{debug, info, warn};

use crate::curve;
use crate::pda::PUMP_PROGRAM;

/// Bonding-curve account size (8-byte discriminator + 5×u64 + bool + creator
/// pubkey). Verified against live mainnet accounts.
const CURVE_ACCOUNT_SIZE: u64 = 151;
/// The global pump.fun trade stream never goes quiet this long; if it does,
/// the subscription is dead and we reconnect.
const STALL_SECS: u64 = 60;

/// One bonding-curve account write, decoded. Keyed by curve address (the
/// subscription doesn't know mints; consumers map curve → mint).
#[derive(Debug)]
pub struct Tick {
    pub curve: String,
    pub read: curve::CurveRead,
    pub ts: DateTime<Utc>,
}

/// Connects to the RPC websocket and streams ticks until the receiver drops.
pub async fn run(ws_url: String, ticks_tx: Sender<Tick>) {
    loop {
        let ws = match tokio_tungstenite::connect_async(&ws_url).await {
            Ok((ws, _)) => ws,
            Err(e) => {
                warn!("tick stream connect failed: {e}; retrying in 5s");
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        let (mut sink, mut stream) = ws.split();

        let sub = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "programSubscribe",
            "params": [PUMP_PROGRAM, {
                "encoding": "base64",
                "commitment": "processed",
                "filters": [{"dataSize": CURVE_ACCOUNT_SIZE}],
            }],
        })
        .to_string();
        if sink
            .send(tokio_tungstenite::tungstenite::Message::Text(sub))
            .await
            .is_err()
        {
            warn!("tick stream subscribe send failed; reconnecting in 5s");
            tokio::time::sleep(Duration::from_secs(5)).await;
            continue;
        }
        info!("tick stream connected — programSubscribe on pump.fun curves");

        loop {
            use tokio_tungstenite::tungstenite::Message;
            let msg = match tokio::time::timeout(
                Duration::from_secs(STALL_SECS),
                stream.next(),
            )
            .await
            {
                Ok(Some(m)) => m,
                Ok(None) => {
                    warn!("tick stream closed by server");
                    break;
                }
                Err(_) => {
                    warn!("tick stream silent for {STALL_SECS}s; reconnecting");
                    break;
                }
            };
            match msg {
                Ok(Message::Text(text)) => {
                    if let Some(tick) = parse_notification(&text) {
                        if ticks_tx.send(tick).await.is_err() {
                            return; // consumer gone; shut down
                        }
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = sink.send(Message::Pong(p)).await;
                }
                Ok(_) => {}
                Err(e) => {
                    warn!("tick stream websocket error: {e}");
                    break;
                }
            }
        }
        warn!("tick stream disconnected; reconnecting in 3s");
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

fn parse_notification(text: &str) -> Option<Tick> {
    let ts = Utc::now();
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    if v["method"].as_str() != Some("programNotification") {
        // Subscription ack ({"result": id}) or server notice — log once, move on.
        debug!("tick stream non-notification: {}", text.trim());
        return None;
    }
    let value = &v["params"]["result"]["value"];
    let pubkey = value["pubkey"].as_str()?;
    let data_b64 = value["account"]["data"][0].as_str()?;
    use base64::Engine as _;
    let data = base64::engine::general_purpose::STANDARD.decode(data_b64).ok()?;
    let read = curve::decode(&data)?;
    Some(Tick { curve: pubkey.to_string(), read, ts })
}
