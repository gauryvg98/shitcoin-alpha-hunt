//! Primary market feed: the free pumpapi.io event stream.
//!
//! One websocket carries every pump.fun event — token creations, each
//! executed trade (with the trader's wallet in `tradersInvolved`), and
//! migrations. This supersedes both the PumpPortal launch feed and, as the
//! primary price source, the RPC tick stream; RPC remains the independent
//! fallback because a free third-party firehose can change or vanish.
//!
//! Emits the shared `Event` enum: `NewToken` for creates (bonding-curve key
//! derived locally from the mint), `Trade` for buys/sells, and `Curve` with
//! `complete=true` for migrations. Consumers filter to what they need.
//!
//! IMPORTANT: upstream enforces ONE websocket per IP. Consumers must connect
//! through the local `relay` binary (default ws://127.0.0.1:9500), which owns
//! the single upstream connection and fans out to any number of processes.

use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::sync::mpsc::Sender;
use tracing::{info, warn};

use crate::pda;
use crate::types::{Event, PumpMsg, TradeMsg};

/// The global stream is never quiet for this long; treat silence as a dead
/// connection and reconnect.
const STALL_SECS: u64 = 30;

pub async fn run(url: String, events_tx: Sender<Event>) {
    loop {
        let ws = match tokio_tungstenite::connect_async(&url).await {
            Ok((ws, _)) => ws,
            Err(e) => {
                warn!("pumpapi connect failed: {e}; retrying in 5s");
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        info!("connected to pumpapi feed at {url}");
        let (mut sink, mut stream) = ws.split();

        loop {
            use tokio_tungstenite::tungstenite::Message;
            let msg =
                match tokio::time::timeout(Duration::from_secs(STALL_SECS), stream.next()).await {
                    Ok(Some(m)) => m,
                    Ok(None) => {
                        warn!("pumpapi stream closed by server");
                        break;
                    }
                    Err(_) => {
                        warn!("pumpapi stream silent for {STALL_SECS}s; reconnecting");
                        break;
                    }
                };
            match msg {
                Ok(Message::Text(text)) => {
                    if let Some(ev) = parse_event(&text) {
                        if events_tx.send(ev).await.is_err() {
                            return; // consumer gone; shut down
                        }
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = sink.send(Message::Pong(p)).await;
                }
                Ok(Message::Close(cf)) => {
                    warn!("pumpapi close frame: {cf:?}");
                    break;
                }
                Ok(_) => {}
                Err(e) => {
                    warn!("pumpapi websocket error: {e}");
                    break;
                }
            }
        }
        warn!("pumpapi disconnected; reconnecting in 3s");
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

/// Parse one stream event. Only pool=="pump" (pre-migration bonding curve)
/// creates/trades matter here, plus migrations to flag curve completion.
fn parse_event(text: &str) -> Option<Event> {
    let recv = chrono::Utc::now();
    let v: Value = serde_json::from_str(text).ok()?;
    let action = v["action"].as_str()?;
    let pool = v["pool"].as_str();

    match action {
        "create" if pool == Some("pump") => {
            let mint = v["mint"].as_str()?.to_string();
            let msg = PumpMsg {
                signature: v["signature"].as_str().map(str::to_string),
                bonding_curve_key: pda::bonding_curve_pda(&mint),
                mint: Some(mint),
                tx_type: Some("create".into()),
                // Dev's initial buy in SOL; 0.0 when the dev bought nothing.
                sol_amount: Some(v["quoteAmount"].as_f64().unwrap_or(0.0)),
                token_amount: None,
                initial_buy: v["initialBuy"].as_f64(),
                v_tokens_in_bonding_curve: v["vTokensInBondingCurve"].as_f64(),
                v_sol_in_bonding_curve: v["vQuoteInBondingCurve"].as_f64(),
                market_cap_sol: v["marketCapQuote"].as_f64(),
                name: v["name"].as_str().map(str::to_string),
                symbol: v["symbol"].as_str().map(str::to_string),
                pool: Some("pump".into()),
            };
            Some(Event::NewToken(msg, recv))
        }
        "buy" | "sell" if pool == Some("pump") => {
            let trade = TradeMsg {
                mint: v["mint"].as_str()?.to_string(),
                is_buy: action == "buy",
                sol: v["quoteAmount"].as_f64()?,
                tokens: v["tokenAmount"].as_f64().unwrap_or(0.0),
                trader: v["tradersInvolved"]
                    .as_object()
                    .and_then(|m| m.keys().next().cloned()),
                vsol: v["vQuoteInBondingCurve"].as_f64()?,
                vtokens: v["vTokensInBondingCurve"].as_f64()?,
                price: v["price"].as_f64().unwrap_or(0.0),
                signature: v["signature"].as_str().map(str::to_string),
                block: v["block"].as_u64(),
                chain_ts_ms: v["timestamp"].as_i64(),
                recv,
            };
            Some(Event::Trade(trade))
        }
        // Migration off the curve: emit completion so positions close and
        // watches end. Reserves are unknown/zeroed at this point.
        "migrate" => Some(Event::Curve {
            mint: v["mint"].as_str()?.to_string(),
            vsol: 0.0,
            vtokens: 0.0,
            complete: true,
        }),
        _ => None,
    }
}
