use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::mpsc::Sender;
use tracing::{debug, info, warn};

use crate::types::{Event, PumpMsg};

const WS_URL: &str = "wss://pumpportal.fun/api/data";

/// Connects to the PumpPortal websocket and streams new-token events.
/// Free tier only carries token creations — trade subscriptions are
/// paywalled, so price tracking happens in the curve poller instead.
/// Reconnects with backoff.
pub async fn run(events_tx: Sender<Event>) {
    loop {
        let ws = match connect_async_url().await {
            Ok(ws) => ws,
            Err(e) => {
                warn!("pumpportal connect failed: {e}; retrying in 5s");
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        info!("connected to PumpPortal");
        let (mut sink, mut stream) = ws.split();

        let sub = json!({"method": "subscribeNewToken"}).to_string();
        if sink
            .send(tokio_tungstenite::tungstenite::Message::Text(sub))
            .await
            .is_err()
        {
            continue;
        }

        while let Some(msg) = stream.next().await {
            use tokio_tungstenite::tungstenite::Message;
            match msg {
                Ok(Message::Text(text)) => {
                    if handle_text(&text, &events_tx).await.is_err() {
                        return; // engine gone; shut down
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = sink.send(Message::Pong(p)).await;
                }
                Ok(_) => {}
                Err(e) => {
                    warn!("websocket error: {e}");
                    break;
                }
            }
        }
        warn!("websocket closed; reconnecting in 3s");
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

async fn connect_async_url(
) -> anyhow::Result<tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>>
{
    let (ws, _) = tokio_tungstenite::connect_async(WS_URL).await?;
    Ok(ws)
}

async fn handle_text(text: &str, events_tx: &Sender<Event>) -> Result<(), ()> {
    let msg: PumpMsg = match serde_json::from_str(text) {
        Ok(m) => m,
        Err(_) => {
            debug!("unparsed message: {text}");
            return Ok(());
        }
    };
    // Server notices (subscription acks, paywall warnings, …) have no txType.
    // Surface them — silently dropping one of these hid a paywall for hours.
    let Some(tx_type) = msg.tx_type.as_deref() else {
        info!("pumpportal notice: {}", text.trim());
        return Ok(());
    };
    if tx_type == "create" {
        return events_tx
            .send(Event::NewToken(msg, chrono::Utc::now()))
            .await
            .map_err(|_| ());
    }
    Ok(())
}
