//! pumpapi fan-out relay. The upstream stream allows ONE websocket per IP
//! ("please keep only one websocket connection"), but the sniper, recorder,
//! and any future consumer each want the feed. This binary holds the single
//! upstream connection and re-broadcasts every raw text frame to local
//! websocket subscribers, so consumers connect to ws://127.0.0.1:9500
//! instead of the upstream directly.
//!
//! Slow consumers are disconnected rather than allowed to lag: the broadcast
//! buffer covers bursts, and a consumer that can't keep up with the pump.fun
//! firehose would only serve stale prices anyway.

use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(version, about = "Single-connection pumpapi relay with local fan-out")]
struct Cfg {
    /// Upstream stream URL.
    #[arg(long, default_value = "wss://stream.pumpapi.io/")]
    upstream: String,

    /// Local address to serve fan-out websockets on.
    #[arg(long, default_value = "127.0.0.1:9500")]
    listen: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let cfg = Cfg::parse();

    // Firehose peaks well above 1k events/s; buffer generously so local
    // consumers survive bursts without being dropped.
    let (tx, _) = broadcast::channel::<String>(65536);

    let listener = TcpListener::bind(&cfg.listen).await?;
    info!("relay listening on ws://{}", cfg.listen);

    let fan_tx = tx.clone();
    tokio::spawn(async move {
        loop {
            let Ok((sock, peer)) = listener.accept().await else { continue };
            let rx = fan_tx.subscribe();
            tokio::spawn(async move {
                if let Err(e) = serve_consumer(sock, rx).await {
                    info!("consumer {peer} disconnected: {e}");
                }
            });
        }
    });

    upstream_loop(&cfg.upstream, tx).await;
    Ok(())
}

/// Holds the one upstream connection; reconnects forever with backoff.
///
/// The upstream enforces one websocket per IP, judged at HANDSHAKE time, and
/// a dropped connection lingers in its bookkeeping for ~10-20s. A connection
/// flagged as duplicate is silently starved forever. So on every disconnect:
/// close gracefully, then wait out the lingering window before reconnecting —
/// reconnecting too fast means being flagged as a duplicate of our own ghost.
async fn upstream_loop(url: &str, tx: broadcast::Sender<String>) {
    const STALL_SECS: u64 = 30;
    const COOLOFF_SECS: u64 = 30;
    loop {
        let ws = match tokio_tungstenite::connect_async(url).await {
            Ok((ws, _)) => ws,
            Err(e) => {
                warn!("upstream connect failed: {e}; retrying in 5s");
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        info!("upstream connected ({} local subscribers)", tx.receiver_count());
        let (mut sink, mut stream) = ws.split();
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
                    warn!("upstream closed");
                    break;
                }
                Err(_) => {
                    warn!("upstream silent for {STALL_SECS}s; reconnecting");
                    break;
                }
            };
            match msg {
                // Upstream sends JSON in binary frames; accept text too.
                Ok(Message::Text(text)) => {
                    let _ = tx.send(text); // no receivers is fine
                }
                Ok(Message::Binary(b)) => {
                    if let Ok(text) = String::from_utf8(b) {
                        let _ = tx.send(text);
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = sink.send(Message::Pong(p)).await;
                }
                Ok(Message::Close(cf)) => {
                    warn!("upstream close frame: {cf:?}");
                    break;
                }
                Ok(_) => {}
                Err(e) => {
                    warn!("upstream error: {e}");
                    break;
                }
            }
        }
        warn!("upstream disconnected; cooling off {COOLOFF_SECS}s before reconnect");
        tokio::time::sleep(Duration::from_secs(COOLOFF_SECS)).await;
    }
}

async fn serve_consumer(sock: TcpStream, mut rx: broadcast::Receiver<String>) -> Result<()> {
    let ws = tokio_tungstenite::accept_async(sock).await?;
    let (mut sink, mut stream) = ws.split();
    loop {
        tokio::select! {
            item = rx.recv() => match item {
                Ok(text) => {
                    sink.send(tokio_tungstenite::tungstenite::Message::Text(text)).await?;
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    anyhow::bail!("consumer lagged {n} messages behind the firehose");
                }
                Err(broadcast::error::RecvError::Closed) => return Ok(()),
            },
            // Drain consumer frames (pings/close); exit when it hangs up.
            msg = stream.next() => match msg {
                Some(Ok(tokio_tungstenite::tungstenite::Message::Ping(p))) => {
                    sink.send(tokio_tungstenite::tungstenite::Message::Pong(p)).await?;
                }
                Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) | None => return Ok(()),
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
            },
        }
    }
}
