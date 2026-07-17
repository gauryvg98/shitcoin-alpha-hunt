//! 15-second raw probe of the pumpapi stream through the same tungstenite
//! stack the recorder uses: shows frame types and whether parse_event fires.

use futures_util::StreamExt;

#[tokio::main]
async fn main() {
    let (ws, resp) = tokio_tungstenite::connect_async("wss://stream.pumpapi.io/")
        .await
        .expect("connect");
    println!("connected, http status: {}", resp.status());
    let (_sink, mut stream) = ws.split();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
    let mut counts = std::collections::HashMap::<&str, u64>::new();
    let mut shown = 0;
    while let Ok(Some(msg)) = tokio::time::timeout_at(deadline, stream.next()).await {
        use tokio_tungstenite::tungstenite::Message;
        let kind = match &msg {
            Ok(Message::Text(t)) => {
                if shown < 3 {
                    println!("TEXT: {}", &t[..t.len().min(160)]);
                    shown += 1;
                }
                "text"
            }
            Ok(Message::Binary(b)) => {
                if shown < 3 {
                    println!("BINARY ({} bytes): {:?}…", b.len(), &b[..b.len().min(40)]);
                    shown += 1;
                }
                "binary"
            }
            Ok(Message::Ping(_)) => "ping",
            Ok(Message::Pong(_)) => "pong",
            Ok(Message::Close(cf)) => {
                println!("CLOSE frame: {cf:?}");
                "close"
            }
            Ok(_) => "other",
            Err(e) => {
                println!("ERR: {e}");
                "err"
            }
        };
        *counts.entry(kind).or_default() += 1;
    }
    println!("\nframe counts over 15s: {counts:?}");
}
