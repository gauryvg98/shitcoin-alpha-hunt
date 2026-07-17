//! Minimal probe: subscribe to new tokens, then subscribe to trades for the
//! first few mints seen, and print the txType of every message received.
//! Run: cargo run --example probe

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;
use tokio_tungstenite::{connect_async, tungstenite::Message};

#[tokio::main]
async fn main() {
    let (ws, _) = connect_async("wss://pumpportal.fun/api/data").await.unwrap();
    let (mut sink, mut stream) = ws.split();
    sink.send(Message::Text(json!({"method":"subscribeNewToken"}).to_string()))
        .await
        .unwrap();
    println!("connected, watching for 90s...");

    let mut subscribed: Vec<String> = Vec::new();
    let mut counts: HashMap<String, u32> = HashMap::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);

    loop {
        let msg = tokio::select! {
            m = stream.next() => m,
            _ = tokio::time::sleep_until(deadline) => break,
        };
        let Some(Ok(Message::Text(text))) = msg else { continue };
        let v: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => {
                println!("UNPARSED: {}", &text[..text.len().min(200)]);
                continue;
            }
        };
        let tx_type = v["txType"].as_str().unwrap_or("<none>").to_string();
        *counts.entry(tx_type.clone()).or_default() += 1;

        if tx_type == "<none>" {
            println!("NO txType: {}", &text[..text.len().min(300)]);
        }
        if tx_type == "create" && subscribed.len() < 5 {
            let mint = v["mint"].as_str().unwrap().to_string();
            println!("subscribing to trades for {mint}");
            sink.send(Message::Text(
                json!({"method":"subscribeTokenTrade","keys":[mint.clone()]}).to_string(),
            ))
            .await
            .unwrap();
            subscribed.push(mint);
        }
        if tx_type == "buy" || tx_type == "sell" {
            println!(
                "TRADE {} {} sol={}",
                tx_type,
                v["mint"].as_str().unwrap_or("?"),
                v["solAmount"]
            );
        }
    }
    println!("\nmessage counts over 90s: {counts:?}");
    println!("subscribed mints: {subscribed:?}");
}
