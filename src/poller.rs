use std::collections::HashMap;
use std::time::Duration;

use tokio::sync::mpsc::{Receiver, Sender};
use tracing::{debug, warn};

use pump_sniper::curve;
use pump_sniper::types::{Cmd, Event};

/// Prices the whole position book with one free RPC call per tick:
/// `getMultipleAccounts` batches up to 100 bonding-curve accounts, so even a
/// large paper book costs ~1 request every few seconds — fine on public RPC.
pub async fn run(
    mut cmd_rx: Receiver<Cmd>,
    events_tx: Sender<Event>,
    rpc_url: String,
    poll_secs: u64,
) {
    let client = reqwest::Client::new();
    // mint → bonding-curve address
    let mut watched: HashMap<String, String> = HashMap::new();
    let mut tick = tokio::time::interval(Duration::from_secs(poll_secs.max(1)));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            cmd = cmd_rx.recv() => match cmd {
                Some(Cmd::Watch { mint, curve }) => { watched.insert(mint, curve); }
                Some(Cmd::Unwatch { mint }) => { watched.remove(&mint); }
                None => return, // engine gone
            },
            _ = tick.tick() => {
                if watched.is_empty() { continue; }
                let pairs: Vec<(String, String)> =
                    watched.iter().map(|(m, c)| (m.clone(), c.clone())).collect();
                for chunk in pairs.chunks(100) {
                    let keys: Vec<&str> = chunk.iter().map(|(_, c)| c.as_str()).collect();
                    match curve::fetch_many(&client, &rpc_url, &keys).await {
                        Ok(reads) => {
                            for ((mint, _), read) in chunk.iter().zip(reads) {
                                let Some(r) = read else {
                                    debug!("no curve data yet for {mint}");
                                    continue;
                                };
                                // Zero reserves without completion = nothing to price.
                                if r.vtokens <= 0.0 && !r.complete {
                                    continue;
                                }
                                let _ = events_tx
                                    .send(Event::Curve {
                                        mint: mint.clone(),
                                        vsol: r.vsol,
                                        vtokens: r.vtokens,
                                        complete: r.complete,
                                    })
                                    .await;
                            }
                        }
                        Err(e) => warn!("curve poll failed: {e}"),
                    }
                }
            }
        }
    }
}
