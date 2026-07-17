//! KOL signal collector: polls the public t.me/s/ preview pages of the
//! channels in config/channels.toml, extracts Solana contract addresses from
//! new messages, and logs them with the message's own timestamp.
//!
//! Zero credentials by design — previews are public web pages. Grading uses
//! message timestamps, so ~1min poll latency costs analysis nothing. If a
//! graded channel ever earns live-trading status, that's when the real-time
//! MTProto source gets built.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use regex::Regex;
use serde::Deserialize;
use serde_json::json;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use std::io::Write;

use pump_sniper::pda;
use pump_sniper::rotate::RotatingLog;
use pump_sniper::status;

#[derive(Parser, Clone, Debug)]
#[command(version, about = "Collect CA mentions from public Telegram previews")]
struct Cfg {
    #[arg(long, default_value = "config/channels.toml")]
    channels_file: PathBuf,

    /// Seconds per full polling cycle across all channels.
    #[arg(long, default_value_t = 60)]
    poll_secs: u64,

    /// Pause between per-channel fetches within a cycle.
    #[arg(long, default_value_t = 2)]
    stagger_secs: u64,

    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
}

#[derive(Deserialize, Debug)]
struct ChannelsFile {
    channels: Vec<Channel>,
}

#[derive(Deserialize, Debug)]
struct Channel {
    handle: String,
    name: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default = "default_true")]
    enabled: bool,
}

fn default_true() -> bool {
    true
}

struct Msg {
    post_id: i64,
    ts: String,
    text: String,
    /// href targets in the message — calls often carry the CA only inside
    /// GMGN/Axiom/trading-bot links, not in the visible text.
    links: String,
}

/// Parse t.me/s/ preview HTML into messages. The markup is stable enough for
/// regex segmentation: each message carries data-post="channel/<id>", one
/// <time datetime="...">, and its text in a tgme_widget_message_text div.
fn parse_preview(html: &str, re: &Regexes) -> Vec<Msg> {
    let mut out = Vec::new();
    let posts: Vec<_> = re.post.captures_iter(html).collect();
    for (i, cap) in posts.iter().enumerate() {
        let seg_start = cap.get(0).unwrap().end();
        let seg_end = posts
            .get(i + 1)
            .map(|c| c.get(0).unwrap().start())
            .unwrap_or(html.len());
        let seg = &html[seg_start..seg_end];
        let Some(post_id) = cap[1].rsplit('/').next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        let Some(ts) = re.time.captures(seg).map(|c| c[1].to_string()) else {
            continue;
        };
        let text = re
            .text_div
            .captures(seg)
            .map(|c| {
                let raw = &c[1];
                re.tags.replace_all(raw, " ").trim().to_string()
            })
            .unwrap_or_default();
        let links = re
            .href
            .captures_iter(seg)
            .map(|c| c[1].to_string())
            .collect::<Vec<_>>()
            .join(" ");
        out.push(Msg { post_id, ts, text, links });
    }
    out
}

struct Regexes {
    post: Regex,
    time: Regex,
    text_div: Regex,
    tags: Regex,
    href: Regex,
    base58: Regex,
}

impl Regexes {
    fn new() -> Self {
        Self {
            post: Regex::new(r#"data-post="([^"]+)""#).unwrap(),
            time: Regex::new(r#"datetime="([^"]+)""#).unwrap(),
            text_div: Regex::new(
                r#"(?s)class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>"#,
            )
            .unwrap(),
            tags: Regex::new(r"<[^>]+>").unwrap(),
            href: Regex::new(r#"href="([^"]+)""#).unwrap(),
            base58: Regex::new(r"[1-9A-HJ-NP-Za-km-z]{32,44}").unwrap(),
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let cfg = Cfg::parse();
    std::fs::create_dir_all(&cfg.data_dir)?;
    let lock = File::create(cfg.data_dir.join(".signals.lock"))?;
    if lock.try_lock().is_err() {
        anyhow::bail!("another signals instance is already running (refusing to start)");
    }

    let channels: ChannelsFile = toml::from_str(
        &std::fs::read_to_string(&cfg.channels_file)
            .with_context(|| format!("reading {}", cfg.channels_file.display()))?,
    )?;
    let channels: Vec<Channel> = channels.channels.into_iter().filter(|c| c.enabled).collect();
    info!("monitoring {} channels via t.me/s/ previews", channels.len());

    let mut log = RotatingLog::open(&cfg.data_dir, "signals")?;
    // Watch requests: ask the recorder to start polling called tokens' curves
    // so every curve-stage call gets a graded price path. Single writer.
    let mut watch_req = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(cfg.data_dir.join("watch_requests.jsonl"))?;
    let state_path = cfg.data_dir.join("signals_state.json");
    let mut last_seen: HashMap<String, i64> = std::fs::read_to_string(&state_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let re = Regexes::new();
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36")
        .timeout(Duration::from_secs(20))
        .build()?;

    let mut n_signals: u64 = 0;
    let mut n_errors: u64 = 0;
    let started = chrono::Utc::now();

    loop {
        let cycle_start = tokio::time::Instant::now();
        for ch in &channels {
            match client
                .get(format!("https://t.me/s/{}", ch.handle))
                .send()
                .await
                .and_then(|r| r.error_for_status())
            {
                Ok(resp) => {
                    let html = resp.text().await.unwrap_or_default();
                    let msgs = parse_preview(&html, &re);
                    if msgs.is_empty() {
                        warn!("{}: preview returned no messages (disabled?)", ch.handle);
                    }
                    let last = last_seen.get(&ch.handle).copied().unwrap_or(0);
                    let mut max_id = last;
                    for m in msgs {
                        if m.post_id <= last {
                            continue;
                        }
                        max_id = max_id.max(m.post_id);
                        let haystack = format!("{} {}", m.text, m.links);
                        let mut mints: Vec<String> = re
                            .base58
                            .find_iter(&haystack)
                            .map(|m| m.as_str().to_string())
                            .collect();
                        mints.sort();
                        mints.dedup();
                        if mints.is_empty() {
                            continue; // not a call — no address in message
                        }
                        n_signals += 1;
                        for mint in &mints {
                            if let Some(curve) = pda::bonding_curve_pda(mint) {
                                let mut line = json!({"mint": mint, "curve": curve}).to_string();
                                line.push('\n');
                                let _ = watch_req.write_all(line.as_bytes());
                            }
                        }
                        let rec = json!({
                            "ts": m.ts,                    // message's own timestamp
                            "seen_ts": chrono::Utc::now().to_rfc3339(),
                            "channel": ch.handle,
                            "channel_name": ch.name,
                            "kind": ch.kind,
                            "post_id": m.post_id,
                            "mints": mints,
                            "text": m.text.chars().take(300).collect::<String>(),
                        });
                        let _ = log.append(&rec);
                        info!("signal: {} posted {} CA(s)", ch.handle, rec["mints"].as_array().unwrap().len());
                    }
                    last_seen.insert(ch.handle.clone(), max_id);
                }
                Err(e) => {
                    n_errors += 1;
                    warn!("{}: fetch failed: {e}", ch.handle);
                }
            }
            tokio::time::sleep(Duration::from_secs(cfg.stagger_secs)).await;
        }
        let _ = status::write(
            &cfg.data_dir,
            "signals_status.json",
            &json!({
                "ts": chrono::Utc::now().to_rfc3339(),
                "uptime_secs": (chrono::Utc::now() - started).num_seconds(),
                "channels": channels.len(),
                "signals": n_signals,
                "errors": n_errors,
            }),
        );
        let _ = std::fs::write(&state_path, serde_json::to_string(&last_seen)?);

        let elapsed = cycle_start.elapsed();
        let cycle = Duration::from_secs(cfg.poll_secs);
        if elapsed < cycle {
            tokio::time::sleep(cycle - elapsed).await;
        }
    }
}
