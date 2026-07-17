use chrono::{DateTime, Utc};
use serde::Deserialize;

/// A message from the PumpPortal data websocket. Both `create` and trade
/// (`buy`/`sell`) events share this shape; fields absent from a given
/// event type deserialize to None.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)] // full message shape kept for future filters
pub struct PumpMsg {
    pub signature: Option<String>,
    pub mint: Option<String>,
    pub tx_type: Option<String>,
    /// SOL amount of this transaction (for `create`, the dev's initial buy).
    pub sol_amount: Option<f64>,
    pub token_amount: Option<f64>,
    /// Token amount of the dev's initial buy (create events only).
    pub initial_buy: Option<f64>,
    pub v_tokens_in_bonding_curve: Option<f64>,
    pub v_sol_in_bonding_curve: Option<f64>,
    pub market_cap_sol: Option<f64>,
    pub name: Option<String>,
    pub symbol: Option<String>,
    pub pool: Option<String>,
    /// Address of the token's bonding-curve account (create events).
    /// We poll this account directly for reserves — PumpPortal's trade
    /// subscriptions are paywalled on the free tier.
    pub bonding_curve_key: Option<String>,
}

/// One executed trade on a bonding curve, from the pumpapi stream. Carries
/// the trader's wallet — the field RPC account deltas can't provide.
#[derive(Debug, Clone)]
pub struct TradeMsg {
    pub mint: String,
    pub is_buy: bool,
    /// SOL spent (buy) or received (sell) by the trader.
    pub sol: f64,
    pub tokens: f64,
    /// Wallet that executed the trade (`tradersInvolved`, not the fee payer).
    pub trader: Option<String>,
    /// Virtual reserves after this trade (decimal-adjusted).
    pub vsol: f64,
    pub vtokens: f64,
    pub price: f64,
    pub signature: Option<String>,
    pub block: Option<u64>,
    /// On-chain timestamp (ms) as reported by the stream.
    pub chain_ts_ms: Option<i64>,
    /// Local receive time.
    pub recv: DateTime<Utc>,
}

/// Events emitted toward the paper-trading engine. Behind this enum, the
/// sources are swappable (e.g. websocket → Geyser gRPC) without touching
/// the engine.
#[derive(Debug)]
pub enum Event {
    /// A new token launch, with the local receive timestamp for latency accounting.
    NewToken(PumpMsg, DateTime<Utc>),
    /// A fresh read of a held token's bonding-curve reserves (decimal-adjusted).
    Curve {
        mint: String,
        vsol: f64,
        vtokens: f64,
        /// Curve completed — token has migrated off the bonding curve.
        complete: bool,
    },
    /// An executed trade (pumpapi stream) — implies a curve update and
    /// additionally identifies the trader.
    Trade(TradeMsg),
}

/// Commands the engine sends to the curve poller.
#[derive(Debug)]
pub enum Cmd {
    Watch { mint: String, curve: String },
    Unwatch { mint: String },
}
