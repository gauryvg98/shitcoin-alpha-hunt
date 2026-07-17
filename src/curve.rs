use base64::Engine as _;
use serde_json::json;

/// Pump.fun bonding-curve account layout (after the 8-byte discriminator):
/// virtual_token_reserves u64, virtual_sol_reserves u64,
/// real_token_reserves u64, real_sol_reserves u64,
/// token_total_supply u64, complete bool.
const OFF_VTOKENS: usize = 8;
const OFF_VSOL: usize = 16;
const OFF_COMPLETE: usize = 48;

const TOKEN_DECIMALS: f64 = 1e6;
const LAMPORTS: f64 = 1e9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveRead {
    /// Virtual SOL reserves, decimal-adjusted (SOL).
    pub vsol: f64,
    /// Virtual token reserves, decimal-adjusted (whole tokens).
    pub vtokens: f64,
    /// Curve completed — token has migrated off the bonding curve.
    pub complete: bool,
}

/// Decode a bonding-curve account's raw data.
pub fn decode(data: &[u8]) -> Option<CurveRead> {
    if data.len() <= OFF_COMPLETE {
        return None;
    }
    let vtokens = read_u64(data, OFF_VTOKENS) as f64 / TOKEN_DECIMALS;
    let vsol = read_u64(data, OFF_VSOL) as f64 / LAMPORTS;
    // Graduated curves zero their reserves but keep complete=true — return
    // the read as-is; consumers decide what zero reserves mean for them.
    Some(CurveRead { vsol, vtokens, complete: data[OFF_COMPLETE] != 0 })
}

/// Batch-read up to 100 bonding-curve accounts in one free RPC call.
/// Result is aligned with `keys`; None = account missing/undecodable.
pub async fn fetch_many(
    client: &reqwest::Client,
    rpc_url: &str,
    keys: &[&str],
) -> anyhow::Result<Vec<Option<CurveRead>>> {
    assert!(keys.len() <= 100, "getMultipleAccounts caps at 100 keys");
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getMultipleAccounts",
        "params": [keys, {"encoding": "base64", "commitment": "processed"}],
    });
    let resp: serde_json::Value = client.post(rpc_url).json(&body).send().await?.json().await?;
    let Some(accounts) = resp["result"]["value"].as_array() else {
        anyhow::bail!("unexpected RPC response: {resp}");
    };
    Ok(accounts
        .iter()
        .map(|account| {
            let data_b64 = account["data"][0].as_str()?;
            let data = base64::engine::general_purpose::STANDARD.decode(data_b64).ok()?;
            decode(&data)
        })
        .collect())
}

fn read_u64(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}
