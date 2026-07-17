//! Derive a Pump.fun token's bonding-curve address from its mint.
//!
//! Solana PDAs: sha256(seeds ‖ bump ‖ program_id ‖ "ProgramDerivedAddress"),
//! taking the highest bump whose hash is NOT a valid ed25519 point. Deriving
//! locally means a mint address alone (e.g. from a Telegram call) is enough
//! to start polling its curve — no RPC lookup needed.

use curve25519_dalek::edwards::CompressedEdwardsY;
use sha2::{Digest, Sha256};

pub const PUMP_PROGRAM: &str = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P";
const PDA_MARKER: &[u8] = b"ProgramDerivedAddress";

pub fn bonding_curve_pda(mint_b58: &str) -> Option<String> {
    let mint = bs58::decode(mint_b58).into_vec().ok()?;
    if mint.len() != 32 {
        return None;
    }
    let program = bs58::decode(PUMP_PROGRAM).into_vec().ok()?;
    for bump in (0u8..=255).rev() {
        let mut h = Sha256::new();
        h.update(b"bonding-curve");
        h.update(&mint);
        h.update([bump]);
        h.update(&program);
        h.update(PDA_MARKER);
        let hash: [u8; 32] = h.finalize().into();
        if CompressedEdwardsY(hash).decompress().is_none() {
            return Some(bs58::encode(hash).into_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    /// Pair taken from a live PumpPortal create event (launches_all data).
    #[test]
    fn derives_known_curve() {
        assert_eq!(
            super::bonding_curve_pda("5r2U2avufsNGr3jJj9EseHkz5xLJPBKQt7rrwXbNpump").as_deref(),
            Some("9ov1YKtN8fs9VPWScZCkEH9fnE8aESEL6GKJ4mgNzYqa")
        );
    }
}
