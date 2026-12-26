//! Ed25519-signed job lease tickets shared between `cg-coord`, `cg-client`, and `cg-agg`.
//!
//! Tickets bind a volunteer's job to an exact `(base_step, model_spec_sha256, shard_key,
//! shard_offset, local_steps, tokens_per_step, seed, upload_key, expires_at_unix)` so neither
//! replay attacks nor cross-step / cross-shard tampering can slip past `cg-agg` Layer 1.

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Canonical unsigned job ticket issued by `cg-coord`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobTicket {
    pub ticket_id: String,
    pub volunteer_id: String,
    pub base_step: u64,
    pub model_spec_sha256: String,
    pub shard_key: String,
    pub shard_offset_tokens: u64,
    pub local_steps: u32,
    pub tokens_per_step: u32,
    pub micro_batch: u32,
    pub seq_len: u32,
    pub seed: u64,
    pub upload_key: String,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
}

impl JobTicket {
    /// Deterministic canonical JSON payload bytes signed by Ed25519.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).context("serialize JobTicket")
    }

    pub fn total_tokens(&self) -> u64 {
        u64::from(self.local_steps) * u64::from(self.tokens_per_step)
    }
}

/// Wire-ready Ed25519-signed lease ticket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedTicket {
    pub ticket: JobTicket,
    /// Base64-encoded 64-byte Ed25519 signature over `ticket.canonical_bytes()`.
    pub signature_b64: String,
}

/// Coordinator-side Ed25519 ticket signer.
#[derive(Clone)]
pub struct TicketSigner {
    signing_key: SigningKey,
}

impl TicketSigner {
    pub fn generate() -> Self {
        let mut rng = rand::rngs::OsRng;
        Self {
            signing_key: SigningKey::generate(&mut rng),
        }
    }

    pub fn from_seed_bytes(seed: [u8; 32]) -> Self {
        Self {
            signing_key: SigningKey::from_bytes(&seed),
        }
    }

    pub fn from_hex(secret_hex: &str) -> Result<Self> {
        let raw = hex::decode(secret_hex.trim()).context("decode Ed25519 secret key hex")?;
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| anyhow::anyhow!("Ed25519 secret seed must be exactly 32 bytes"))?;
        Ok(Self::from_seed_bytes(arr))
    }

    pub fn secret_hex(&self) -> String {
        hex::encode(self.signing_key.to_bytes())
    }

    pub fn public_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    pub fn verifier(&self) -> TicketVerifier {
        TicketVerifier {
            verifying_key: self.signing_key.verifying_key(),
        }
    }

    pub fn sign(&self, ticket: JobTicket) -> Result<SignedTicket> {
        let payload = ticket.canonical_bytes()?;
        let sig = self.signing_key.sign(&payload);
        Ok(SignedTicket {
            ticket,
            signature_b64: B64.encode(sig.to_bytes()),
        })
    }
}

/// Verifier-side Ed25519 ticket checker (`cg-agg` & `cg-coord`).
#[derive(Clone)]
pub struct TicketVerifier {
    verifying_key: VerifyingKey,
}

impl TicketVerifier {
    pub fn from_public_hex(pub_hex: &str) -> Result<Self> {
        let raw = hex::decode(pub_hex.trim()).context("decode Ed25519 public key hex")?;
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| anyhow::anyhow!("Ed25519 public key must be exactly 32 bytes"))?;
        let verifying_key =
            VerifyingKey::from_bytes(&arr).context("invalid Ed25519 public key bytes")?;
        Ok(Self { verifying_key })
    }

    pub fn public_key_hex(&self) -> String {
        hex::encode(self.verifying_key.to_bytes())
    }

    /// Verifies Ed25519 signature and optional expiry timestamp.
    pub fn verify(&self, signed: &SignedTicket, check_expiry: bool) -> Result<()> {
        let sig_bytes = B64
            .decode(&signed.signature_b64)
            .context("decode ticket signature base64")?;
        let sig_arr: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("Ed25519 signature must be 64 bytes"))?;
        let sig = Signature::from_bytes(&sig_arr);
        let payload = signed.ticket.canonical_bytes()?;
        self.verifying_key
            .verify(&payload, &sig)
            .context("invalid Ed25519 ticket signature")?;
        if check_expiry {
            let now = unix_now_secs();
            if now > signed.ticket.expires_at_unix {
                bail!(
                    "ticket '{}' expired at {} (now={now})",
                    signed.ticket.ticket_id,
                    signed.ticket.expires_at_unix
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ed25519_ticket_sign_verify_and_tamper_detection() {
        let signer = TicketSigner::generate();
        let verifier = TicketVerifier::from_public_hex(&signer.public_key_hex()).unwrap();
        let now = unix_now_secs();
        let ticket = JobTicket {
            ticket_id: "t-1".into(),
            volunteer_id: "vol-r9700".into(),
            base_step: 42,
            model_spec_sha256: "abc123".into(),
            shard_key: "shards/train_0000.cgs1".into(),
            shard_offset_tokens: 0,
            local_steps: 16,
            tokens_per_step: 4096,
            micro_batch: 2,
            seq_len: 2048,
            seed: 999,
            upload_key: "deltas/step_42_t-1.cgpt2".into(),
            issued_at_unix: now,
            expires_at_unix: now + 3600,
        };
        let signed = signer.sign(ticket).unwrap();
        verifier.verify(&signed, true).unwrap();

        // Tamper with base_step -> verification MUST fail
        let mut tampered = signed.clone();
        tampered.ticket.base_step = 43;
        assert!(verifier.verify(&tampered, true).is_err());

        // Expired ticket -> verification MUST fail when check_expiry=true
        let mut expired = signed.ticket.clone();
        expired.expires_at_unix = 1;
        let signed_exp = signer.sign(expired).unwrap();
        assert!(verifier.verify(&signed_exp, true).is_err());
        assert!(verifier.verify(&signed_exp, false).is_ok());
    }
}
