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

/// Validated, exact divisible local-training lease geometry (`M = micro_batch * seq_len > 0`,
/// `T = tokens_per_step >= M`, `T % M == 0`, `grad_accum = T / M`, `total_tokens = H * T`).
/// Enforces Astra `idea_019` across `cg-coord`, `cg-client`, and `cg-verify` so credited tokens
/// ALWAYS equal exact consumed target prediction positions!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseGeometry {
    pub local_steps: u32,
    pub micro_batch: usize,
    pub seq_len: usize,
    pub tokens_per_micro: u64,
    pub tokens_per_step: u64,
    pub grad_accum: usize,
    pub total_tokens: u64,
}

/// Validates strict positive, overflow-checked, exact-divisible lease geometry (`idea_019`).
pub fn validate_lease_geometry(
    local_steps: u32,
    tokens_per_step: u32,
    micro_batch: u32,
    seq_len: u32,
) -> Result<LeaseGeometry> {
    if local_steps == 0 {
        bail!("invalid lease geometry: local_steps must be > 0");
    }
    if micro_batch == 0 || seq_len == 0 {
        bail!(
            "invalid lease geometry: micro_batch ({micro_batch}) and seq_len ({seq_len}) must be > 0"
        );
    }
    if tokens_per_step == 0 {
        bail!("invalid lease geometry: tokens_per_step must be > 0");
    }
    let tokens_per_micro = u64::from(micro_batch)
        .checked_mul(u64::from(seq_len))
        .context("lease geometry overflow computing micro_batch * seq_len")?;
    let t_step = u64::from(tokens_per_step);
    if t_step < tokens_per_micro {
        bail!(
            "invalid lease geometry: tokens_per_step ({t_step}) < micro_batch*seq_len ({tokens_per_micro})"
        );
    }
    if t_step % tokens_per_micro != 0 {
        bail!(
            "invalid lease geometry: tokens_per_step ({t_step}) is not divisible by micro_batch*seq_len ({tokens_per_micro})"
        );
    }
    let grad_accum_u64 = t_step / tokens_per_micro;
    let grad_accum = usize::try_from(grad_accum_u64)
        .context("lease geometry grad_accum does not fit usize")?;
    let total_tokens = u64::from(local_steps)
        .checked_mul(t_step)
        .context("lease geometry overflow computing local_steps * tokens_per_step")?;
    if i64::try_from(total_tokens).is_err() {
        bail!("invalid lease geometry: total_tokens ({total_tokens}) exceeds i64::MAX");
    }
    let mb_usize = usize::try_from(micro_batch).context("micro_batch does not fit usize")?;
    let sl_usize = usize::try_from(seq_len).context("seq_len does not fit usize")?;
    Ok(LeaseGeometry {
        local_steps,
        micro_batch: mb_usize,
        seq_len: sl_usize,
        tokens_per_micro,
        tokens_per_step: t_step,
        grad_accum,
        total_tokens,
    })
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
    /// Optional versioned inner optimizer profile ID (e.g. `"normuon_ns5_fresh_v1"`).
    /// Omitted from serialized JSON when `None` to preserve byte-exact legacy Ed25519 signatures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inner_optim_profile: Option<String>,
}

impl JobTicket {
    /// Deterministic canonical JSON payload bytes signed by Ed25519.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).context("serialize JobTicket")
    }

    pub fn total_tokens(&self) -> u64 {
        u64::from(self.local_steps).saturating_mul(u64::from(self.tokens_per_step))
    }

    /// Validates strict positive, checked, exact-divisible geometry for this ticket (`idea_019`).
    pub fn validate_lease_geometry(&self) -> Result<LeaseGeometry> {
        validate_lease_geometry(
            self.local_steps,
            self.tokens_per_step,
            self.micro_batch,
            self.seq_len,
        )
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
            inner_optim_profile: None,
        };
        let signed = signer.sign(ticket).unwrap();
        verifier.verify(&signed, true).unwrap();

        // Tamper with base_step -> verification MUST fail
        let mut tampered = signed.clone();
        tampered.ticket.base_step = 43;
        assert!(verifier.verify(&tampered, true).is_err());

        // Tamper with inner_optim_profile -> verification MUST fail
        let mut tampered_prof = signed.clone();
        tampered_prof.ticket.inner_optim_profile = Some("normuon_ns5_fresh_v1".into());
        assert!(verifier.verify(&tampered_prof, true).is_err());

        // Signed explicit profile verifies cleanly and rejects any profile mutation
        let mut prof_ticket = signed.ticket.clone();
        prof_ticket.inner_optim_profile = Some("normuon_ns5_fresh_v1".into());
        let signed_prof = signer.sign(prof_ticket).unwrap();
        verifier.verify(&signed_prof, true).unwrap();
        let mut mutated_prof = signed_prof.clone();
        mutated_prof.ticket.inner_optim_profile = Some("adamw_v1".into());
        assert!(verifier.verify(&mutated_prof, true).is_err());

        // Expired ticket -> verification MUST fail when check_expiry=true
        let mut expired = signed.ticket.clone();
        expired.expires_at_unix = 1;
        let signed_exp = signer.sign(expired).unwrap();
        assert!(verifier.verify(&signed_exp, true).is_err());
        assert!(verifier.verify(&signed_exp, false).is_ok());
    }

    #[test]
    fn golden_legacy_ticket_json_and_ed25519_signature_remain_byte_identical() {
        // Exact pre-Sprint-2 legacy JSON payload (ZERO `inner_optim_profile` key!).
        const GOLDEN_LEGACY_JSON: &str = r#"{"ticket_id":"legacy-t-1","volunteer_id":"vol-legacy","base_step":7,"model_spec_sha256":"deadbeef","shard_key":"shards/s0.cgs1","shard_offset_tokens":1024,"local_steps":4,"tokens_per_step":256,"micro_batch":2,"seq_len":64,"seed":999,"upload_key":"deltas/step_7/legacy-t-1.cgpt2","issued_at_unix":1700000000,"expires_at_unix":1700003600}"#;

        let signer = TicketSigner::from_seed_bytes([7u8; 32]);
        let verifier = signer.verifier();

        // Sign the raw legacy bytes directly with ed25519_dalek to establish an immutable legacy sig
        let legacy_sig = signer.signing_key.sign(GOLDEN_LEGACY_JSON.as_bytes());
        let legacy_sig_b64 = B64.encode(legacy_sig.to_bytes());

        // Deserialize into updated JobTicket -> inner_optim_profile MUST default to None
        let parsed: JobTicket = serde_json::from_str(GOLDEN_LEGACY_JSON).unwrap();
        assert_eq!(parsed.inner_optim_profile, None);

        // Re-serialization MUST match legacy bytes identically (skip_serializing_if = Option::is_none)
        let reserialized = parsed.canonical_bytes().unwrap();
        assert_eq!(reserialized, GOLDEN_LEGACY_JSON.as_bytes());

        // Legacy Ed25519 signature MUST verify cleanly under current TicketVerifier!
        let legacy_signed = SignedTicket {
            ticket: parsed,
            signature_b64: legacy_sig_b64,
        };
        verifier.verify(&legacy_signed, false).unwrap();
    }

    #[test]
    fn idea019_lease_geometry_enforces_positive_divisible_checked_products() {
        // Valid aligned cases
        let g = validate_lease_geometry(8, 8192, 2, 2048).unwrap();
        assert_eq!(g.tokens_per_micro, 4096);
        assert_eq!(g.grad_accum, 2);
        assert_eq!(g.total_tokens, 65536);

        let g_stock = validate_lease_geometry(2, 256, 1, 32).unwrap();
        assert_eq!(g_stock.grad_accum, 8);

        // Invalid Astra idea_019 table cases:
        // H=8, M=4096, T=6000 (not divisible -> would skip 15232 tokens!)
        assert!(validate_lease_geometry(8, 6000, 2, 2048).is_err());
        // H=8, M=4096, T=256 (T < M -> would overlap 30720 tokens!)
        assert!(validate_lease_geometry(8, 256, 2, 2048).is_err());
        // Zero dimensions
        assert!(validate_lease_geometry(0, 256, 1, 32).is_err());
        assert!(validate_lease_geometry(2, 0, 1, 32).is_err());
        assert!(validate_lease_geometry(2, 256, 0, 32).is_err());
        assert!(validate_lease_geometry(2, 256, 1, 0).is_err());
    }
}
