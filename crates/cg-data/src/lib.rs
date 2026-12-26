//! Zero-Copy Binary Token Shard Container (`CGS1`) for CrowdGPT v2.
//!
//! Format (`MAGIC = b"CGS1\0\0\1"`):
//! - Compact binary header with `vocab_size`, `token_count`, `doc_count`,
//!   `filter_audit_passed` (enforcing dataset-hygiene policy per `AGENTS.md`),
//!   `content_sha256`, and dataset provenance tag.
//! - Contiguous little-endian `u64` document offsets + `u32` token stream.
//! - Deterministic micro-batch slicing so `cg-client` and `cg-agg` Layer-3 Spot-Audits
//!   read bit-identical token sequences for any `(shard, offset, batch, seq_len)`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const CGS1_MAGIC: &[u8; 8] = b"CGS1\0\0\0\x01";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardHeader {
    pub vocab_size: u32,
    pub token_count: u64,
    pub doc_count: u64,
    pub filter_audit_passed: bool,
    pub content_sha256: String,
    pub source_dataset: String,
}

#[derive(Debug, Clone)]
pub struct TokenShard {
    pub header: ShardHeader,
    pub doc_offsets: Vec<u64>,
    pub tokens: Vec<u32>,
}

impl TokenShard {
    pub fn new(
        vocab_size: u32,
        doc_offsets: Vec<u64>,
        tokens: Vec<u32>,
        source_dataset: impl Into<String>,
        filter_audit_passed: bool,
    ) -> Result<Self> {
        if tokens.is_empty() {
            bail!("token shard cannot be empty");
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
            bail!("token id {bad} >= vocab_size {vocab_size}");
        }
        let mut hasher = Sha256::new();
        for &o in &doc_offsets {
            hasher.update(o.to_le_bytes());
        }
        for &t in &tokens {
            hasher.update(t.to_le_bytes());
        }
        let content_sha256 = hex::encode(hasher.finalize());
        let header = ShardHeader {
            vocab_size,
            token_count: tokens.len() as u64,
            doc_count: doc_offsets.len() as u64,
            filter_audit_passed,
            content_sha256,
            source_dataset: source_dataset.into(),
        };
        Ok(Self {
            header,
            doc_offsets,
            tokens,
        })
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        let src_bytes = self.header.source_dataset.as_bytes();
        if src_bytes.len() > u16::MAX as usize {
            bail!("source_dataset name too long");
        }
        let sha_raw = hex::decode(&self.header.content_sha256)?;
        let total = 8 + 4 + 8 + 8 + 1 + 7 + 32 + 2 + src_bytes.len()
            + self.doc_offsets.len() * 8
            + self.tokens.len() * 4;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(CGS1_MAGIC);
        out.extend_from_slice(&self.header.vocab_size.to_le_bytes());
        out.extend_from_slice(&self.header.token_count.to_le_bytes());
        out.extend_from_slice(&self.header.doc_count.to_le_bytes());
        out.push(u8::from(self.header.filter_audit_passed));
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&sha_raw);
        out.extend_from_slice(&(src_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(src_bytes);
        for &o in &self.doc_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for &t in &self.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self> {
        let min_hdr = 8 + 4 + 8 + 8 + 1 + 7 + 32 + 2;
        if bytes.len() < min_hdr {
            bail!("CGS1 shard truncated (< {min_hdr} bytes)");
        }
        if &bytes[0..8] != CGS1_MAGIC {
            bail!("invalid CGS1 magic bytes");
        }
        let vocab_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let token_count = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
        let doc_count = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
        let filter_audit_passed = bytes[28] != 0;
        let expected_sha = &bytes[36..68];
        let src_len = u16::from_le_bytes(bytes[68..70].try_into().unwrap()) as usize;
        let body_start = 70 + src_len;
        if bytes.len() < body_start {
            bail!("CGS1 shard source_dataset truncated");
        }
        let source_dataset = std::str::from_utf8(&bytes[70..body_start])
            .context("invalid UTF-8 source_dataset in CGS1")?
            .to_owned();

        let expected_body = doc_count
            .checked_mul(8)
            .and_then(|d| token_count.checked_mul(4).and_then(|t| d.checked_add(t)))
            .context("CGS1 size overflow")?;
        let body = &bytes[body_start..];
        if body.len() != expected_body {
            bail!("CGS1 body length {} != expected {expected_body}", body.len());
        }

        let actual_sha: [u8; 32] = Sha256::digest(body).into();
        if actual_sha.as_slice() != expected_sha {
            bail!("CGS1 shard SHA-256 verification failed");
        }

        let doc_bytes = doc_count * 8;
        let mut doc_offsets = Vec::with_capacity(doc_count);
        for c in body[..doc_bytes].chunks_exact(8) {
            doc_offsets.push(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let mut tokens = Vec::with_capacity(token_count);
        for c in body[doc_bytes..].chunks_exact(4) {
            let t = u32::from_le_bytes(c.try_into().unwrap());
            if t >= vocab_size {
                bail!("CGS1 token id {t} >= vocab_size {vocab_size}");
            }
            tokens.push(t);
        }

        Ok(Self {
            header: ShardHeader {
                vocab_size,
                token_count: token_count as u64,
                doc_count: doc_count as u64,
                filter_audit_passed,
                content_sha256: hex::encode(actual_sha),
                source_dataset,
            },
            doc_offsets,
            tokens,
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        }
        fs::write(path, self.encode_bytes()?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read shard '{}'", path.display()))?;
        Self::decode_bytes(&bytes)
    }

    /// Deterministically slices `batch * (seq_len + 1)` tokens starting at `offset_tokens`.
    pub fn sample_microbatch(&self, offset_tokens: u64, batch: usize, seq_len: usize) -> Vec<i64> {
        let n = self.tokens.len();
        let row_len = seq_len + 1;
        let mut out = Vec::with_capacity(batch * row_len);
        let mut cursor = (offset_tokens as usize) % n;
        for _ in 0..batch {
            for j in 0..row_len {
                out.push(i64::from(self.tokens[(cursor + j) % n]));
            }
            cursor = (cursor + seq_len) % n;
        }
        out
    }

    /// Generates a deterministic, **learnable** structured synthetic corpus (repeating n-gram motifs
    /// with controlled local variation) for single-box E2E tests and Canary Loss-Gate verification.
    pub fn synthetic_structured(
        vocab_size: u32,
        n_tokens: usize,
        seed: u64,
        source_dataset: impl Into<String>,
    ) -> Result<Self> {
        let v = vocab_size.max(32);
        let mut state = seed.max(1);
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // Build 8 recurring 12-token phrase templates so a small LM genuinely learns next-token structure
        let mut motifs: Vec<Vec<u32>> = Vec::new();
        for m in 0..8u32 {
            let base = (m * 17 + 5) % v;
            let phrase: Vec<u32> = (0..12u32).map(|k| (base + k * 3 + (k % 2)) % v).collect();
            motifs.push(phrase);
        }

        let mut tokens = Vec::with_capacity(n_tokens);
        let mut doc_offsets = vec![0u64];
        let mut phrase_id = (next_u64() as usize) % motifs.len();
        while tokens.len() < n_tokens {
            let phrase = &motifs[phrase_id];
            for &tok in phrase {
                if tokens.len() >= n_tokens {
                    break;
                }
                tokens.push(tok);
            }
            // Deterministic Markov transition between motifs (85% next motif, 15% jump)
            if (next_u64() % 100) < 85 {
                phrase_id = (phrase_id + 1) % motifs.len();
            } else {
                phrase_id = (next_u64() as usize) % motifs.len();
                if tokens.len() < n_tokens {
                    doc_offsets.push(tokens.len() as u64);
                }
            }
        }

        Self::new(vocab_size, doc_offsets, tokens, source_dataset, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cgs1_shard_roundtrip_and_tamper_rejection() {
        let shard = TokenShard::synthetic_structured(256, 4096, 42, "synthetic-audit-clean").unwrap();
        let bytes = shard.encode_bytes().unwrap();
        let dec = TokenShard::decode_bytes(&bytes).unwrap();
        assert_eq!(dec.header, shard.header);
        assert_eq!(dec.tokens, shard.tokens);
        assert!(dec.header.filter_audit_passed);

        let batch = dec.sample_microbatch(10, 2, 32);
        assert_eq!(batch.len(), 2 * 33);

        // Corrupt last byte -> SHA-256 check fails
        let mut bad = bytes;
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        assert!(TokenShard::decode_bytes(&bad).is_err());
    }
}
