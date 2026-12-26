//! Decoupled Data Plane for CrowdGPT v2:
//! - `LocalObjectStore` (Single-Box Dev Mode): atomic disk storage + HMAC-SHA256 presigned HTTP URLs
//!   served by `cg-coord` so dev and production execute the exact same HTTP GET/PUT presigned flow!
//! - `S3ObjectStore` (Production Cloudflare R2 / AWS S3 / MinIO): pure-Rust AWS Signature Version 4
//!   (`SigV4`) presigned GET/PUT URL generator + `reqwest` client (zero heavyweight AWS SDK).

use anyhow::{Context, Result, bail};
use cg_proto::{NutritionReport, unix_now_secs};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Pure-Rust RFC-2104 HMAC-SHA256 using workspace `sha2`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut k_pad = [0u8; BLOCK];
    if key.len() > BLOCK {
        let hashed = Sha256::digest(key);
        k_pad[..32].copy_from_slice(&hashed);
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k_pad[i];
        opad[i] ^= k_pad[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

/// Validates and normalizes an object key, blocking path traversal (`..`, absolute paths, NUL).
pub fn sanitize_key(key: &str) -> Result<String> {
    let trimmed = key.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\0') {
        bail!("empty or invalid object key");
    }
    let mut parts = Vec::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(s) => {
                let st = s.to_str().context("non-UTF8 object key segment")?;
                parts.push(st);
            }
            _ => bail!("illegal path traversal component in object key '{key}'"),
        }
    }
    Ok(parts.join("/"))
}

/// Signs a local single-box presigned URL token (`op` = `"get"` or `"put"`).
pub fn sign_local_url_token(secret: &[u8], op: &str, key: &str, expires_unix: u64) -> String {
    let payload = format!("{op}\n{key}\n{expires_unix}");
    hex::encode(hmac_sha256(secret, payload.as_bytes()))
}

/// Verifies a local single-box presigned URL token + expiry.
pub fn verify_local_url_token(
    secret: &[u8],
    op: &str,
    key: &str,
    expires_unix: u64,
    sig_hex: &str,
) -> Result<()> {
    let clean = sanitize_key(key)?;
    if unix_now_secs() > expires_unix {
        bail!("presigned local URL expired for '{clean}'");
    }
    let expected = sign_local_url_token(secret, op, &clean, expires_unix);
    // Constant-time byte comparison
    if expected.len() != sig_hex.len() {
        bail!("invalid presigned URL signature");
    }
    let mut diff = 0u8;
    for (a, b) in expected.bytes().zip(sig_hex.bytes()) {
        diff |= a ^ b;
    }
    if diff != 0 {
        bail!("invalid presigned URL signature");
    }
    Ok(())
}

/// Single-box local disk object store with atomic writes and HMAC-SHA256 presigned URLs.
#[derive(Debug, Clone)]
pub struct LocalObjectStore {
    pub root: PathBuf,
    pub public_base_url: String,
    pub signing_secret: Vec<u8>,
}

impl LocalObjectStore {
    pub fn new(
        root: impl Into<PathBuf>,
        public_base_url: impl Into<String>,
        signing_secret: impl Into<Vec<u8>>,
    ) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            public_base_url: public_base_url.into().trim_end_matches('/').to_owned(),
            signing_secret: signing_secret.into(),
        })
    }

    pub fn resolve_path(&self, key: &str) -> Result<PathBuf> {
        let clean = sanitize_key(key)?;
        Ok(self.root.join(clean))
    }

    pub fn put_bytes_sync(&self, key: &str, data: &[u8]) -> Result<String> {
        let target = self.resolve_path(key)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = target.with_extension(format!(
            "tmp.{}.{}",
            std::process::id(),
            unix_now_secs()
        ));
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &target)?;
        Ok(hex::encode(Sha256::digest(data)))
    }

    pub fn get_bytes_sync(&self, key: &str) -> Result<Vec<u8>> {
        let target = self.resolve_path(key)?;
        fs::read(&target).with_context(|| format!("read object '{key}'"))
    }

    pub fn exists_sync(&self, key: &str) -> bool {
        self.resolve_path(key).map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn presign_get(&self, key: &str, ttl_secs: u64) -> Result<String> {
        let clean = sanitize_key(key)?;
        let exp = unix_now_secs() + ttl_secs;
        let sig = sign_local_url_token(&self.signing_secret, "get", &clean, exp);
        Ok(format!(
            "{}/v2/objects/{clean}?op=get&exp={exp}&sig={sig}",
            self.public_base_url
        ))
    }

    pub fn presign_put(&self, key: &str, ttl_secs: u64) -> Result<String> {
        let clean = sanitize_key(key)?;
        let exp = unix_now_secs() + ttl_secs;
        let sig = sign_local_url_token(&self.signing_secret, "put", &clean, exp);
        Ok(format!(
            "{}/v2/objects/{clean}?op=put&exp={exp}&sig={sig}",
            self.public_base_url
        ))
    }
}

/// Pure-Rust AWS S3 / Cloudflare R2 SigV4 configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S3Config {
    /// e.g. `https://<account>.r2.cloudflarestorage.com` or `https://s3.eu-central-1.amazonaws.com`
    pub endpoint_url: String,
    pub bucket: String,
    /// `"auto"` for Cloudflare R2, or AWS region like `"eu-central-1"`.
    pub region: String,
    pub access_key_id: String,
    pub secret_access_key: String,
}

#[derive(Debug, Clone)]
pub struct S3ObjectStore {
    pub config: S3Config,
    http: reqwest::Client,
}

fn uri_encode(input: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved || (!encode_slash && b == b'/') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Converts Unix timestamp (seconds) into `(YYYYMMDD, YYYYMMDDTHHMMSSZ)` without external date crates.
fn format_amz_utc(unix_secs: u64) -> (String, String) {
    let secs_of_day = unix_secs % 86_400;
    let h = secs_of_day / 3600;
    let m = (secs_of_day % 3600) / 60;
    let s = secs_of_day % 60;

    // Howard Hinnant civil-from-days algorithm (exact Gregorian calendar)
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };

    let date_stamp = format!("{yr:04}{mo:02}{d:02}");
    let amz_date = format!("{date_stamp}T{h:02}{m:02}{s:02}Z");
    (date_stamp, amz_date)
}

impl S3ObjectStore {
    pub fn new(config: S3Config) -> Self {
        Self {
            config,
            http: reqwest::Client::new(),
        }
    }

    /// Generates an AWS Signature Version 4 (`AWS4-HMAC-SHA256`) presigned URL for `GET` or `PUT`.
    pub fn presign(&self, method: &str, key: &str, ttl_secs: u64) -> Result<String> {
        let clean = sanitize_key(key)?;
        let endpoint = self.config.endpoint_url.trim_end_matches('/');
        let host = endpoint
            .strip_prefix("https://")
            .or_else(|| endpoint.strip_prefix("http://"))
            .context("S3 endpoint_url must start with https:// or http://")?
            .split('/')
            .next()
            .unwrap_or("");

        let (date_stamp, amz_date) = format_amz_utc(unix_now_secs());
        let credential_scope = format!("{date_stamp}/{}/s3/aws4_request", self.config.region);
        let credential = format!("{}/{credential_scope}", self.config.access_key_id);
        let canonical_uri = format!(
            "/{}/{}",
            uri_encode(&self.config.bucket, true),
            uri_encode(&clean, false)
        );
        let canonical_query = format!(
            "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={}&X-Amz-Date={amz_date}&X-Amz-Expires={ttl_secs}&X-Amz-SignedHeaders=host",
            uri_encode(&credential, true)
        );
        let canonical_headers = format!("host:{host}\n");
        let canonical_request = format!(
            "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\nhost\nUNSIGNED-PAYLOAD"
        );
        let req_hash = hex::encode(Sha256::digest(canonical_request.as_bytes()));
        let string_to_sign =
            format!("AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{req_hash}");

        let k_secret = format!("AWS4{}", self.config.secret_access_key);
        let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
        let k_region = hmac_sha256(&k_date, self.config.region.as_bytes());
        let k_service = hmac_sha256(&k_region, b"s3");
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

        Ok(format!(
            "{endpoint}{canonical_uri}?{canonical_query}&X-Amz-Signature={signature}"
        ))
    }

    pub async fn put_bytes(&self, key: &str, data: Vec<u8>) -> Result<String> {
        let sha = hex::encode(Sha256::digest(&data));
        let url = self.presign("PUT", key, 600)?;
        http_put_bytes(&self.http, &url, data).await?;
        Ok(sha)
    }

    pub async fn get_bytes(&self, key: &str) -> Result<Vec<u8>> {
        let url = self.presign("GET", key, 600)?;
        http_get_bytes(&self.http, &url).await
    }
}

/// Unified Data Plane backend enum (zero-overhead static dispatch for `cg-coord` and `cg-agg`).
#[derive(Debug, Clone)]
pub enum DataPlaneStore {
    Local(LocalObjectStore),
    S3(S3ObjectStore),
}

impl DataPlaneStore {
    pub async fn put_bytes(&self, key: &str, data: Vec<u8>) -> Result<String> {
        match self {
            Self::Local(l) => l.put_bytes_sync(key, &data),
            Self::S3(s) => s.put_bytes(key, data).await,
        }
    }

    pub async fn get_bytes(&self, key: &str) -> Result<Vec<u8>> {
        match self {
            Self::Local(l) => l.get_bytes_sync(key),
            Self::S3(s) => s.get_bytes(key).await,
        }
    }

    pub fn presign_get(&self, key: &str, ttl_secs: u64) -> Result<String> {
        match self {
            Self::Local(l) => l.presign_get(key, ttl_secs),
            Self::S3(s) => s.presign("GET", key, ttl_secs),
        }
    }

    pub fn presign_put(&self, key: &str, ttl_secs: u64) -> Result<String> {
        match self {
            Self::Local(l) => l.presign_put(key, ttl_secs),
            Self::S3(s) => s.presign("PUT", key, ttl_secs),
        }
    }

    pub async fn publish_nutrition(&self, report: &NutritionReport) -> Result<String> {
        let bytes = serde_json::to_vec_pretty(report)?;
        self.put_bytes("nutrition.json", bytes).await
    }
}

/// Shared presigned HTTP GET helper (identical code path for Local Dev & S3/R2!).
pub async fn http_get_bytes(client: &reqwest::Client, url: &str) -> Result<Vec<u8>> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("HTTP GET {url}"))?;
    if !resp.status().is_success() {
        bail!("HTTP GET {url} failed with status {}", resp.status());
    }
    Ok(resp.bytes().await?.to_vec())
}

/// Shared presigned HTTP PUT helper (identical code path for Local Dev & S3/R2!).
pub async fn http_put_bytes(client: &reqwest::Client, url: &str, data: Vec<u8>) -> Result<()> {
    let resp = client
        .put(url)
        .body(data)
        .send()
        .await
        .with_context(|| format!("HTTP PUT {url}"))?;
    if !resp.status().is_success() {
        bail!("HTTP PUT {url} failed with status {}", resp.status());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_presigned_token_and_path_traversal_guard() {
        let secret = b"super-secret-dev-key";
        let exp = unix_now_secs() + 300;
        let sig = sign_local_url_token(secret, "put", "deltas/job1.cgpt2", exp);
        verify_local_url_token(secret, "put", "deltas/job1.cgpt2", exp, &sig).unwrap();
        // Wrong op rejected
        assert!(verify_local_url_token(secret, "get", "deltas/job1.cgpt2", exp, &sig).is_err());
        // Path traversal rejected
        assert!(sanitize_key("../etc/passwd").is_err());
        assert!(sanitize_key("a/../../b").is_err());
    }

    #[test]
    fn s3_sigv4_presigned_url_is_well_formed() {
        let s3 = S3ObjectStore::new(S3Config {
            endpoint_url: "https://example.r2.cloudflarestorage.com".into(),
            bucket: "crowdgpt-v2".into(),
            region: "auto".into(),
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
        });
        let url = s3.presign("PUT", "deltas/step_1/job.cgpt2", 900).unwrap();
        assert!(url.starts_with("https://example.r2.cloudflarestorage.com/crowdgpt-v2/deltas/step_1/job.cgpt2?"));
        assert!(url.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        assert!(url.contains("X-Amz-Signature="));
    }
}
