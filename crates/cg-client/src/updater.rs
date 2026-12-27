//! Ed25519-Signed Self-Updater for CrowdGPT v2 Single-Binary Volunteer Clients.
//!
//! Security chain:
//! 1. Verifies Ed25519 signature over canonical `ReleaseManifest` JSON against the pinned release
//!    public key BEFORE parsing URLs or downloading anything.
//! 2. Checks target triple (`linux-x86_64`, `windows-x86_64`, `macos-aarch64`) & SemVer ordering.
//! 3. Downloads release binary over HTTPS (rustls) and verifies exact SHA-256 against the signed
//!    `binary_sha256` BEFORE touching the local binary.
//! 4. Atomically stages & replaces the running executable (`.new` -> `.bak` -> rename + `chmod +x`).

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseArtifact {
    /// Target identifier: `linux-x86_64`, `windows-x86_64`, or `macos-aarch64`.
    pub target: String,
    pub download_url: String,
    /// Lowercase hex SHA-256 of the raw binary file.
    pub binary_sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub version: String,
    pub published_at_unix: u64,
    pub release_notes: String,
    pub artifacts: Vec<ReleaseArtifact>,
}

impl ReleaseManifest {
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).context("serialize ReleaseManifest")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedReleaseManifest {
    pub manifest: ReleaseManifest,
    /// Base64-encoded 64-byte Ed25519 signature over `manifest.canonical_bytes()`.
    pub signature_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCheckReport {
    pub current_version: String,
    pub latest_version: String,
    pub target: String,
    pub update_available: bool,
    pub applied: bool,
    pub verified_sha256: Option<String>,
    pub release_notes: String,
}

pub fn current_target_triple() -> &'static str {
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    {
        "linux-x86_64-cuda"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm", not(feature = "cuda")))]
    {
        "linux-x86_64-rocm"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64", not(feature = "cuda"), not(feature = "rocm")))]
    {
        "linux-x86_64"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64", feature = "cuda"))]
    {
        "windows-x86_64-cuda"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64", not(feature = "cuda")))]
    {
        "windows-x86_64"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-aarch64"
    }
    #[cfg(not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )))]
    {
        "unknown"
    }
}

fn parse_semver(v: &str) -> (u64, u64, u64) {
    let clean = v.trim().trim_start_matches('v');
    let mut parts = clean.split('.').map(|p| {
        p.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse::<u64>()
            .unwrap_or(0)
    });
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    parse_semver(candidate) > parse_semver(current)
}

/// Signs a `ReleaseManifest` with a 32-byte Ed25519 secret seed hex (used in release CI).
pub fn sign_release_manifest(
    manifest: ReleaseManifest,
    secret_seed_hex: &str,
) -> Result<(SignedReleaseManifest, String)> {
    let raw = hex::decode(secret_seed_hex.trim()).context("decode Ed25519 release seed hex")?;
    let arr: [u8; 32] = raw
        .try_into()
        .map_err(|_| anyhow::anyhow!("Ed25519 release seed must be 32 bytes"))?;
    let signing_key = SigningKey::from_bytes(&arr);
    let payload = manifest.canonical_bytes()?;
    let sig = signing_key.sign(&payload);
    let pub_hex = hex::encode(signing_key.verifying_key().to_bytes());
    Ok((
        SignedReleaseManifest {
            manifest,
            signature_b64: B64.encode(sig.to_bytes()),
        },
        pub_hex,
    ))
}

/// Verifies a `SignedReleaseManifest` against the pinned Ed25519 public key (hex).
pub fn verify_release_manifest(
    signed: &SignedReleaseManifest,
    public_key_hex: &str,
) -> Result<()> {
    let raw_pk = hex::decode(public_key_hex.trim()).context("decode Ed25519 public key hex")?;
    let pk_arr: [u8; 32] = raw_pk
        .try_into()
        .map_err(|_| anyhow::anyhow!("Ed25519 public key must be 32 bytes"))?;
    let vk = VerifyingKey::from_bytes(&pk_arr).context("invalid Ed25519 public key")?;

    let sig_raw = B64
        .decode(&signed.signature_b64)
        .context("decode release signature base64")?;
    let sig_arr: [u8; 64] = sig_raw
        .try_into()
        .map_err(|_| anyhow::anyhow!("Ed25519 signature must be 64 bytes"))?;
    let sig = Signature::from_bytes(&sig_arr);

    let payload = signed.manifest.canonical_bytes()?;
    vk.verify(&payload, &sig)
        .context("Ed25519 release manifest signature verification FAILED")?;
    Ok(())
}

/// Verifies downloaded binary bytes against the signed SHA-256 digest and atomically replaces
/// `target_exe` on disk (`.new` -> `.bak` -> rename + `chmod +x` on Unix).
pub fn verify_and_install_binary(
    binary_bytes: &[u8],
    expected_sha256: &str,
    target_exe: &Path,
) -> Result<String> {
    let actual_sha = hex::encode(Sha256::digest(binary_bytes));
    if actual_sha != expected_sha256.trim().to_ascii_lowercase() {
        bail!(
            "downloaded binary SHA-256 mismatch! expected={expected_sha256}, actual={actual_sha}"
        );
    }

    let staged = target_exe.with_extension("new");
    let backup = target_exe.with_extension("bak");
    fs::write(&staged, binary_bytes)
        .with_context(|| format!("stage updated binary at '{}'", staged.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&staged, fs::Permissions::from_mode(0o755))?;
    }

    if target_exe.exists() {
        let _ = fs::remove_file(&backup);
        fs::rename(target_exe, &backup)
            .with_context(|| format!("backup existing binary to '{}'", backup.display()))?;
    }
    if let Err(e) = fs::rename(&staged, target_exe) {
        // Rollback backup if atomic swap fails
        let _ = fs::rename(&backup, target_exe);
        return Err(e).context("swap staged binary into place");
    }
    Ok(actual_sha)
}

/// Fetches a signed release manifest over HTTP(S), verifies Ed25519 signature, and optionally
/// downloads + SHA-256 verifies + atomically applies the update.
pub async fn check_or_apply_update(
    manifest_url: &str,
    public_key_hex: &str,
    apply: bool,
    target_override: Option<&str>,
) -> Result<UpdateCheckReport> {
    let http = reqwest::Client::new();
    let resp = http
        .get(manifest_url)
        .send()
        .await
        .with_context(|| format!("GET release manifest '{manifest_url}'"))?;
    if !resp.status().is_success() {
        bail!("GET release manifest failed with HTTP {}", resp.status());
    }
    let signed: SignedReleaseManifest = resp.json().await?;
    verify_release_manifest(&signed, public_key_hex)?;

    let current = env!("CARGO_PKG_VERSION").to_owned();
    let target = target_override
        .map(str::to_owned)
        .unwrap_or_else(|| current_target_triple().to_owned());
    let newer = is_newer_version(&current, &signed.manifest.version);

    let mut applied = false;
    let mut verified_sha = None;

    if newer && apply {
        let art = signed
            .manifest
            .artifacts
            .iter()
            .find(|a| a.target == target)
            .with_context(|| format!("no release artifact for target '{target}'"))?;
        let bin_resp = http
            .get(&art.download_url)
            .send()
            .await
            .with_context(|| format!("download update binary '{}'", art.download_url))?;
        if !bin_resp.status().is_success() {
            bail!("download update binary failed with HTTP {}", bin_resp.status());
        }
        let bytes = bin_resp.bytes().await?;
        let cur_exe = std::env::current_exe().context("resolve current executable path")?;
        let sha = verify_and_install_binary(&bytes, &art.binary_sha256, &cur_exe)?;
        verified_sha = Some(sha);
        applied = true;
    }

    Ok(UpdateCheckReport {
        current_version: current,
        latest_version: signed.manifest.version,
        target,
        update_available: newer,
        applied,
        verified_sha256: verified_sha,
        release_notes: signed.manifest.release_notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ed25519_updater_verifies_manifest_and_blocks_tampered_binary() {
        let seed_hex = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
        let payload = b"crowdgpt-v2-release-binary-v0.2.0";
        let sha = hex::encode(Sha256::digest(payload));

        let manifest = ReleaseManifest {
            version: "0.2.0".into(),
            published_at_unix: 1_800_000_000,
            release_notes: "Phase 4 release".into(),
            artifacts: vec![ReleaseArtifact {
                target: "linux-x86_64".into(),
                download_url: "https://example.invalid/crowdgpt-client".into(),
                binary_sha256: sha.clone(),
                size_bytes: payload.len() as u64,
            }],
        };

        let (signed, pub_hex) = sign_release_manifest(manifest, seed_hex).unwrap();
        verify_release_manifest(&signed, &pub_hex).unwrap();
        assert!(is_newer_version("0.1.0", &signed.manifest.version));
        assert!(!is_newer_version("0.2.0", &signed.manifest.version));

        // Tamper manifest version -> Ed25519 verification MUST reject
        let mut tampered = signed.clone();
        tampered.manifest.version = "9.9.9".into();
        assert!(verify_release_manifest(&tampered, &pub_hex).is_err());

        // Atomic install on temp path + SHA-256 mismatch rejection
        let tmp_exe = std::env::temp_dir().join(format!("cg_upd_test_{}.bin", std::process::id()));
        fs::write(&tmp_exe, b"old-binary").unwrap();
        assert!(verify_and_install_binary(b"corrupted-bytes", &sha, &tmp_exe).is_err());
        assert_eq!(fs::read(&tmp_exe).unwrap(), b"old-binary");

        let got_sha = verify_and_install_binary(payload, &sha, &tmp_exe).unwrap();
        assert_eq!(got_sha, sha);
        assert_eq!(fs::read(&tmp_exe).unwrap(), payload);

        let _ = fs::remove_file(&tmp_exe);
        let _ = fs::remove_file(tmp_exe.with_extension("bak"));
    }
}
