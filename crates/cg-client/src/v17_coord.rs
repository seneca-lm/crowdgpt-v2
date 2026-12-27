//! Native CrowdGPT v1.7 Live Coordinator HTTP Protocol Adapter (`--v17`).
//!
//! Wire-compatible with `crowdgpt/client/transfer/{task_fetch,weights,dataset,delta_encode,upload,chunked_upload}.py`
//! and `crowdgpt/client/device/burn_backend.py`:
//! - Polls `GET /fl/round_status` and `GET /fl/task?format=bf16&skip_weights=true` (plus inline fallback).
//! - Reuses content-addressed HuggingFace weight blobs in `<state_dir>/hf_weights/blobs/`
//!   (zero re-download when sharing `~/crowdgpt-client/checkpoints`!).
//! - Streams token shard slices via HTTP Range requests (`chunk_{:04d}.bin`, uint16/uint32).
//! - Trains on `BurnComputeEngine`, computes deltas (`theta_end - theta_start`), encodes bit-exact
//!   `SPK3` + `SPK2` (124 FP32 control spans + 1/16 2-bit Lloyd-Max + optional solo FP16 error feedback)
//!   and sparse Engram (`q4` or `bf16`), gzips (`u32_le(meta_len) + meta_json + base_block + engram_tail`),
//!   and submits via `POST /fl/submit` (direct) or `POST /fl/submit/{init,chunk,finalize,status}` (chunked).
//! - Emits exact `burn_backend.py` log lines (`[status]`, `[train]`, `[progress]`, `Round N`, etc.).

use anyhow::{Context, Result, bail};
use cg_codec::spk3::{
    EngramDeltaCodec, SPK3_MODEL_PARAMS, encode_engram_sparse_delta, encode_spk2, encode_spk3_flat,
    spk3_control_ranges_from_sizes,
};
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::{BurnComputeEngine, load_v17_flat_blobs, weights::parameter_layout};
use cg_proto::ModelSpec;
use flate2::{Compression, write::GzEncoder};
use half::{bf16, f16};
use reqwest::header::{AUTHORIZATION, CONTENT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MAX_DIRECT_UPLOAD_BYTES: usize = 95 * 1024 * 1024;
const DEFAULT_CHUNK_UPLOAD_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_CLIENT_VERSION: &str = "4.10.0";
const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

#[derive(Debug, Clone)]
pub struct V17ClientConfig {
    pub server_url: String,
    pub device: BackendChoice,
    pub layout: String,
    pub vram_limit_bytes: u64,
    pub max_rounds: usize,
    pub token: Option<String>,
    pub anon: bool,
    pub state_dir: PathBuf,
    pub requested_batch: usize,
    pub default_seq_len: usize,
    /// Optional model specification override (defaults to `ModelSpec::crowd_v1_7()`).
    pub spec: ModelSpec,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct V17RoundStatus {
    #[serde(default)]
    pub current_round: u64,
    #[serde(default)]
    pub status: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct V17CrossCheckConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub target_seed: Option<u64>,
    #[serde(default)]
    pub target_local_steps: Option<usize>,
    #[serde(default)]
    pub target_batch_size: Option<usize>,
    #[serde(default)]
    pub target_accum_steps: Option<usize>,
    #[serde(default)]
    pub target_delta_codec: Option<String>,
    #[serde(default)]
    pub target_sparse_frac: Option<f32>,
    #[serde(default)]
    pub target_engram_codec: Option<String>,
    #[serde(default)]
    pub target_lr: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct V17DatasetConfig {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub chunk_idx: Option<usize>,
    #[serde(default)]
    pub slice_size: Option<usize>,
    #[serde(default)]
    pub slot: Option<usize>,
    #[serde(default)]
    pub token_bytes: Option<usize>,
    /// Direct URL override (used by local mock/LAN coordinators during integration tests).
    #[serde(default)]
    pub chunk_url: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct V17ModelConfig {
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub version: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct V17TaskMetadata {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub global_step: u64,
    #[serde(default)]
    pub local_steps: Option<usize>,
    #[serde(default)]
    pub model_size: Option<usize>,
    #[serde(default)]
    pub engram_params: Option<usize>,
    #[serde(default)]
    pub hf_repo: Option<String>,
    #[serde(default)]
    pub hf_revision: Option<String>,
    #[serde(default)]
    pub model_url: Option<String>,
    #[serde(default)]
    pub engram_url: Option<String>,
    #[serde(default)]
    pub model_sha256: Option<String>,
    #[serde(default)]
    pub engram_sha256: Option<String>,
    #[serde(default)]
    pub model_config: Option<V17ModelConfig>,
    #[serde(default)]
    pub dataset_config: Option<V17DatasetConfig>,
    #[serde(default)]
    pub cross_check: Option<V17CrossCheckConfig>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct V17SubmitMeta {
    pub task_id: String,
    pub global_step: u64,
    pub steps_completed: usize,
    pub tokens_processed: usize,
    pub avg_loss: f32,
    pub lora_rank: u32,
    pub is_delta: bool,
    pub weight_format: String,
    pub has_engram: bool,
    pub engram_sparse_count: usize,
    pub engram_codec: String,
    pub delta_codec: String,
    pub base_codec: String,
    pub base_bytes: usize,
    pub base_count: usize,
    pub error_feedback_used: bool,
}

#[derive(Debug, Clone)]
pub struct V17RoundOutcome {
    pub task_id: String,
    pub global_step: u64,
    pub steps_completed: usize,
    pub tokens_processed: usize,
    pub avg_loss: f32,
    pub observed_tok_s: f64,
    pub compressed_delta_bytes: usize,
    pub accepted: bool,
}

pub struct V17CoordinatorClient {
    cfg: V17ClientConfig,
    http: reqwest::Client,
    device_id: String,
    client_version: String,
    engine: Option<BurnComputeEngine>,
    solo_ef_residual: Option<Vec<f16>>,
}

impl V17CoordinatorClient {
    pub fn new(cfg: V17ClientConfig) -> Result<Self> {
        std::fs::create_dir_all(&cfg.state_dir)?;
        let device_id = load_or_create_device_id(&cfg.state_dir)?;
        let client_version = std::env::var("CROWDGPT_CLIENT_VERSION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_CLIENT_VERSION.to_owned());
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;
        Ok(Self {
            cfg,
            http,
            device_id,
            client_version,
            engine: None,
            solo_ef_residual: None,
        })
    }

    fn base_headers(&self) -> HeaderMap {
        let mut h = HeaderMap::new();
        if !self.cfg.anon {
            if let Some(tok) = &self.cfg.token {
                if let Ok(v) = HeaderValue::from_str(&format!("Bearer {tok}")) {
                    h.insert(AUTHORIZATION, v);
                }
            }
        }
        let insert_str = |map: &mut HeaderMap, name: &'static str, val: &str| {
            if let Ok(hv) = HeaderValue::from_str(val) {
                map.insert(HeaderName::from_static(name), hv);
            }
        };
        insert_str(&mut h, "x-client-device", &self.device_id);
        insert_str(&mut h, "x-client-version", &self.client_version);
        insert_str(&mut h, "x-client-engram-codec", "q4,bf16");
        insert_str(&mut h, "x-client-model-versions", "v1.6,v1.7");
        insert_str(&mut h, "x-client-deltanet-kernel", "cubecl");
        h
    }

    fn base_url(&self) -> &str {
        self.cfg.server_url.trim_end_matches('/')
    }

    async fn fetch_round_status(&self) -> Result<Option<V17RoundStatus>> {
        let url = format!("{}/fl/round_status", self.base_url());
        let resp = self
            .http
            .get(&url)
            .headers(self.base_headers())
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .context("GET /fl/round_status")?;
        if resp.status().as_u16() == 403 || resp.status().as_u16() == 426 {
            let status = resp.status();
            let detail = resp.text().await.unwrap_or_default();
            bail!("coordinator rejected /fl/round_status (HTTP {status}): {detail}");
        }
        if !resp.status().is_success() {
            return Ok(None);
        }
        let st: V17RoundStatus = resp.json().await.context("parse /fl/round_status JSON")?;
        Ok(Some(st))
    }

    async fn fetch_task_metadata(&self) -> Result<Option<V17TaskMetadata>> {
        let url = format!("{}/fl/task?format=bf16&skip_weights=true", self.base_url());
        let resp = self
            .http
            .get(&url)
            .headers(self.base_headers())
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .context("GET /fl/task?format=bf16&skip_weights=true")?;

        let code = resp.status().as_u16();
        if code == 403 || code == 426 {
            let detail = resp.text().await.unwrap_or_default();
            bail!("coordinator rejected /fl/task (HTTP {code}): {detail}");
        }
        if resp
            .headers()
            .get("x-status")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("wait"))
        {
            return Ok(None);
        }
        if code != 200 {
            return Ok(None);
        }

        let ct = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ct.contains("json") {
            let md: V17TaskMetadata = resp.json().await.context("parse /fl/task JSON")?;
            if md.status.as_deref() == Some("wait") {
                return Ok(None);
            }
            return Ok(Some(md));
        }

        let raw = resp.bytes().await?;
        if raw.len() < 4 {
            bail!("truncated binary /fl/task response ({} bytes)", raw.len());
        }
        let ml = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if 4 + ml > raw.len() {
            bail!("truncated /fl/task metadata length {ml} > {}", raw.len() - 4);
        }
        let md: V17TaskMetadata =
            serde_json::from_slice(&raw[4..4 + ml]).context("parse binary /fl/task header JSON")?;
        Ok(Some(md))
    }

    async fn resolve_weight_blob(
        &self,
        role: &str,
        explicit_url: Option<&str>,
        hf_repo: Option<&str>,
        hf_rev: Option<&str>,
        expected_sha256: Option<&str>,
    ) -> Result<PathBuf> {
        let blobs_dir = self.cfg.state_dir.join("hf_weights").join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;

        // 1. Check content-addressed cache first if SHA-256 is known (zero re-download!)
        if let Some(sha) = expected_sha256 {
            let clean_sha = sha.trim().to_ascii_lowercase();
            let prefix = format!("{role}__{clean_sha}__");
            if let Ok(entries) = std::fs::read_dir(&blobs_dir) {
                for ent in entries.flatten() {
                    if let Some(name) = ent.file_name().to_str() {
                        if name.starts_with(&prefix) && name.ends_with(".safetensors") {
                            return Ok(ent.path());
                        }
                    }
                }
            }
        }

        let url = if let Some(u) = explicit_url {
            u.to_owned()
        } else if let Some(repo) = hf_repo {
            let endpoint = std::env::var("CROWDGPT_MODELDATA_ENDPOINT")
                .unwrap_or_else(|_| DEFAULT_HF_ENDPOINT.to_owned());
            let rev = hf_rev.unwrap_or("main");
            format!("{}/{repo}/resolve/{rev}/{role}_bf16.safetensors", endpoint.trim_end_matches('/'))
        } else {
            bail!("task metadata provided neither explicit {role}Url nor hfRepo");
        };

        println!("Checking weights on Hugging Face ({role})...");
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            bail!("weight download {url} failed: HTTP {}", resp.status());
        }
        let total = resp.content_length().unwrap_or(0);
        let bytes = resp.bytes().await?;
        let actual_sha = hex::encode(Sha256::digest(&bytes));
        if let Some(exp) = expected_sha256 {
            let exp_clean = exp.trim().to_ascii_lowercase();
            if !exp_clean.is_empty() && actual_sha != exp_clean {
                bail!(
                    "{role} weight SHA-256 mismatch: got {actual_sha}, expected {exp_clean}"
                );
            }
        }
        let mb = (bytes.len() as f64) / (1024.0 * 1024.0);
        let tot_mb = if total > 0 {
            (total as f64) / (1024.0 * 1024.0)
        } else {
            mb
        };
        println!("[progress] 100.0% ({mb:.1}/{tot_mb:.1} MB)");

        let dst = blobs_dir.join(format!("{role}__{actual_sha}__{}.safetensors", bytes.len()));
        let tmp = blobs_dir.join(format!(".{role}__{actual_sha}.tmp"));
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &dst)?;
        Ok(dst)
    }

    async fn fetch_inline_weights(&self, spec: &ModelSpec) -> Result<(BTreeMap<String, Vec<f32>>, Option<Vec<f32>>)> {
        println!("Downloading weights from coordinator...");
        let url = format!("{}/fl/task?format=bf16", self.base_url());
        let resp = self
            .http
            .get(&url)
            .headers(self.base_headers())
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .context("GET /fl/task?format=bf16")?;
        if !resp.status().is_success() {
            bail!("inline /fl/task failed: HTTP {}", resp.status());
        }
        let raw = resp.bytes().await?;
        if raw.len() < 4 {
            bail!("truncated inline /fl/task payload");
        }
        let ml = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let wb = &raw[4 + ml..];
        let core_params = spec.core_param_count();
        let engram_params = spec.engram_table_param_count();
        let need_core = core_params * 2;
        if wb.len() < need_core {
            bail!("inline weights truncated: {} < {need_core}", wb.len());
        }
        let mut core_map = BTreeMap::new();
        let mut off = 0usize;
        for (name, numel, _) in parameter_layout(spec) {
            let slice = &wb[off..off + numel * 2];
            let vals: Vec<f32> = slice
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            core_map.insert(name, vals);
            off += numel * 2;
        }
        let engram = if engram_params > 0 && wb.len() >= need_core + engram_params * 2 {
            let slice = &wb[need_core..need_core + engram_params * 2];
            let vals: Vec<f32> = slice
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            Some(vals)
        } else {
            None
        };
        Ok((core_map, engram))
    }

    async fn fetch_token_slice(&self, ds: &V17DatasetConfig, need_tokens: usize) -> Result<Vec<i64>> {
        let token_bytes = if ds.token_bytes == Some(2) { 2usize } else { 4usize };
        let url = if let Some(u) = &ds.chunk_url {
            u.clone()
        } else if let Some(repo) = &ds.repo {
            let endpoint = std::env::var("CROWDGPT_MODELDATA_ENDPOINT")
                .unwrap_or_else(|_| DEFAULT_HF_ENDPOINT.to_owned());
            let ci = ds.chunk_idx.unwrap_or(0);
            format!(
                "{}/datasets/{repo}/resolve/main/chunks/chunk_{ci:04}.bin",
                endpoint.trim_end_matches('/')
            )
        } else {
            // Deterministic synthetic fallback if coordinator omitted datasetConfig
            let vocab = self.cfg.spec.vocab_size;
            return Ok((0..need_tokens)
                .map(|i| ((i * 7919 + 17) % vocab) as i64)
                .collect());
        };

        let slice_bytes = ds
            .slice_size
            .unwrap_or(10 * 1024 * 1024)
            .max(need_tokens * token_bytes);
        let slot = ds.slot.unwrap_or(0);
        let start = slot.saturating_mul(slice_bytes);
        let end = start.saturating_add(slice_bytes).saturating_sub(1);

        let resp = self
            .http
            .get(&url)
            .header(RANGE, format!("bytes={start}-{end}"))
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .with_context(|| format!("GET token shard {url}"))?;
        if !resp.status().is_success() {
            bail!("token shard download {url} failed: HTTP {}", resp.status());
        }
        let raw = resp.bytes().await?;
        let vocab = self.cfg.spec.vocab_size as i64;
        let tokens: Vec<i64> = if token_bytes == 2 {
            raw.chunks_exact(2)
                .map(|c| (u16::from_le_bytes([c[0], c[1]]) as i64) % vocab)
                .collect()
        } else {
            raw.chunks_exact(4)
                .map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64) % vocab)
                .collect()
        };
        if tokens.is_empty() {
            bail!("downloaded token shard slice was empty");
        }
        Ok(tokens)
    }

    async fn submit_delta_gzip(&self, meta: &V17SubmitMeta, gzip_bytes: &[u8]) -> Result<bool> {
        let mb = (gzip_bytes.len() as f64) / (1024.0 * 1024.0);
        println!("[status] uploading");
        println!("Uploading {mb:.1} MB delta to server (in background)...");

        if gzip_bytes.len() <= MAX_DIRECT_UPLOAD_BYTES {
            let mut h = self.base_headers();
            h.insert(CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
            h.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            let url = format!("{}/fl/submit", self.base_url());
            let resp = self
                .http
                .post(&url)
                .headers(h)
                .body(gzip_bytes.to_vec())
                .timeout(Duration::from_secs(600))
                .send()
                .await
                .context("POST /fl/submit")?;
            let status = resp.status().as_u16();
            if status == 200 {
                let body: serde_json::Value = resp.json().await.unwrap_or_default();
                let dup = body.get("duplicate").and_then(|v| v.as_bool()).unwrap_or(false);
                let reason = body.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                if dup && reason != "already_submitted" {
                    println!("Not counted by server ({reason})");
                    return Ok(false);
                }
                println!("Submitted successfully!");
                return Ok(true);
            }
            if !matches!(status, 413 | 429 | 500 | 502 | 503 | 504 | 524) {
                let detail = resp.text().await.unwrap_or_default();
                println!("Round lost — submit failed (HTTP {status}): {detail}");
                return Ok(false);
            }
        }

        // Chunked upload protocol: /fl/submit/init -> /fl/submit/chunk -> /fl/submit/finalize
        self.submit_delta_chunked(meta, gzip_bytes).await
    }

    async fn submit_delta_chunked(&self, meta: &V17SubmitMeta, gzip_bytes: &[u8]) -> Result<bool> {
        let total = gzip_bytes.len();
        let chunk_size = DEFAULT_CHUNK_UPLOAD_BYTES;
        let chunks = total.div_ceil(chunk_size).max(1);
        let checksum = hex::encode(Sha256::digest(gzip_bytes));

        let mut init_val = serde_json::to_value(meta)?;
        if let Some(obj) = init_val.as_object_mut() {
            obj.insert("totalBytes".into(), serde_json::json!(total));
            obj.insert("chunkSize".into(), serde_json::json!(chunk_size));
            obj.insert("chunks".into(), serde_json::json!(chunks));
            obj.insert("checksum".into(), serde_json::json!(checksum));
        }

        let init_resp = self
            .http
            .post(format!("{}/fl/submit/init", self.base_url()))
            .headers(self.base_headers())
            .json(&init_val)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .context("POST /fl/submit/init")?;
        if !init_resp.status().is_success() {
            let code = init_resp.status().as_u16();
            let detail = init_resp.text().await.unwrap_or_default();
            println!("Round lost — chunked init failed (HTTP {code}): {detail}");
            return Ok(false);
        }
        let init_json: serde_json::Value = init_resp.json().await?;
        let upload_id = init_json
            .get("uploadId")
            .and_then(|v| v.as_str())
            .context("missing uploadId in /fl/submit/init response")?
            .to_owned();

        for idx in 0..chunks {
            let start = idx * chunk_size;
            let end = total.min(start + chunk_size);
            let part = &gzip_bytes[start..end];
            let part_sha = hex::encode(Sha256::digest(part));
            let mut h = self.base_headers();
            h.insert(CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
            h.insert(
                HeaderName::from_static("x-chunk-sha256"),
                HeaderValue::from_str(&part_sha)?,
            );
            let rr = self
                .http
                .post(format!(
                    "{}/fl/submit/chunk?uploadId={upload_id}&index={idx}",
                    self.base_url()
                ))
                .headers(h)
                .body(part.to_vec())
                .timeout(Duration::from_secs(300))
                .send()
                .await
                .with_context(|| format!("POST /fl/submit/chunk {idx}/{chunks}"))?;
            if !rr.status().is_success() {
                bail!("chunk {idx}/{chunks} failed: HTTP {}", rr.status());
            }
            let pct = (end as f64) * 100.0 / (total.max(1) as f64);
            println!(
                "[progress] {pct:.1}% ({:.1}/{:.1} MB)",
                end as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0)
            );
        }

        let fin_resp = self
            .http
            .post(format!("{}/fl/submit/finalize", self.base_url()))
            .headers(self.base_headers())
            .json(&serde_json::json!({
                "uploadId": upload_id,
                "taskId": meta.task_id,
                "async": true,
            }))
            .timeout(Duration::from_secs(300))
            .send()
            .await
            .context("POST /fl/submit/finalize")?;
        let fin_status = fin_resp.status().as_u16();
        if fin_status == 202 {
            // Poll /fl/submit/status until terminal
            for _ in 0..60 {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let sr = self
                    .http
                    .get(format!(
                        "{}/fl/submit/status?uploadId={upload_id}&taskId={}",
                        self.base_url(),
                        meta.task_id
                    ))
                    .headers(self.base_headers())
                    .timeout(Duration::from_secs(30))
                    .send()
                    .await?;
                if sr.status().as_u16() == 202 {
                    continue;
                }
                if sr.status().is_success() {
                    println!("Submitted successfully!");
                    return Ok(true);
                }
                println!("Round lost — async finalize HTTP {}", sr.status());
                return Ok(false);
            }
            bail!("async finalize timed out");
        }
        if fin_status == 200 {
            println!("Submitted successfully!");
            return Ok(true);
        }
        let detail = fin_resp.text().await.unwrap_or_default();
        println!("Round lost — finalize failed (HTTP {fin_status}): {detail}");
        Ok(false)
    }

    /// Runs ONE complete CrowdGPT v1.7 round against the coordinator and returns the outcome.
    pub async fn run_one_round(&mut self, round_num: usize) -> Result<Option<V17RoundOutcome>> {
        println!("[status] waiting");
        let _rs = self.fetch_round_status().await?;
        let Some(md) = self.fetch_task_metadata().await? else {
            return Ok(None);
        };
        if md.task_id.is_empty() {
            return Ok(None);
        }

        println!("Round {round_num}");
        println!("[status] downloading");

        let spec = self.cfg.spec.clone();
        let cc = md.cross_check.as_ref();
        let cohort_mode = cc.is_some_and(|c| c.enabled);
        let seq_len = md
            .model_config
            .as_ref()
            .and_then(|mc| mc.max_seq_len)
            .unwrap_or(self.cfg.default_seq_len);
        let target_steps = cc
            .and_then(|c| c.target_local_steps)
            .or(md.local_steps)
            .unwrap_or(4)
            .max(1);
        let req_batch = cc
            .and_then(|c| c.target_batch_size)
            .unwrap_or(self.cfg.requested_batch)
            .max(1);
        let grad_accum = cc.and_then(|c| c.target_accum_steps).unwrap_or(1).max(1);
        let sparse_frac = cc.and_then(|c| c.target_sparse_frac).unwrap_or(0.0625);
        let engram_codec = match cc
            .and_then(|c| c.target_engram_codec.as_deref())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("bf16") => EngramDeltaCodec::Bf16,
            _ => EngramDeltaCodec::Q4,
        };

        // 1. Load initial weights (from HF content-addressed cache or inline coordinator payload)
        let (start_core, start_engram) = if md.model_url.is_some() || md.hf_repo.is_some() {
            let model_path = self
                .resolve_weight_blob(
                    "model",
                    md.model_url.as_deref(),
                    md.hf_repo.as_deref(),
                    md.hf_revision.as_deref(),
                    md.model_sha256.as_deref(),
                )
                .await?;
            let engram_path = if spec.engram.is_some()
                && (md.engram_url.is_some() || md.hf_repo.is_some())
            {
                Some(
                    self.resolve_weight_blob(
                        "engram",
                        md.engram_url.as_deref(),
                        md.hf_repo.as_deref(),
                        md.hf_revision.as_deref(),
                        md.engram_sha256.as_deref(),
                    )
                    .await?,
                )
            } else {
                None
            };
            load_v17_flat_blobs(&spec, &model_path, engram_path.as_deref())?
        } else {
            self.fetch_inline_weights(&spec).await?
        };

        println!("[status] preparing");
        // Reuse existing BurnComputeEngine across rounds to keep compiled GPU kernels hot!
        if let Some(eng) = self.engine.as_mut() {
            let mut combined = start_core.clone();
            if let Some(eg) = &start_engram {
                combined.insert("engram.table.weight".into(), eg.clone());
            }
            eng.reload_weights(&combined)?;
        } else {
            let eng = BurnComputeEngine::from_host_weights(
                spec.clone(),
                start_core.clone(),
                start_engram.clone(),
                self.cfg.device,
                PrecisionMode::Auto,
                self.cfg.vram_limit_bytes,
                req_batch,
                seq_len,
            )?;
            eng.self_check()?;
            self.engine = Some(eng);
        }

        let eff_b = {
            let engine = self.engine.as_mut().expect("engine initialized");
            if let Some(lr) = cc.and_then(|c| c.target_lr) {
                if lr.is_finite() && lr > 0.0 {
                    engine.set_learning_rate(lr);
                }
            }
            engine.budget_plan().micro_batch.min(req_batch).max(1)
        };
        let micro_steps_per_opt = grad_accum * (req_batch.div_ceil(eff_b));
        let tokens_per_window = eff_b * (seq_len + 1);
        let need_tokens = target_steps * micro_steps_per_opt * tokens_per_window;

        // 2. Fetch training shard slice
        let ds_cfg = md.dataset_config.clone().unwrap_or(V17DatasetConfig {
            repo: None,
            chunk_idx: None,
            slice_size: None,
            slot: None,
            token_bytes: Some(4),
            chunk_url: None,
        });
        let shard_tokens = self.fetch_token_slice(&ds_cfg, need_tokens).await?;

        // 3. Train local steps emitting exact `burn_backend.py` progress lines
        println!("[status] training");
        let engine = self.engine.as_mut().expect("engine initialized");
        let t_train = Instant::now();
        let mut cursor = (cc.and_then(|c| c.target_seed).unwrap_or(0) as usize) % shard_tokens.len();
        let mut loss_sum = 0.0_f64;
        let mut total_tokens = 0usize;

        for s in 1..=target_steps {
            let t_step = Instant::now();
            engine.zero_grads();
            let mut step_loss = 0.0_f64;
            for _ in 0..micro_steps_per_opt {
                let mut batch_toks = Vec::with_capacity(tokens_per_window);
                for _ in 0..tokens_per_window {
                    batch_toks.push(shard_tokens[cursor]);
                    cursor += 1;
                    if cursor >= shard_tokens.len() {
                        cursor = 0;
                    }
                }
                let rep = engine.forward_backward_microbatch(&batch_toks, eff_b, seq_len)?;
                step_loss += f64::from(rep.total_loss);
                total_tokens += rep.tokens;
            }
            let _opt = engine.optimizer_step(1.0 / (micro_steps_per_opt as f32))?;
            let avg_step_loss = (step_loss / (micro_steps_per_opt as f64)) as f32;
            loss_sum += f64::from(avg_step_loss);

            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            let step_tokens = eff_b * seq_len * micro_steps_per_opt;
            let tps = (step_tokens as f64) / (step_ms / 1000.0).max(1e-6);
            let left_min = (target_steps.saturating_sub(s) as f64) * (step_ms / 60_000.0);
            println!(
                "[train] step {s}/{target_steps} loss={avg_step_loss:.4} tps={} left={left_min:.2}m",
                tps.round() as u64
            );
        }

        let avg_loss = (loss_sum / (target_steps as f64)) as f32;
        let observed_tok_s = (total_tokens as f64) / t_train.elapsed().as_secs_f64().max(1e-4);

        // 4. Compute flat delta (`end - start`) in canonical Crowd-v1.7 order & encode SPK3/SPK2
        let end_weights = engine.export_master_weights();
        let layout = parameter_layout(&spec);
        let sizes: Vec<usize> = layout.iter().map(|(_, n, _)| *n).collect();
        let total_core: usize = sizes.iter().sum();

        let mut flat_delta = Vec::with_capacity(total_core);
        for (name, numel, _) in &layout {
            let s_vec = &start_core[name];
            let e_vec = &end_weights[name];
            for j in 0..*numel {
                flat_delta.push(e_vec[j] - s_vec[j]);
            }
        }

        // Use SPK3 on canonical 661,049,233 Crowd-v1.7 model; SPK2 on smaller test models.
        let use_spk3 = total_core == SPK3_MODEL_PARAMS && (sparse_frac - 0.0625).abs() < 1e-6;
        let use_ef = !cohort_mode;
        let (base_block, base_count, ef_used) = if use_spk3 {
            let ranges = spk3_control_ranges_from_sizes(&sizes);
            let res_opt = if use_ef {
                let compact_len = cg_codec::spk3::SPK3_COMPACT_PARAMS;
                let buf = self
                    .solo_ef_residual
                    .get_or_insert_with(|| vec![f16::from_f32(0.0); compact_len]);
                if buf.len() != compact_len {
                    *buf = vec![f16::from_f32(0.0); compact_len];
                }
                Some(buf.as_mut_slice())
            } else {
                None
            };
            let (blk, st) = encode_spk3_flat(&flat_delta, &ranges, sparse_frac, res_opt)?;
            (blk, st.entries + cg_codec::spk3::SPK3_CONTROL_PARAMS, use_ef)
        } else {
            let res_opt = if use_ef {
                let buf = self
                    .solo_ef_residual
                    .get_or_insert_with(|| vec![f16::from_f32(0.0); total_core]);
                if buf.len() != total_core {
                    *buf = vec![f16::from_f32(0.0); total_core];
                }
                Some(buf.as_mut_slice())
            } else {
                None
            };
            let (blk, st) = encode_spk2(&flat_delta, sparse_frac, res_opt)?;
            (blk, st.entries, use_ef)
        };

        // 5. Encode sparse Engram delta (`q4` or `bf16`)
        let (has_engram, eg_indices, eg_values) = match (&spec.engram, &start_engram, end_weights.get("engram.table.weight")) {
            (Some(eg), Some(init_eg), Some(cur_eg)) => {
                let enc = encode_engram_sparse_delta(cur_eg, init_eg, eg.dim, engram_codec, 0.995, 0.10)?;
                (true, enc.row_indices, enc.row_values_bytes)
            }
            _ => (false, Vec::new(), Vec::new()),
        };

        let meta = V17SubmitMeta {
            task_id: md.task_id.clone(),
            global_step: md.global_step,
            steps_completed: target_steps,
            tokens_processed: total_tokens,
            avg_loss,
            lora_rank: 0,
            is_delta: true,
            weight_format: "bf16".to_owned(),
            has_engram,
            engram_sparse_count: eg_indices.len(),
            engram_codec: engram_codec.as_str().to_owned(),
            delta_codec: "sparse".to_owned(),
            base_codec: "sparse".to_owned(),
            base_bytes: base_block.len(),
            base_count,
            error_feedback_used: ef_used,
        };

        // 6. Pack exact CrowdGPT v1.7 gzip container: u32_le(meta_len) + meta_json + base_block + engram_idx + engram_vals
        let meta_bytes = serde_json::to_vec(&meta)?;
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&(meta_bytes.len() as u32).to_le_bytes())?;
        gz.write_all(&meta_bytes)?;
        gz.write_all(&base_block)?;
        for &r in &eg_indices {
            gz.write_all(&r.to_le_bytes())?;
        }
        gz.write_all(&eg_values)?;
        let gzip_payload = gz.finish()?;

        // 7. Submit to coordinator
        let accepted = self.submit_delta_gzip(&meta, &gzip_payload).await?;
        println!("[status] waiting");

        Ok(Some(V17RoundOutcome {
            task_id: md.task_id,
            global_step: md.global_step,
            steps_completed: target_steps,
            tokens_processed: total_tokens,
            avg_loss,
            observed_tok_s,
            compressed_delta_bytes: gzip_payload.len(),
            accepted,
        }))
    }

    pub async fn run_loop(&mut self) -> Result<()> {
        let mut completed = 0usize;
        let mut consecutive_failures = 0usize;
        loop {
            if self.cfg.max_rounds > 0 && completed >= self.cfg.max_rounds {
                break;
            }
            let next_round = completed + 1;
            match self.run_one_round(next_round).await {
                Ok(Some(_outcome)) => {
                    completed += 1;
                    consecutive_failures = 0;
                    let delay = if self.cfg.max_rounds > 0 && completed >= self.cfg.max_rounds {
                        0
                    } else {
                        2
                    };
                    println!("Round complete. Next round in {delay}s...");
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_secs(delay)).await;
                    }
                }
                Ok(None) => {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
                Err(e) => {
                    consecutive_failures += 1;
                    println!(
                        "Round failed ({consecutive_failures} in a row). Retrying in 5s... ({e})"
                    );
                    if self.cfg.max_rounds > 0 && consecutive_failures >= 3 {
                        return Err(e);
                    }
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        }
        println!("[status] idle");
        Ok(())
    }
}

fn load_or_create_device_id(state_dir: &Path) -> Result<String> {
    let p = state_dir.join("device_id.txt");
    if let Ok(s) = std::fs::read_to_string(&p) {
        let clean = s.trim();
        if !clean.is_empty() {
            return Ok(clean.to_owned());
        }
    }
    let id = format!(
        "cgv2-{:016x}",
        cg_proto::unix_now_secs().wrapping_mul(6364136223846793005).wrapping_add(1)
    );
    let _ = std::fs::write(&p, &id);
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        body::Bytes,
        extract::State,
        http::HeaderMap as AxumHeaders,
        routing::{get, post},
    };
    use flate2::read::GzDecoder;
    use std::io::Read;
    use std::sync::{Arc, Mutex};

    struct MockCoordState {
        inline_blob: Vec<u8>,
        shard_bytes: Vec<u8>,
        received_submits: Mutex<Vec<Vec<u8>>>,
    }

    #[tokio::test]
    async fn v17_coordinator_protocol_e2e_mock_round() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let (core_w, engram_w) = cg_model_burn::weights::init_deterministic(&spec, 42);
        let layout = parameter_layout(&spec);

        // Build inline `/fl/task?format=bf16` payload: u32_le(meta_len) + meta_json + flat BF16 core + BF16 engram
        let mut flat_bf16 = Vec::new();
        for (name, _, _) in &layout {
            for &v in &core_w[name] {
                flat_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        if let Some(eg) = &engram_w {
            for &v in eg {
                flat_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        let inline_hdr = serde_json::to_vec(&serde_json::json!({
            "taskId": "mock-task-001",
            "globalStep": 100
        }))
        .unwrap();
        let mut inline_blob = Vec::new();
        inline_blob.extend_from_slice(&(inline_hdr.len() as u32).to_le_bytes());
        inline_blob.extend_from_slice(&inline_hdr);
        inline_blob.extend_from_slice(&flat_bf16);

        // Build uint32 token shard
        let mut shard_bytes = Vec::new();
        for i in 0..4096u32 {
            shard_bytes.extend_from_slice(&((i * 13 + 7) % (spec.vocab_size as u32)).to_le_bytes());
        }

        let state = Arc::new(MockCoordState {
            inline_blob,
            shard_bytes,
            received_submits: Mutex::new(Vec::new()),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let chunk_url = format!("{base_url}/chunks/chunk_0000.bin");

        let chunk_url_for_route = chunk_url.clone();
        let app = Router::new()
            .route(
                "/fl/round_status",
                get(|| async { Json(serde_json::json!({ "current_round": 7, "status": "open" })) }),
            )
            .route(
                "/fl/task",
                get(move |State(st): State<Arc<MockCoordState>>, axum::extract::RawQuery(q): axum::extract::RawQuery| {
                    let cu = chunk_url_for_route.clone();
                    async move {
                        if q.unwrap_or_default().contains("skip_weights=true") {
                            let body = serde_json::to_vec(&serde_json::json!({
                                "taskId": "mock-task-001",
                                "globalStep": 100,
                                "localSteps": 2,
                                "modelConfig": { "maxSeqLen": 32, "version": "v1.7" },
                                "datasetConfig": { "chunkUrl": cu, "tokenBytes": 4, "sliceSize": 16384, "slot": 0 },
                                "crossCheck": {
                                    "enabled": false,
                                    "targetLocalSteps": 2,
                                    "targetBatchSize": 1,
                                    "targetAccumSteps": 1,
                                    "targetSparseFrac": 0.0625,
                                    "targetEngramCodec": "q4",
                                    "targetLr": 1e-3
                                }
                            }))
                            .unwrap();
                            (
                                [(CONTENT_TYPE, "application/json")],
                                body,
                            )
                        } else {
                            (
                                [(CONTENT_TYPE, "application/octet-stream")],
                                st.inline_blob.clone(),
                            )
                        }
                    }
                }),
            )
            .route(
                "/chunks/chunk_0000.bin",
                get(|State(st): State<Arc<MockCoordState>>| async move { st.shard_bytes.clone() }),
            )
            .route(
                "/fl/submit",
                post(|State(st): State<Arc<MockCoordState>>, headers: AxumHeaders, body: Bytes| async move {
                    assert_eq!(
                        headers.get(CONTENT_ENCODING).and_then(|v| v.to_str().ok()),
                        Some("gzip")
                    );
                    st.received_submits.lock().unwrap().push(body.to_vec());
                    Json(serde_json::json!({ "ok": true, "duplicate": false }))
                }),
            )
            .with_state(state.clone());

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp_state = std::env::temp_dir().join(format!("cg_v17_mock_{}", std::process::id()));
        let mut client = V17CoordinatorClient::new(V17ClientConfig {
            server_url: base_url,
            device: BackendChoice::Cpu,
            layout: "max".into(),
            vram_limit_bytes: 8 * 1024 * 1024 * 1024,
            max_rounds: 1,
            token: Some("test-token".into()),
            anon: false,
            state_dir: tmp_state.clone(),
            requested_batch: 1,
            default_seq_len: 32,
            spec: spec.clone(),
        })
        .unwrap();

        let outcome = client.run_one_round(1).await.unwrap().expect("round outcome");
        assert!(outcome.accepted);
        assert_eq!(outcome.task_id, "mock-task-001");
        assert_eq!(outcome.steps_completed, 2);
        assert!(outcome.avg_loss.is_finite());

        // Decompress & inspect the exact HTTP POST payload received by the mock coordinator!
        let submits = state.received_submits.lock().unwrap();
        assert_eq!(submits.len(), 1);
        let mut raw = Vec::new();
        GzDecoder::new(&submits[0][..]).read_to_end(&mut raw).unwrap();
        let meta_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let meta: serde_json::Value = serde_json::from_slice(&raw[4..4 + meta_len]).unwrap();
        assert_eq!(meta["taskId"], "mock-task-001");
        assert_eq!(meta["deltaCodec"], "sparse");
        assert_eq!(meta["engramCodec"], "q4");
        assert_eq!(meta["hasEngram"], true);
        let base_bytes = meta["baseBytes"].as_u64().unwrap() as usize;
        let base_slice = &raw[4 + meta_len..4 + meta_len + base_bytes];
        let dec = cg_codec::spk3::decode_spk2(base_slice, spec.core_param_count()).unwrap();
        assert_eq!(dec.total, spec.core_param_count());
        assert!(dec.values.iter().all(|v| v.is_finite()));

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp_state);
    }
}
