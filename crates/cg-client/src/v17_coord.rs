//! Native CrowdGPT v1.7 Live Coordinator HTTP Protocol Adapter (`--v17`).
//!
//! Wire-compatible with `crowdgpt/client/transfer/{client_headers,task_fetch,weights,dataset,
//! delta_encode,upload,chunked_upload,heartbeat}.py`, `crowdgpt/client/training/{rounds,adamw,
//! warmup,guard}.py`, and `crowdgpt/client/device/burn_backend.py`:
//! - Sends complete upstream `X-Client-*` headers (`X-Client-SPK3: v17-fp32-1`, `X-Client-Delta-Codec`,
//!   `X-Client-Engram-Codec: q4`, `X-Client-Target-Lr: 1`, `X-Client-Target-Warmup: 1`, `X-Client-Backend`,
//!   `X-Client-Vram-Gb`, `X-Client-Gpu-Name`, `X-Client-Autocast`, `X-Client-Compute-Cap`, etc.).
//! - Polls `GET /fl/round_status` + `GET /fl/heartbeat` (detecting round rollovers, 3-min upload
//!   cutoffs, task closure, and coordinator blocks mid-round without wasting GPU compute).
//! - Parses nested upstream `weights` (`source: "huggingface"`, `files.model`, `files.engram`),
//!   `datasetConfig` (`repoId`, `chunkIdx`, `subChunkSize`, `tokensPerSample`, `tokenBytes`),
//!   `shardConfig.slot`, and `crossCheck` (`targetSeed`, `targetLocalSteps`, `targetBatchSize`,
//!   `targetAccumSteps`, `targetLr`, `targetWarmupSteps`, `targetSparseFrac`, `targetEngramCodec`),
//!   with backwards-compatible flat field fallbacks.
//! - Bit-exact Rust port of NumPy's legacy `np.random.RandomState` (MT19937 `init_by_array` +
//!   `rk_interval` + Fisher-Yates `permutation` / `randint`) and exact `cohort_slice_bytes` sizing
//!   so cohort cross-check peers read identical token windows in identical order.
//! - Matches upstream AdamW (`weight_decay = 0.01`, `engram_lr = lr`, `betas = (0.9, 0.95)`,
//!   `eps = 1e-8`, `grad_clip = 1.0`, linear warmup `min(1, (applied + 1) / ws)`, non-finite guard
//!   with `limit = 1` cohort / `limit = 3` solo, and pre-upload finite-weight guard).
//! - Persists Solo Error-Feedback (`SPK3`/`SPK2` FP16 residual) atomically to
//!   `<state_dir>/solo_ef_residual.f16` (disabled in cohort mode).
//! - Integrates Gaming/Activity auto-pause, graceful `SIGINT`/Ctrl-C shutdown, and optional local
//!   Web Dashboard telemetry without corrupting `burn_backend.py`'s stdout line protocol.

use crate::pause::{ActivityPauseConfig, detect_activity_pause};
use crate::state::ClientControl;
use anyhow::{Context, Result, bail};
use cg_codec::spk3::{
    EngramDeltaCodec, SPK1_MAGIC, SPK2_MAGIC, SPK3_MAGIC, SPK3_MODEL_PARAMS,
    decode_engram_bf16_tail, decode_spk1, decode_spk2, decode_spk3_flat,
    encode_engram_sparse_delta, encode_spk2, encode_spk3_flat, spk3_control_ranges_from_sizes,
};
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::{
    BurnComputeEngine, cuda_compute_capability_tag, detect_device_vram_bytes, load_v17_flat_blobs,
    weights::parameter_layout,
};
use cg_proto::ModelSpec;
use flate2::{Compression, read::ZlibDecoder, write::GzEncoder};
use half::{bf16, f16};
use reqwest::header::{
    AUTHORIZATION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, HeaderMap, HeaderName,
    HeaderValue, RANGE,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

const MAX_DIRECT_UPLOAD_BYTES: usize = 95 * 1024 * 1024;
const DEFAULT_CHUNK_UPLOAD_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_CLIENT_VERSION: &str = "4.63";
/// Identifies this engine to the CrowdGPT v1.7 coordinator (`X-Client-Engine`).
/// The coordinator isolates engines by name in `_hw_signature` index 10 so
/// `crowdgpt-v2` only forms cross-check cohorts with other `crowdgpt-v2` peers
/// and never mixes with PyTorch, Burn, or `crowdgpt-rs`.
pub const ENGINE_HEADER_VALUE: &str = concat!("crowdgpt-v2/", env!("CARGO_PKG_VERSION"));
const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const SPK3_WIRE_TAG: &str = "v17-fp32-1";
const ASYNC_PEER_PROTOCOL: &str = "spk3-peer-v1";
const BROKER_VERIFY_PROTOCOL: &str = "broker-verify-v1";
const BVD1_MAGIC: &[u8; 4] = b"BVD1";
const BROKER_BASE_LOSS_CACHE_MAX: usize = 8;
const CHECKPOINT_DIFF_CODEC: &str = "xor-zlib-v1";
const CHECKPOINT_DIFF_BLOCK: usize = 256 * 1024;
const CHECKPOINT_DIFF_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const DEFAULT_MAX_CACHED_REVISIONS: usize = 1;
const DEFAULT_MAX_HF_CACHE_BYTES: u64 = 6 * 1024 * 1024 * 1024;
const STALE_TMP_AGE_SECS: u64 = 60 * 60;
const DEFAULT_EMB_SHARED: f64 = 0.1;
/// Exact UTC epoch ms for `2026-12-05T18:00:00Z` (matching `projection.py::_EMB_SHARED_AT`).
const DEFAULT_EMB_SHARED_AT_MS: f64 = 1_796_493_600_000.0;
const ROUND_UPLOAD_RESERVE_MIN: f64 = 3.0;
const COHORT_MAX_SLICE_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_SUBCHUNK_BYTES: usize = 10 * 1024 * 1024;
const DEFAULT_V17_LR: f64 = 1e-4;
const MAX_V17_TARGET_LR: f64 = 1e-2;
const MAX_V17_WARMUP_STEPS: usize = 32;
const V17_WEIGHT_DECAY: f32 = 0.01;
const V17_GRAD_CLIP_NORM: f32 = 1.0;

/// Returned when the coordinator responds with HTTP 401 (expired/invalid session).
/// `crowdgpt-client run --v17` translates this to exit code `2` so the parent
/// CrowdGPT client UI clears the expired token and prompts the user to log in again.
#[derive(Debug)]
pub struct V17AuthExpired(pub String);

impl std::fmt::Display for V17AuthExpired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "coordinator session expired (HTTP 401): {}", self.0)
    }
}

impl std::error::Error for V17AuthExpired {}

// ============================================================================
// Bit-Exact NumPy Legacy RandomState (MT19937 + rk_interval + permutation)
// ============================================================================

/// Bit-exact Rust port of NumPy's legacy `numpy.random.RandomState` (MT19937).
///
/// Guarantees that Rust volunteer clients in a CrowdGPT v1.7 cross-check cohort select the
/// exact same token windows in the exact same order as PyTorch/NumPy peers across all platforms.
pub mod mt19937 {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_b0df;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7fff_ffff;

    #[derive(Clone)]
    pub struct LegacyRandomState {
        key: [u32; N],
        pos: usize,
    }

    impl LegacyRandomState {
        /// Matches `np.random.RandomState(seed)` for a scalar `u32` seed (`init_genrand`).
        pub fn from_u32(seed: u32) -> Self {
            let mut key = [0u32; N];
            key[0] = seed;
            for i in 1..N {
                key[i] = 1_812_433_253u32
                    .wrapping_mul(key[i - 1] ^ (key[i - 1] >> 30))
                    .wrapping_add(i as u32);
            }
            Self { key, pos: N }
        }

        /// Matches `np.random.RandomState([k0, k1, ...])` (`init_by_array`).
        pub fn from_seed_slice(init_key: &[u32]) -> Self {
            if init_key.is_empty() {
                return Self::from_u32(0);
            }
            let mut st = Self::from_u32(19_650_218);
            let mut i = 1usize;
            let mut j = 0usize;
            let mut k = N.max(init_key.len());
            while k > 0 {
                let prev = st.key[i - 1];
                st.key[i] = (st.key[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                    .wrapping_add(init_key[j])
                    .wrapping_add(j as u32);
                i += 1;
                j += 1;
                if i >= N {
                    st.key[0] = st.key[N - 1];
                    i = 1;
                }
                if j >= init_key.len() {
                    j = 0;
                }
                k -= 1;
            }
            for _ in 0..(N - 1) {
                let prev = st.key[i - 1];
                st.key[i] = (st.key[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                    .wrapping_sub(i as u32);
                i += 1;
                if i >= N {
                    st.key[0] = st.key[N - 1];
                    i = 1;
                }
            }
            st.key[0] = 0x8000_0000;
            st.pos = N;
            st
        }

        fn twist(&mut self) {
            for i in 0..(N - M) {
                let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
                self.key[i] = self.key[i + M] ^ (y >> 1) ^ (if (y & 1) != 0 { MATRIX_A } else { 0 });
            }
            for i in (N - M)..(N - 1) {
                let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
                self.key[i] =
                    self.key[i + M - N] ^ (y >> 1) ^ (if (y & 1) != 0 { MATRIX_A } else { 0 });
            }
            let y = (self.key[N - 1] & UPPER_MASK) | (self.key[0] & LOWER_MASK);
            self.key[N - 1] = self.key[M - 1] ^ (y >> 1) ^ (if (y & 1) != 0 { MATRIX_A } else { 0 });
            self.pos = 0;
        }

        #[inline]
        pub fn next_u32(&mut self) -> u32 {
            if self.pos >= N {
                self.twist();
            }
            let mut y = self.key[self.pos];
            self.pos += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        /// Exact NumPy `random_interval` (`rk_interval`) returning a uniform integer in `0..=max`.
        pub fn random_interval(&mut self, max: u64) -> u64 {
            if max == 0 {
                return 0;
            }
            let mut mask = max;
            mask |= mask >> 1;
            mask |= mask >> 2;
            mask |= mask >> 4;
            mask |= mask >> 8;
            mask |= mask >> 16;
            mask |= mask >> 32;

            if max <= 0xffff_ffff {
                let mask32 = mask as u32;
                let max32 = max as u32;
                loop {
                    let v = self.next_u32() & mask32;
                    if v <= max32 {
                        return u64::from(v);
                    }
                }
            } else {
                loop {
                    let hi = u64::from(self.next_u32()) << 32;
                    let lo = u64::from(self.next_u32());
                    let v = (hi | lo) & mask;
                    if v <= max {
                        return v;
                    }
                }
            }
        }

        /// Exact `np.random.RandomState(...).permutation(n)` (Fisher-Yates reverse shuffle).
        pub fn permutation(&mut self, n: usize) -> Vec<usize> {
            let mut out: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = self.random_interval(i as u64) as usize;
                out.swap(i, j);
            }
            out
        }

        /// Exact `np.random.RandomState(...).randint(0, high, size=count)`.
        pub fn randint(&mut self, high: usize, count: usize) -> Vec<usize> {
            if high <= 1 {
                return vec![0; count];
            }
            let max = (high - 1) as u64;
            (0..count)
                .map(|_| self.random_interval(max) as usize)
                .collect()
        }
    }
}

/// Computes exact cohort slice byte size matching `StreamingShardDataset.cohort_slice_bytes` in
/// upstream `crowdgpt/client/transfer/dataset.py`.
pub fn cohort_slice_bytes(
    sub_chunk_size: usize,
    chunk_size: usize,
    tps: usize,
    steps: usize,
    bs: usize,
    token_bytes: usize,
) -> usize {
    const MIB: usize = 1024 * 1024;
    let tb = if token_bytes == 2 { 2usize } else { 4usize };
    let need_raw = steps
        .saturating_mul(bs)
        .saturating_mul(tps)
        .saturating_mul(tb);
    let need = need_raw.div_ceil(MIB).saturating_mul(MIB);
    let sized = sub_chunk_size.max(need.min(COHORT_MAX_SLICE_BYTES));
    chunk_size.min(sized).max(1)
}

/// Deterministic cohort reading order (`StreamingShardDataset._cohort_windows`).
struct CohortWindowOrder {
    slot: u64,
    n_windows: usize,
    cached_epoch: Option<usize>,
    cached_perm: Vec<usize>,
}

impl CohortWindowOrder {
    fn new(slot: u64, n_windows: usize) -> Self {
        Self {
            slot,
            n_windows: n_windows.max(1),
            cached_epoch: None,
            cached_perm: Vec::new(),
        }
    }

    fn windows_at(&mut self, pos: usize, count: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let idx = pos + i;
            let ep = idx / self.n_windows;
            let j = idx % self.n_windows;
            if self.cached_epoch != Some(ep) {
                let s0 = (self.slot & 0xffff_ffff) as u32;
                let s1 = ((ep as u64) & 0xffff_ffff) as u32;
                let mut rng = mt19937::LegacyRandomState::from_seed_slice(&[s0, s1]);
                self.cached_perm = rng.permutation(self.n_windows);
                self.cached_epoch = Some(ep);
            }
            out.push(self.cached_perm[j]);
        }
        out
    }
}

// ============================================================================
// Wire Schemas & Configuration
// ============================================================================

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
    /// Periodic coordinator heartbeat + round-rollover polling interval during training.
    pub heartbeat_interval: Duration,
    /// Cross-platform gaming / creative-app auto-pause configuration.
    pub pause_cfg: ActivityPauseConfig,
    /// Optional external stop flag (wired to SIGINT / Ctrl-C / TUI / Web UI stop).
    pub stop_flag: Option<Arc<AtomicBool>>,
    /// Optional shared telemetry & Web Dashboard control handle.
    pub control: Option<Arc<ClientControl>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct V17RoundStatus {
    #[serde(default, alias = "currentRound")]
    pub current_round: u64,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default, alias = "maxRoundHours")]
    pub max_round_hours: Option<f64>,
    #[serde(default, alias = "roundElapsedHours")]
    pub round_elapsed_hours: Option<f64>,
}

impl V17RoundStatus {
    fn at_upload_cutoff(&self) -> bool {
        let (Some(max_h), Some(el_h)) = (self.max_round_hours, self.round_elapsed_hours) else {
            return false;
        };
        let rem = max_h - el_h;
        rem.is_finite() && rem <= (ROUND_UPLOAD_RESERVE_MIN / 60.0) + 1e-9
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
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
    pub flexible_microbatch: bool,
    #[serde(default)]
    pub target_autocast: Option<String>,
    #[serde(default)]
    pub target_optimizer: Option<String>,
    #[serde(default)]
    pub target_delta_codec: Option<String>,
    #[serde(default)]
    pub target_sparse_frac: Option<f32>,
    #[serde(default)]
    pub target_engram_codec: Option<String>,
    #[serde(default, rename = "targetDeltaNetKernel")]
    pub target_deltanet_kernel: Option<String>,
    #[serde(default)]
    pub control_codec: Option<String>,
    #[serde(default)]
    pub target_lr: Option<f64>,
    #[serde(default)]
    pub target_warmup_steps: Option<usize>,
    #[serde(default)]
    pub is_solo: Option<bool>,
    #[serde(default)]
    pub cohort_size: Option<usize>,
}

impl V17CrossCheckConfig {
    /// Preserve the order, number of windows per optimizer step and any partial tail.
    fn local_layout(&self, requested: usize) -> Option<(usize, usize, usize)> {
        if !self.enabled
            || !self.flexible_microbatch
            || self.target_seed.is_none()
            || !matches!(requested, 1 | 2 | 4 | 8)
        {
            return None;
        }
        let batch = self.target_batch_size?;
        let total = batch.checked_mul(self.target_local_steps?)?;
        let window = batch.checked_mul(self.target_accum_steps?)?;
        if batch == requested
            || total == 0
            || window == 0
            || total % requested != 0
            || window % requested != 0
        {
            return None;
        }
        Some((total / requested, requested, window / requested))
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17CheckpointDiffFile {
    #[serde(default)]
    pub base_sha256: String,
    #[serde(default)]
    pub target_sha256: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub patch_sha256: String,
    #[serde(default)]
    pub patch_size: u64,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17CheckpointDiff {
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub base_revision: String,
    #[serde(default)]
    pub base_step: u64,
    #[serde(default)]
    pub step: u64,
    #[serde(default)]
    pub patch_only: bool,
    #[serde(default)]
    pub files: BTreeMap<String, V17CheckpointDiffFile>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17WeightFile {
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub size: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17WeightFiles {
    #[serde(default)]
    pub model: Option<V17WeightFile>,
    #[serde(default)]
    pub engram: Option<V17WeightFile>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17WeightsConfig {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub step: Option<u64>,
    #[serde(default)]
    pub files: Option<V17WeightFiles>,
    #[serde(default)]
    pub checkpoint_diff: Option<V17CheckpointDiff>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17ShardConfig {
    #[serde(default)]
    pub slot: Option<u64>,
    #[serde(default)]
    pub shard_id: Option<String>,
    #[serde(default)]
    pub total: Option<usize>,
    #[serde(default)]
    pub peer_gpus: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17DatasetConfig {
    #[serde(default, alias = "repo")]
    pub repo_id: Option<String>,
    #[serde(default)]
    pub chunk_idx: Option<usize>,
    #[serde(default)]
    pub epoch: Option<u64>,
    #[serde(default, alias = "sliceSize")]
    pub sub_chunk_size: Option<usize>,
    #[serde(default)]
    pub tokens_per_sample: Option<usize>,
    #[serde(default)]
    pub slot: Option<u64>,
    #[serde(default)]
    pub token_bytes: Option<usize>,
    /// Direct URL override (used by local mock/LAN coordinators during integration tests).
    #[serde(default)]
    pub chunk_url: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17ModelConfig {
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub emb_shared: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17BrokerDeltaMeta {
    pub url: String,
    #[serde(default)]
    pub codec: Option<String>,
    #[serde(default)]
    pub base_bytes: usize,
    #[serde(default)]
    pub engram_tail_bytes: usize,
    #[serde(default)]
    pub engram_dim: usize,
    #[serde(default)]
    pub engram_buckets: usize,
    #[serde(default)]
    pub total_bytes: usize,
    #[serde(default)]
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17BrokerEvalSpec {
    #[serde(default)]
    pub repo_id: Option<String>,
    #[serde(default)]
    pub chunk_url: Option<String>,
    #[serde(default)]
    pub chunk_idx: usize,
    #[serde(default)]
    pub sub_chunk_size: Option<usize>,
    #[serde(default)]
    pub tokens_per_sample: Option<usize>,
    #[serde(default)]
    pub token_bytes: Option<usize>,
    #[serde(default)]
    pub seq_len: Option<usize>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub slice_slot: Option<u64>,
    #[serde(default)]
    pub window_count: usize,
    #[serde(default)]
    pub window_indices: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17BrokerTrainEvalSpec {
    #[serde(default)]
    pub repo_id: Option<String>,
    #[serde(default)]
    pub chunk_url: Option<String>,
    #[serde(default)]
    pub chunk_idx: usize,
    #[serde(default)]
    pub sub_chunk_size: Option<usize>,
    #[serde(default)]
    pub tokens_per_sample: Option<usize>,
    #[serde(default)]
    pub token_bytes: Option<usize>,
    #[serde(default)]
    pub seq_len: Option<usize>,
    #[serde(default)]
    pub slot: u64,
    #[serde(default)]
    pub slice_slot: Option<u64>,
    #[serde(default)]
    pub cohort_mode: bool,
    #[serde(default)]
    pub steps: usize,
    #[serde(default)]
    pub batch_size: usize,
    #[serde(default)]
    pub window_count: usize,
    #[serde(default)]
    pub window_indices: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct V17TaskMetadata {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub task_type: Option<String>,
    #[serde(default)]
    pub protocol: Option<String>,
    #[serde(default)]
    pub verify_job_id: Option<String>,
    #[serde(default)]
    pub lease_seconds: Option<u64>,
    #[serde(default)]
    pub delta: Option<V17BrokerDeltaMeta>,
    #[serde(default)]
    pub eval: Option<V17BrokerEvalSpec>,
    #[serde(default)]
    pub train_eval: Option<V17BrokerTrainEvalSpec>,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub global_step: u64,
    #[serde(default)]
    pub current_round: Option<u64>,
    #[serde(default)]
    pub created_at: Option<f64>,
    #[serde(default)]
    pub local_steps: Option<usize>,
    #[serde(default)]
    pub model_version: Option<String>,
    #[serde(default)]
    pub model_size: Option<usize>,
    #[serde(default)]
    pub engram_params: Option<usize>,
    /// Upstream nested HuggingFace weights descriptor (`weights.{source,repo,revision,files}`).
    #[serde(default)]
    pub weights: Option<V17WeightsConfig>,
    /// Backwards-compatible flat fields (also accepted by local mock tests).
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
    pub shard_config: Option<V17ShardConfig>,
    #[serde(default)]
    pub cross_check: Option<V17CrossCheckConfig>,
    #[serde(default)]
    pub ticket: Option<serde_json::Value>,
    #[serde(default)]
    pub async_peer: Option<serde_json::Value>,
}

impl V17TaskMetadata {
    fn resolved_hf_repo(&self) -> Option<&str> {
        self.weights
            .as_ref()
            .and_then(|w| w.repo.as_deref())
            .or(self.hf_repo.as_deref())
    }

    fn resolved_hf_revision(&self) -> Option<&str> {
        self.weights
            .as_ref()
            .and_then(|w| w.revision.as_deref())
            .or(self.hf_revision.as_deref())
    }

    fn resolved_model_file(&self) -> (Option<&str>, Option<&str>) {
        let f = self
            .weights
            .as_ref()
            .and_then(|w| w.files.as_ref())
            .and_then(|fs| fs.model.as_ref());
        let url = f.and_then(|x| x.url.as_deref()).or(self.model_url.as_deref());
        let sha = f
            .and_then(|x| x.sha256.as_deref())
            .or(self.model_sha256.as_deref());
        (url, sha)
    }

    fn resolved_engram_file(&self) -> (Option<&str>, Option<&str>) {
        let f = self
            .weights
            .as_ref()
            .and_then(|w| w.files.as_ref())
            .and_then(|fs| fs.engram.as_ref());
        let url = f
            .and_then(|x| x.url.as_deref())
            .or(self.engram_url.as_deref());
        let sha = f
            .and_then(|x| x.sha256.as_deref())
            .or(self.engram_sha256.as_deref());
        (url, sha)
    }

    fn has_external_weights(&self) -> bool {
        let (m_url, _) = self.resolved_model_file();
        m_url.is_some()
            || self.resolved_hf_repo().is_some()
            || self
                .weights
                .as_ref()
                .and_then(|w| w.source.as_deref())
                .is_some_and(|s| s.eq_ignore_ascii_case("huggingface"))
    }

    fn resolved_slot(&self, cohort_mode: bool) -> u64 {
        if cohort_mode {
            if let Some(seed) = self.cross_check.as_ref().and_then(|c| c.target_seed) {
                return seed;
            }
        }
        self.shard_config
            .as_ref()
            .and_then(|s| s.slot)
            .or_else(|| self.dataset_config.as_ref().and_then(|d| d.slot))
            .unwrap_or(0)
    }

    fn is_v17_model(&self, spec: &ModelSpec) -> bool {
        let ver = self
            .model_version
            .as_deref()
            .or_else(|| self.model_config.as_ref().and_then(|m| m.version.as_deref()));
        match ver {
            Some(v) => v.eq_ignore_ascii_case("v1.7"),
            None => spec.name.contains("1.7") || spec.vocab_size <= 65_536,
        }
    }

    fn is_solo_task(&self, cohort_mode: bool) -> bool {
        if let Some(cc) = &self.cross_check {
            if let Some(is_solo) = cc.is_solo {
                return is_solo;
            }
            if let Some(cs) = cc.cohort_size {
                return cs == 1;
            }
        }
        !cohort_mode
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct V17SubmitMeta {
    pub task_id: String,
    pub global_step: u64,
    pub steps_completed: usize,
    pub local_steps: usize,
    pub optimizer_steps: usize,
    pub accum: usize,
    pub tokens_processed: usize,
    pub avg_loss: f32,
    pub loss: f32,
    pub cross_check_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_seed: Option<u64>,
    pub actual_steps: usize,
    pub actual_batch_size: usize,
    pub declared_batch_size: usize,
    pub oom_downscales: usize,
    pub actual_optimizer: String,
    pub actual_autocast: String,
    #[serde(rename = "actualDeltaNetKernel")]
    pub actual_deltanet_kernel: String,
    pub actual_lr: f64,
    pub actual_warmup_steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_codec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub async_peer: Option<serde_json::Value>,
    pub paradigm: String,
    pub delta_schema: String,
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
    pub optimizer_steps: usize,
    pub tokens_processed: usize,
    pub avg_loss: f32,
    pub observed_tok_s: f64,
    pub compressed_delta_bytes: usize,
    pub accepted: bool,
}

#[derive(Debug)]
enum HeartbeatVerdict {
    Continue,
    EndRound(String),
    Rejected(String),
}

/// Runs `/fl/heartbeat` and `/fl/round_status` concurrently so network round-trips overlap
/// instead of serializing, prioritizing `Rejected` > `EndRound` > `Continue`.
async fn probe_heartbeat_and_rollover(
    http: &reqwest::Client,
    base_url: &str,
    headers: &HeaderMap,
    expected_round: Option<u64>,
    task_id: &str,
) -> HeartbeatVerdict {
    let hb_url = format!("{base_url}/fl/heartbeat?taskId={task_id}");
    let rs_url = format!("{base_url}/fl/round_status");
    let hb_fut = async {
        let Ok(resp) = http
            .get(&hb_url)
            .headers(headers.clone())
            .timeout(Duration::from_secs(15))
            .send()
            .await
        else {
            return HeartbeatVerdict::Continue;
        };
        if resp.status().as_u16() == 200 {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if val.get("status").and_then(|v| v.as_str()) == Some("blocked") {
                    return HeartbeatVerdict::Rejected("client blocked by the coordinator".into());
                }
                if val.get("task").and_then(|v| v.as_str()) == Some("gone") {
                    return HeartbeatVerdict::EndRound(format!(
                        "The coordinator closed task {task_id}."
                    ));
                }
            }
        } else if resp.status().as_u16() == 403 {
            let detail = resp.text().await.unwrap_or_default();
            return HeartbeatVerdict::Rejected(format!("HTTP 403 — {detail}"));
        }
        HeartbeatVerdict::Continue
    };

    let rs_fut = async {
        let Ok(resp) = http
            .get(&rs_url)
            .headers(headers.clone())
            .timeout(Duration::from_secs(15))
            .send()
            .await
        else {
            return HeartbeatVerdict::Continue;
        };
        if resp.status().as_u16() == 403 {
            let detail = resp.text().await.unwrap_or_default();
            return HeartbeatVerdict::Rejected(format!("HTTP 403 — {detail}"));
        }
        if resp.status().is_success() {
            if let Ok(st) = resp.json::<V17RoundStatus>().await {
                if let Some(exp) = expected_round {
                    if st.current_round != exp {
                        return HeartbeatVerdict::EndRound(format!(
                            "Round {exp} ended before local training finished (coordinator moved on to round {}). Partial progress was not submitted.",
                            st.current_round
                        ));
                    }
                }
                if st.at_upload_cutoff() {
                    return HeartbeatVerdict::EndRound(format!(
                        "Round {} reached the {:.0}-minute upload cutoff.",
                        st.current_round, ROUND_UPLOAD_RESERVE_MIN
                    ));
                }
            }
        }
        HeartbeatVerdict::Continue
    };

    let (hb, rs) = tokio::join!(hb_fut, rs_fut);
    merge_heartbeat_verdicts(hb, rs)
}

fn merge_heartbeat_verdicts(a: HeartbeatVerdict, b: HeartbeatVerdict) -> HeartbeatVerdict {
    match (a, b) {
        (r @ HeartbeatVerdict::Rejected(_), _) | (_, r @ HeartbeatVerdict::Rejected(_)) => r,
        (e @ HeartbeatVerdict::EndRound(_), _) | (_, e @ HeartbeatVerdict::EndRound(_)) => e,
        _ => HeartbeatVerdict::Continue,
    }
}

/// Non-blocking background heartbeat runner so GPU micro-steps never stall waiting for
/// coordinator HTTP round-trips (eliminates periodic 0.8–1.6 s GPU dips every ~15–20 s).
struct BackgroundHeartbeat {
    stop: Arc<AtomicBool>,
    triggered: Arc<AtomicBool>,
    verdict: Arc<Mutex<Option<HeartbeatVerdict>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl BackgroundHeartbeat {
    fn start(
        http: reqwest::Client,
        base_url: String,
        headers: HeaderMap,
        interval: Duration,
        expected_round: Option<u64>,
        task_id: String,
        client_stop: Option<Arc<AtomicBool>>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let triggered = Arc::new(AtomicBool::new(false));
        let verdict = Arc::new(Mutex::new(None));

        let stop_bg = stop.clone();
        let triggered_bg = triggered.clone();
        let verdict_bg = verdict.clone();

        let handle = tokio::spawn(async move {
            let tick = Duration::from_millis(250);
            let mut next_due = Instant::now() + interval;
            loop {
                if stop_bg.load(Ordering::Relaxed)
                    || client_stop
                        .as_ref()
                        .is_some_and(|f| f.load(Ordering::Relaxed))
                {
                    break;
                }
                let now = Instant::now();
                if now < next_due {
                    tokio::time::sleep((next_due - now).min(tick)).await;
                    continue;
                }
                let v = probe_heartbeat_and_rollover(
                    &http,
                    &base_url,
                    &headers,
                    expected_round,
                    &task_id,
                )
                .await;
                if !matches!(v, HeartbeatVerdict::Continue) {
                    if let Ok(mut slot) = verdict_bg.lock() {
                        *slot = Some(v);
                    }
                    triggered_bg.store(true, Ordering::Release);
                    break;
                }
                next_due = Instant::now() + interval;
            }
        });

        Self {
            stop,
            triggered,
            verdict,
            handle,
        }
    }

    /// Lock-free check on the GPU hot path; only locks when a stop/reject verdict arrived.
    fn take_verdict(&self) -> Option<HeartbeatVerdict> {
        if !self.triggered.load(Ordering::Acquire) {
            return None;
        }
        self.verdict.lock().ok().and_then(|mut slot| slot.take())
    }
}

impl Drop for BackgroundHeartbeat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.abort();
    }
}

// ============================================================================
// Coordinator Client
// ============================================================================

pub struct V17CoordinatorClient {
    cfg: V17ClientConfig,
    http: reqwest::Client,
    device_id: String,
    client_version: String,
    detected_vram_gb: f64,
    detected_gpu_name: String,
    compute_cap_tag: String,
    last_observed_tok_s_bf16: Option<f64>,
    last_observed_tok_s_fp32: Option<f64>,
    engine: Option<BurnComputeEngine>,
    engine_shape: Option<(usize, usize)>,
    solo_ef_tag: Option<String>,
    solo_ef_residual: Option<Vec<f16>>,
    broker_base_loss_cache: Vec<(String, Vec<f32>)>,
    last_was_broker_verify: bool,
}

impl V17CoordinatorClient {
    /// Only use an offline measurement for this binary, device and task shape.
    fn measured_microbatch(&self, seq_len: usize) -> Option<usize> {
        let file = self.cfg.state_dir.join("cohort-layout.json");
        let row: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
        if row["version"] != env!("CARGO_PKG_VERSION")
            || row["device"] != format!("{:?}", self.cfg.device)
            || row["gpu"] != self.detected_gpu_name
            || row["budget"] != self.cfg.vram_limit_bytes
            || row["seq"] != seq_len
            || row["model"] != self.cfg.spec.name
        {
            return None;
        }
        let batch = usize::try_from(row["batch"].as_u64()?).ok()?;
        matches!(batch, 1 | 2 | 4 | 8).then_some(batch)
    }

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

        let detected_vram_gb = detect_device_vram_bytes(cfg.device)
            .unwrap_or(cfg.vram_limit_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0);
        let compute_cap_tag = cuda_compute_capability_tag(cfg.device).unwrap_or_default();
        let detected_gpu_name = infer_initial_gpu_name(cfg.device);
        let solo_ef_tag = std::env::var("CROWDGPT_DEVICE_ID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| (8..=32).contains(&s.len()));
        let solo_ef_residual = load_solo_ef_residual(&cfg.state_dir, solo_ef_tag.as_deref());

        Ok(Self {
            cfg,
            http,
            device_id,
            client_version,
            detected_vram_gb,
            detected_gpu_name,
            compute_cap_tag,
            last_observed_tok_s_bf16: None,
            last_observed_tok_s_fp32: None,
            engine: None,
            engine_shape: None,
            solo_ef_tag,
            solo_ef_residual,
            broker_base_loss_cache: Vec::new(),
            last_was_broker_verify: false,
        })
    }

    fn is_stopped(&self) -> bool {
        self.cfg
            .stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
            || self
                .cfg
                .control
                .as_ref()
                .is_some_and(|c| c.is_stopped())
    }

    fn ctrl_status(&self, status: &str) {
        if let Some(c) = &self.cfg.control {
            c.set_status(status);
        }
    }

    fn ctrl_log(&self, msg: &str) {
        if let Some(c) = &self.cfg.control {
            c.push_log(msg);
        }
    }

    fn backend_header_tag(&self) -> &'static str {
        if let Some(eng) = &self.engine {
            let b = eng.capabilities().backend.as_str();
            if b.contains("cuda") {
                return "CUDA";
            } else if b.contains("rocm") {
                return "ROCM";
            } else if b.contains("vulkan") {
                return "VULKAN";
            } else if b.contains("metal") {
                return "METAL";
            } else {
                return "CPU";
            }
        }
        match self.cfg.device {
            BackendChoice::Cuda(_) => "CUDA",
            BackendChoice::Rocm(_) => "ROCM",
            BackendChoice::Vulkan(_) => "VULKAN",
            BackendChoice::Metal => "METAL",
            BackendChoice::Cpu => "CPU",
            BackendChoice::Auto => {
                #[cfg(feature = "metal")]
                {
                    "METAL"
                }
                #[cfg(all(not(feature = "metal"), feature = "cuda"))]
                {
                    "CUDA"
                }
                #[cfg(all(not(feature = "metal"), not(feature = "cuda"), feature = "rocm"))]
                {
                    "ROCM"
                }
                #[cfg(all(
                    not(feature = "metal"),
                    not(feature = "cuda"),
                    not(feature = "rocm"),
                    feature = "vulkan"
                ))]
                {
                    "VULKAN"
                }
                #[cfg(all(
                    not(feature = "metal"),
                    not(feature = "cuda"),
                    not(feature = "rocm"),
                    not(feature = "vulkan")
                ))]
                {
                    "CPU"
                }
            }
        }
    }

    fn autocast_header_tag(&self) -> &'static str {
        if let Ok(raw) = std::env::var("CROWDGPT_DTYPE") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "fp32" | "float32" | "f32" => return "fp32",
                "bf16" | "bfloat16" | "fp16" | "float16" | "f16" => return "bf16",
                _ => {}
            }
        }
        // Always advertise the device's native capability (matching `client_headers.py`),
        // never letting a temporary FP32 fallback round lock the device into FP32 forever.
        if let Some(eng) = &self.engine {
            let caps = eng.capabilities();
            return if caps.supports_bf16 || caps.supports_f16 {
                "bf16"
            } else {
                "fp32"
            };
        }
        if matches!(self.cfg.device, BackendChoice::Cpu) {
            "fp32"
        } else {
            "bf16"
        }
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

        let gpu_name = self
            .engine
            .as_ref()
            .map(|e| e.capabilities().device_name.as_str())
            .unwrap_or(&self.detected_gpu_name);
        let bs = self.cfg.requested_batch.max(1);
        let bs_str = bs.to_string();
        let vram_str = format!("{:.2}", self.detected_vram_gb);
        let engram_flag = if self.cfg.spec.engram.is_some() {
            "1"
        } else {
            "0"
        };
        let autocast = self.autocast_header_tag();

        insert_str(&mut h, "x-client-backend", self.backend_header_tag());
        insert_str(&mut h, "x-client-engine", ENGINE_HEADER_VALUE);
        insert_str(&mut h, "x-client-batch-size", &bs_str);
        insert_str(&mut h, "x-client-batch-size-declared", &bs_str);
        insert_str(&mut h, "x-client-batch-size-v17", &bs_str);
        insert_str(&mut h, "x-client-batch-size-declared-v17", &bs_str);
        insert_str(&mut h, "x-client-oom-downscales", "0");
        insert_str(&mut h, "x-client-vram-gb", &vram_str);
        insert_str(&mut h, "x-client-gpu-name", gpu_name);
        insert_str(&mut h, "x-client-autocast", autocast);
        insert_str(&mut h, "x-client-optim", "adamw32");
        insert_str(&mut h, "x-client-optim-can-fp32", "1");
        insert_str(&mut h, "x-client-optim-can-8bit", "0");
        insert_str(&mut h, "x-client-engram", engram_flag);
        if checkpoint_diff_enabled() {
            insert_str(&mut h, "x-client-checkpoint-diff", CHECKPOINT_DIFF_CODEC);
        }
        if broker_verify_client_enabled() {
            insert_str(&mut h, "x-client-broker-verify", BROKER_VERIFY_PROTOCOL);
        }
        if !self.cfg.anon && async_peer_enabled() {
            insert_str(&mut h, "x-client-async-peer", ASYNC_PEER_PROTOCOL);
        }
        insert_str(&mut h, "x-client-spk3", SPK3_WIRE_TAG);
        insert_str(&mut h, "x-client-delta-codec", "sparse");
        insert_str(&mut h, "x-client-engram-codec", "q4");
        insert_str(&mut h, "x-client-target-lr", "1");
        insert_str(&mut h, "x-client-target-warmup", "1");
        insert_str(&mut h, "x-client-compiled", "0");
        insert_str(&mut h, "x-client-model-versions", "v1.7");
        insert_str(&mut h, "x-client-deltanet-kernel", "torch");
        insert_str(&mut h, "x-client-device", &self.device_id);
        insert_str(&mut h, "x-client-compute-cap", &self.compute_cap_tag);
        insert_str(&mut h, "x-client-version", &self.client_version);

        let bf16_tps = self
            .last_observed_tok_s_bf16
            .filter(|v| v.is_finite() && *v > 0.0);
        let fp32_tps = self
            .last_observed_tok_s_fp32
            .filter(|v| v.is_finite() && *v > 0.0);
        let legacy_tps = if autocast == "fp32" {
            fp32_tps
        } else {
            match (bf16_tps, fp32_tps) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        };
        if let Some(tps) = legacy_tps {
            let tps_str = format!("{tps:.0}");
            insert_str(&mut h, "x-client-tokens-per-sec", &tps_str);
        }
        if let Some(tps) = bf16_tps {
            let tps_str = format!("{tps:.0}");
            insert_str(&mut h, "x-client-tokens-per-sec-bf16", &tps_str);
        }
        if let Some(tps) = fp32_tps {
            let tps_str = format!("{tps:.0}");
            insert_str(&mut h, "x-client-tokens-per-sec-fp32", &tps_str);
        }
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
        if resp.status().as_u16() == 401 {
            let detail = resp.text().await.unwrap_or_default();
            return Err(anyhow::Error::new(V17AuthExpired(detail)));
        }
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

    /// Performs one upstream-compatible heartbeat + round-rollover check (`heartbeat.py`).
    #[allow(dead_code)]
    async fn check_heartbeat_and_rollover(
        &self,
        expected_round: Option<u64>,
        task_id: &str,
    ) -> HeartbeatVerdict {
        probe_heartbeat_and_rollover(
            &self.http,
            self.base_url(),
            &self.base_headers(),
            expected_round,
            task_id,
        )
        .await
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
        if code == 401 {
            let detail = resp.text().await.unwrap_or_default();
            return Err(anyhow::Error::new(V17AuthExpired(detail)));
        }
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
        expected_size: Option<u64>,
        weights_cfg: Option<&V17WeightsConfig>,
    ) -> Result<(PathBuf, usize)> {
        let blobs_dir = self.cfg.state_dir.join("hf_weights").join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;

        // 1. Check content-addressed cache first if SHA-256 is known (zero re-download!)
        if let Some(sha) = expected_sha256 {
            let clean_sha = sha.trim().to_ascii_lowercase();
            if !clean_sha.is_empty() {
                if let Some(cached) = find_cached_blob(&blobs_dir, role, &clean_sha, expected_size) {
                    return Ok((cached, 0));
                }
            }
        }

        // 2. Try bounded one-hop `xor-zlib-v1` checkpoint diff reconstruction when advertised.
        if checkpoint_diff_enabled() {
            if let (Some(wcfg), Some(repo), Some(rev), Some(t_sha), Some(t_size)) = (
                weights_cfg,
                hf_repo,
                hf_rev,
                expected_sha256,
                expected_size,
            ) {
                if let Some(diff) = &wcfg.checkpoint_diff {
                    match validate_checkpoint_diff_row(
                        diff,
                        role,
                        rev,
                        repo,
                        t_sha,
                        t_size,
                        wcfg.step,
                    ) {
                        Ok(row) => {
                            let base_cached = find_cached_blob(
                                &blobs_dir,
                                role,
                                &row.base_sha256,
                                Some(row.size),
                            );
                            let base_path = if let Some(p) = base_cached {
                                Some((p, 0usize))
                            } else if diff.patch_only {
                                // `patchOnly=true`: commit omits full target; fetch anchor base first.
                                let (p, dl) = Box::pin(self.resolve_weight_blob(
                                    role,
                                    None,
                                    Some(repo),
                                    Some(&diff.base_revision),
                                    Some(&row.base_sha256),
                                    Some(row.size),
                                    None,
                                ))
                                .await?;
                                Some((p, dl))
                            } else {
                                None
                            };
                            if let Some((base_p, base_dl)) = base_path {
                                let endpoint = std::env::var("CROWDGPT_MODELDATA_ENDPOINT")
                                    .unwrap_or_else(|_| DEFAULT_HF_ENDPOINT.to_owned());
                                let patch_url = format!(
                                    "{}/{repo}/resolve/{rev}/{role}_bf16.xor.bin",
                                    endpoint.trim_end_matches('/')
                                );
                                println!(
                                    "Downloading {role} checkpoint patch ({} bytes)...",
                                    row.patch_size
                                );
                                match self.download_and_apply_patch(
                                    &patch_url,
                                    &base_p,
                                    &blobs_dir,
                                    role,
                                    row,
                                )
                                .await
                                {
                                    Ok((dst, patch_dl)) => {
                                        record_role_anchor(&blobs_dir, role, &dst, &base_p);
                                        return Ok((dst, base_dl + patch_dl));
                                    }
                                    Err(err) if !diff.patch_only => {
                                        eprintln!(
                                            "[v17] checkpoint patch fallback to full download for {role}: {err}"
                                        );
                                    }
                                    Err(err) => return Err(err),
                                }
                            }
                        }
                        Err(err) if diff.patch_only => {
                            return Err(err);
                        }
                        Err(_) => {}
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
            format!(
                "{}/{repo}/resolve/{rev}/{role}_bf16.safetensors",
                endpoint.trim_end_matches('/')
            )
        } else {
            bail!("task metadata provided neither explicit {role}Url nor weights.repo");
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
                bail!("{role} weight SHA-256 mismatch: got {actual_sha}, expected {exp_clean}");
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
        let tmp = blobs_dir.join(format!(
            ".{role}__{actual_sha}.{}.tmp",
            std::process::id()
        ));
        if let Err(err) = std::fs::write(&tmp, &bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
        atomic_install_blob(&tmp, &dst)?;
        touch_mtime(&dst);
        let _ = std::fs::remove_file(blobs_dir.join(format!("{role}.anchor")));
        Ok((dst, bytes.len()))
    }

    async fn download_and_apply_patch(
        &self,
        patch_url: &str,
        base_path: &Path,
        blobs_dir: &Path,
        role: &str,
        row: &V17CheckpointDiffFile,
    ) -> Result<(PathBuf, usize)> {
        let resp = self
            .http
            .get(patch_url)
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .with_context(|| format!("GET {patch_url}"))?;
        if !resp.status().is_success() {
            bail!("checkpoint patch {patch_url} failed: HTTP {}", resp.status());
        }
        let patch_bytes = resp.bytes().await?;
        if (patch_bytes.len() as u64) != row.patch_size {
            bail!(
                "checkpoint patch size mismatch: got {}, expected {}",
                patch_bytes.len(),
                row.patch_size
            );
        }
        let dst = blobs_dir.join(format!(
            "{role}__{}__{}.safetensors",
            row.target_sha256, row.size
        ));
        reconstruct_checkpoint_diff(base_path, &patch_bytes, &dst, row)?;
        Ok((dst, patch_bytes.len()))
    }

    async fn fetch_inline_weights(
        &self,
        spec: &ModelSpec,
    ) -> Result<(BTreeMap<String, Vec<f32>>, Option<Vec<f32>>, usize)> {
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
        let dl_bytes = raw.len();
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
        Ok((core_map, engram, dl_bytes))
    }

    /// Discovers `(resolved_url, chunk_size)` via `HEAD` (matching `dataset.py::_discover`,
    /// probing `chunk_{ci:04}.bin` then `chunk_{ci}.bin` for HuggingFace dataset repos).
    async fn discover_chunk_url_and_size(
        &self,
        ds: &V17DatasetConfig,
    ) -> Result<Option<(String, Option<usize>)>> {
        if let Some(u) = &ds.chunk_url {
            let size = match self
                .http
                .head(u)
                .timeout(Duration::from_secs(30))
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r
                    .headers()
                    .get(CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0),
                _ => None,
            };
            return Ok(Some((u.clone(), size)));
        }
        let Some(repo) = &ds.repo_id else {
            return Ok(None);
        };
        let endpoint = std::env::var("CROWDGPT_MODELDATA_ENDPOINT")
            .unwrap_or_else(|_| DEFAULT_HF_ENDPOINT.to_owned());
        let ep = endpoint.trim_end_matches('/');
        let ci = ds.chunk_idx.unwrap_or(0);
        let candidates = [
            format!("{ep}/datasets/{repo}/resolve/main/chunks/chunk_{ci:04}.bin"),
            format!("{ep}/datasets/{repo}/resolve/main/chunks/chunk_{ci}.bin"),
        ];
        for cand in &candidates {
            for _ in 0..2 {
                if let Ok(r) = self
                    .http
                    .head(cand)
                    .timeout(Duration::from_secs(30))
                    .send()
                    .await
                {
                    if r.status().is_success() {
                        if let Some(sz) = r
                            .headers()
                            .get(CONTENT_LENGTH)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.parse::<usize>().ok())
                            .filter(|&n| n > 0)
                        {
                            return Ok(Some((cand.clone(), Some(sz))));
                        }
                    }
                }
            }
        }
        Ok(Some((candidates[0].clone(), None)))
    }

    #[allow(clippy::too_many_arguments)]
    async fn fetch_token_slice(
        &self,
        ds: &V17DatasetConfig,
        slot: u64,
        cohort_mode: bool,
        tps: usize,
        steps: usize,
        bs: usize,
        default_token_bytes: usize,
    ) -> Result<(Vec<i64>, usize)> {
        let token_bytes = match ds.token_bytes {
            Some(2) => 2usize,
            Some(4) => 4usize,
            _ => default_token_bytes,
        };
        let need_tokens = steps.saturating_mul(bs).saturating_mul(tps).max(tps * 2);

        let Some((url, discovered_chunk_size)) = self.discover_chunk_url_and_size(ds).await? else {
            // Deterministic synthetic fallback if coordinator omitted datasetConfig
            let vocab = self.cfg.spec.vocab_size;
            let toks = (0..need_tokens)
                .map(|i| ((i * 7919 + 17) % vocab) as i64)
                .collect();
            return Ok((toks, 0));
        };

        let base_ss = ds.sub_chunk_size.unwrap_or(DEFAULT_SUBCHUNK_BYTES).max(1);
        let (start, end) = if let Some(chunk_size) = discovered_chunk_size {
            let sub_size = if cohort_mode {
                cohort_slice_bytes(base_ss, chunk_size, tps, steps, bs, token_bytes)
            } else {
                base_ss.min(chunk_size).max(1)
            };
            let n_slots = (chunk_size / sub_size).max(1);
            let off = ((slot as usize) % n_slots).saturating_mul(sub_size);
            let end = off.saturating_add(sub_size).min(chunk_size).saturating_sub(1);
            (off, end)
        } else {
            let sub_size = if cohort_mode {
                cohort_slice_bytes(base_ss, usize::MAX, tps, steps, bs, token_bytes)
            } else {
                base_ss.max(need_tokens * token_bytes)
            };
            let off = (slot as usize).saturating_mul(sub_size);
            let end = off.saturating_add(sub_size).saturating_sub(1);
            (off, end)
        };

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
        let dl_bytes = raw.len();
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
        if tokens.len() < tps {
            bail!(
                "downloaded token shard slice too short ({} tokens < tps={tps})",
                tokens.len()
            );
        }
        Ok((tokens, dl_bytes))
    }

    async fn submit_delta_gzip(&self, meta: &V17SubmitMeta, gzip_bytes: &[u8]) -> Result<bool> {
        let mb = (gzip_bytes.len() as f64) / (1024.0 * 1024.0);
        println!("[status] uploading");
        self.ctrl_status("Uploading");
        println!("Uploading {mb:.1} MB delta to server (in background)...");

        if gzip_bytes.len() <= MAX_DIRECT_UPLOAD_BYTES {
            let mut h = self.base_headers();
            h.insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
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
            if status == 401 {
                let detail = resp.text().await.unwrap_or_default();
                return Err(anyhow::Error::new(V17AuthExpired(detail)));
            }
            if status == 200 {
                let body: serde_json::Value = resp.json().await.unwrap_or_default();
                let dup = body
                    .get("duplicate")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let reason = body.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                if dup && reason != "already_submitted" {
                    println!("Not counted by server ({reason})");
                    emit_task_end(&meta.task_id, "not_counted", reason);
                    return Ok(false);
                }
                println!("Submitted successfully!");
                emit_task_end(&meta.task_id, "submitted", "");
                return Ok(true);
            }
            if !matches!(status, 413 | 429 | 500 | 502 | 503 | 504 | 524) {
                let detail = resp.text().await.unwrap_or_default();
                println!("Round lost — submit failed (HTTP {status}): {detail}");
                emit_task_end(
                    &meta.task_id,
                    "lost",
                    &format!("HTTP {status}: {detail}"),
                );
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
            if code == 401 {
                return Err(anyhow::Error::new(V17AuthExpired(detail)));
            }
            println!("Round lost — chunked init failed (HTTP {code}): {detail}");
            emit_task_end(&meta.task_id, "lost", &format!("HTTP {code}: {detail}"));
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
            h.insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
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
            for _ in 0..60 {
                if self.is_stopped() {
                    return Ok(false);
                }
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
                let st = sr.status();
                let st_code = st.as_u16();
                if st_code == 202 {
                    continue;
                }
                if st_code == 401 {
                    let detail = sr.text().await.unwrap_or_default();
                    return Err(anyhow::Error::new(V17AuthExpired(detail)));
                }
                if st.is_success() {
                    let body: serde_json::Value = sr.json().await.unwrap_or_default();
                    let dup = body
                        .get("duplicate")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let reason = body.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                    if dup && reason != "already_submitted" {
                        println!("Not counted by server ({reason})");
                        emit_task_end(&meta.task_id, "not_counted", reason);
                        return Ok(false);
                    }
                    println!("Submitted successfully!");
                    emit_task_end(&meta.task_id, "submitted", "");
                    return Ok(true);
                }
                let detail = sr.text().await.unwrap_or_default();
                println!("Round lost — async finalize HTTP {st}: {detail}");
                emit_task_end(&meta.task_id, "lost", &format!("HTTP {st}: {detail}"));
                return Ok(false);
            }
            bail!("async finalize timed out");
        }
        if fin_status == 200 {
            println!("Submitted successfully!");
            emit_task_end(&meta.task_id, "submitted", "");
            return Ok(true);
        }
        let detail = fin_resp.text().await.unwrap_or_default();
        println!("Round lost — finalize failed (HTTP {fin_status}): {detail}");
        emit_task_end(
            &meta.task_id,
            "lost",
            &format!("HTTP {fin_status}: {detail}"),
        );
        Ok(false)
    }

    async fn wait_if_paused(&self) -> bool {
        let mut logged_pause = false;
        loop {
            if self.is_stopped() {
                return false;
            }
            let manual_pause = self
                .cfg
                .control
                .as_ref()
                .is_some_and(|c| c.is_manual_paused());
            let act_reason = detect_activity_pause(&self.cfg.pause_cfg);
            if let Some(c) = &self.cfg.control {
                c.set_activity_pause(act_reason.clone());
            }
            if !manual_pause && act_reason.is_none() {
                if logged_pause {
                    println!("Activity pause cleared; resuming training.");
                }
                return true;
            }
            if !logged_pause {
                println!("[status] waiting");
                if let Some(reason) = &act_reason {
                    println!("Paused automatically: {reason}");
                } else {
                    println!("Paused manually via dashboard.");
                }
                logged_pause = true;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    fn clear_solo_ef(&mut self) {
        self.solo_ef_residual = None;
        let _ = std::fs::remove_file(solo_ef_path(&self.cfg.state_dir, self.solo_ef_tag.as_deref()));
    }

    /// Runs ONE complete CrowdGPT v1.7 round against the coordinator and returns the outcome.
    /// Returns `Ok(None)` when the coordinator says wait, or when a round rollover/cutoff/stop
    /// aborts the task cleanly without submitting partial progress.
    pub async fn run_one_round(&mut self, round_num: usize) -> Result<Option<V17RoundOutcome>> {
        if !self.wait_if_paused().await {
            return Ok(None);
        }
        println!("[status] waiting");
        self.ctrl_status("Waiting");

        let rs = self.fetch_round_status().await?;
        if let Some(st) = &rs {
            if st.at_upload_cutoff() {
                println!(
                    "Round {} is at the {:.0}-minute upload cutoff; waiting for next round...",
                    st.current_round, ROUND_UPLOAD_RESERVE_MIN
                );
                return Ok(None);
            }
        }
        let active_round_id = rs.as_ref().map(|r| r.current_round);

        let Some(md) = self.fetch_task_metadata().await? else {
            return Ok(None);
        };
        if md.task_type.as_deref() == Some("verify_delta") {
            self.last_was_broker_verify = true;
            if let Err(err) = self.run_broker_verify_job(&md).await {
                println!("[BROKER] Verification job failed ({err:#}); continuing.");
                self.ctrl_log(&format!("[BROKER] verification failed: {err}"));
            }
            return Ok(None);
        }
        self.last_was_broker_verify = false;
        if md.task_id.is_empty() {
            return Ok(None);
        }

        println!("Round {round_num}");
        println!("[status] downloading");
        self.ctrl_status("Downloading");
        self.ctrl_log(&format!(
            "Fetched task {} (global_step={})",
            md.task_id, md.global_step
        ));

        let spec = self.cfg.spec.clone();
        let cc = md.cross_check.as_ref();
        let cohort_mode = cc.is_some_and(|c| c.enabled);
        let is_solo_task = md.is_solo_task(cohort_mode);
        let seq_len = md
            .model_config
            .as_ref()
            .and_then(|mc| mc.max_seq_len)
            .unwrap_or(self.cfg.default_seq_len);
        // Upstream `rounds.py`: `targetLocalSteps` is the exact micro-step count; optimizer steps
        // run every `targetAccumSteps` micro-steps (plus any trailing partial accumulation window).
        let target_micro_steps = cc
            .and_then(|c| c.target_local_steps)
            .or(md.local_steps)
            .unwrap_or(4)
            .max(1);
        let req_batch = cc
            .and_then(|c| c.target_batch_size)
            .unwrap_or(self.cfg.requested_batch)
            .max(1);
        let grad_accum = cc.and_then(|c| c.target_accum_steps).unwrap_or(1).max(1);
        let reference_layout = (target_micro_steps, req_batch, grad_accum);
        let target_autocast_norm = cc
            .and_then(|c| c.target_autocast.as_deref())
            .map(|s| s.trim().to_ascii_lowercase());
        let requested_precision =
            resolve_round_precision(cohort_mode, target_autocast_norm.as_deref());
        let preference = std::env::var("CROWDGPT_COHORT_MICROBATCH").unwrap_or_default();
        let requested = match preference.trim() {
            "auto" if cohort_mode
                && cc.is_some_and(|c| c.flexible_microbatch)
                && req_batch.checked_mul(grad_accum) == Some(16)
                && matches!(self.cfg.device, BackendChoice::Rocm(_))
                && matches!(requested_precision, PrecisionMode::Bf16 | PrecisionMode::Auto) => {
                let measured = self.measured_microbatch(seq_len);
                if let Some(batch) = measured {
                    println!("[COHORT] Measured local batch={batch}");
                }
                measured
            }
            value => value.parse::<usize>().ok(),
        };
        let (target_micro_steps, req_batch, grad_accum) = requested
            .and_then(|b| cc?.local_layout(b))
            .unwrap_or(reference_layout);
        if (target_micro_steps, req_batch, grad_accum) != reference_layout {
            println!("[COHORT] Local layout: bs={req_batch} accum={grad_accum} micro-steps={target_micro_steps}");
        }
        let sparse_frac = cc.and_then(|c| c.target_sparse_frac).unwrap_or(0.0625);
        let engram_codec = match cc
            .and_then(|c| c.target_engram_codec.as_deref())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("bf16") => EngramDeltaCodec::Bf16,
            _ => EngramDeltaCodec::Q4,
        };
        let base_lr_f64 = cc
            .and_then(|c| c.target_lr)
            .filter(|&lr| lr.is_finite() && lr > 0.0 && lr <= MAX_V17_TARGET_LR)
            .unwrap_or(DEFAULT_V17_LR);
        let base_lr = base_lr_f64 as f32;
        let warmup_steps = cc
            .and_then(|c| c.target_warmup_steps)
            .unwrap_or(0)
            .min(MAX_V17_WARMUP_STEPS);
        let emb_beta = emb_shared_beta(
            md.created_at,
            md.model_config.as_ref().and_then(|mc| mc.emb_shared),
        );

        // Never silently demote an explicit asyncPeer assignment if the client did not opt in.
        if let Some(ap) = &md.async_peer {
            let proto_ok = ap
                .get("protocol")
                .and_then(|v| v.as_str())
                .is_some_and(|p| p == ASYNC_PEER_PROTOCOL);
            if !async_peer_enabled() || !proto_ok {
                println!(
                    "[COHORT] Received asyncPeer assignment without matching opt-in; skipping task cleanly."
                );
                println!("[status] waiting");
                return Ok(None);
            }
        }

        // Enforce cohort optimizer / autocast contract before downloading weights.
        if cohort_mode {
            if let Some(opt) = cc
                .and_then(|c| c.target_optimizer.as_deref())
                .map(|s| s.trim().to_ascii_lowercase())
            {
                if matches!(opt.as_str(), "adamw8bit" | "adamw8" | "adamw_8bit" | "8bit") {
                    println!(
                        "[COHORT] This task requires AdamW8bit; crowdgpt-v2 runs FP32 AdamW — aborting round cleanly."
                    );
                    println!("[status] waiting");
                    return Ok(None);
                }
            }
            println!(
                "[COHORT] ENABLED: seed={} steps={} bs_target={} accum={} autocast={} lr={} warmup={} embShared={}",
                cc.and_then(|c| c.target_seed).unwrap_or(0),
                target_micro_steps,
                req_batch,
                grad_accum,
                cc.and_then(|c| c.target_autocast.as_deref()).unwrap_or("auto"),
                base_lr_f64,
                warmup_steps,
                emb_beta
            );
        }

        // 1. Load initial weights (from HF content-addressed cache, xor-zlib-v1 patch, or inline payload)
        let mut downloaded_bytes = 0usize;
        let (start_core, start_engram) = if md.has_external_weights() {
            let (m_url, m_sha) = md.resolved_model_file();
            let (e_url, e_sha) = md.resolved_engram_file();
            let m_size = md
                .weights
                .as_ref()
                .and_then(|w| w.files.as_ref())
                .and_then(|f| f.model.as_ref())
                .and_then(|x| x.size);
            let e_size = md
                .weights
                .as_ref()
                .and_then(|w| w.files.as_ref())
                .and_then(|f| f.engram.as_ref())
                .and_then(|x| x.size);
            let hf_repo = md.resolved_hf_repo();
            let hf_rev = md.resolved_hf_revision();

            let (model_path, m_dl) = self
                .resolve_weight_blob(
                    "model",
                    m_url,
                    hf_repo,
                    hf_rev,
                    m_sha,
                    m_size,
                    md.weights.as_ref(),
                )
                .await?;
            downloaded_bytes += m_dl;

            let engram_path = if spec.engram.is_some() && (e_url.is_some() || hf_repo.is_some()) {
                let (ep, e_dl) = self
                    .resolve_weight_blob(
                        "engram",
                        e_url,
                        hf_repo,
                        hf_rev,
                        e_sha,
                        e_size,
                        md.weights.as_ref(),
                    )
                    .await?;
                downloaded_bytes += e_dl;
                Some(ep)
            } else {
                None
            };
            let loaded = load_v17_flat_blobs(&spec, &model_path, engram_path.as_deref())?;
            let mut keep_paths: Vec<&Path> = vec![model_path.as_path()];
            if let Some(ep) = engram_path.as_deref() {
                keep_paths.push(ep);
            }
            prune_hf_weight_cache(&self.cfg.state_dir, &keep_paths);
            loaded
        } else {
            let (c, e, dl) = self.fetch_inline_weights(&spec).await?;
            downloaded_bytes += dl;
            (c, e)
        };

        if self.is_stopped() {
            println!("Training interrupted. Partial progress was not submitted.");
            return Ok(None);
        }

        println!("[status] preparing");
        self.ctrl_status("Preparing");
        // Reuse existing BurnComputeEngine across rounds to keep compiled GPU kernels hot,
        // unless the coordinator switched precision (e.g. mixed-arch fallback to FP32).
        let precision_changed = self.engine.as_ref().is_some_and(|eng| {
            let caps = eng.capabilities();
            match requested_precision {
                PrecisionMode::F32 => caps.active_precision != PrecisionMode::F32,
                PrecisionMode::Bf16 => caps.active_precision != PrecisionMode::Bf16,
                PrecisionMode::F16 => caps.active_precision != PrecisionMode::F16,
                PrecisionMode::Auto => {
                    let best = if caps.supports_bf16 {
                        PrecisionMode::Bf16
                    } else if caps.supports_f16 {
                        PrecisionMode::F16
                    } else {
                        PrecisionMode::F32
                    };
                    caps.active_precision != best
                }
            }
        });
        if precision_changed || self.engine_shape != Some((req_batch, seq_len)) {
            self.engine = None;
            self.engine_shape = None;
        }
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
                requested_precision,
                self.cfg.vram_limit_bytes,
                req_batch,
                seq_len,
            )?;
            eng.self_check()?;
            let caps = eng.capabilities();
            let bp = eng.budget_plan();
            println!(
                "Engine ready: {} ({}, {:?}, optim={}, cached_blocks={}/{}, act_compress={}, grad={}, ce_chunk={}, ffn_cache={}, r9700_profile={})",
                caps.device_name,
                caps.backend,
                caps.active_precision,
                eng.optimizer_mode_label(),
                eng.max_cached_fused_blocks(),
                spec.effective_layers(),
                if eng.compress_saved_acts() { "int8" } else { "off" },
                eng.grad_dtype_label(),
                bp.ce_chunk_tokens,
                eng.saves_ffn_activations(),
                eng.r9700_profile_label(),
            );
            self.engine = Some(eng);
            self.engine_shape = Some((req_batch, seq_len));
        }

        // Guard: if a cohort explicitly required reduced precision (`bf16`/`fp16`) but this
        // device only supports FP32 (CPU or Pascal GPU), do not submit a mismatched FP32 delta.
        let active_prec = self
            .engine
            .as_ref()
            .expect("engine initialized")
            .capabilities()
            .active_precision;
        if cohort_mode
            && matches!(
                target_autocast_norm.as_deref(),
                Some("bf16" | "bfloat16" | "fp16" | "float16" | "f16")
            )
            && active_prec == PrecisionMode::F32
        {
            println!(
                "[COHORT] This task requires reduced precision (bf16/f16), but this device only supports FP32 — aborting round cleanly."
            );
            println!("[status] waiting");
            return Ok(None);
        }

        let quantized = self.engine.as_ref().expect("engine initialized").uses_quantized_adamw();
        if cohort_mode
            && quantized
            && cc.and_then(|c| c.target_optimizer.as_deref())
                .is_some_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("any"))
        {
            println!("[COHORT] The selected memory plan needs 8-bit AdamW, incompatible with this assignment.");
            println!("[status] waiting");
            return Ok(None);
        }
        let eff_b = {
            let engine = self.engine.as_mut().expect("engine initialized");
            // Exact upstream CrowdGPT v1.7 AdamW defaults: wd=0.01, engram_lr=base_lr, clip=1.0
            engine.set_optimizer_hparams(base_lr, base_lr, V17_WEIGHT_DECAY, V17_GRAD_CLIP_NORM);
            engine.set_emb_shared_beta(emb_beta);
            // A shorter last sub-batch would overweight those samples when normalizing
            // by the number of sub-batches. Keep all sub-batches equally sized.
            let limit = engine.budget_plan().micro_batch.min(req_batch).max(1);
            (1..=limit).rev().find(|b| req_batch % b == 0).unwrap_or(1)
        };
        println!("[COHORT] Execution batch={eff_b} samples per sub-batch");

        // 2. Fetch training shard slice (exact upstream `dataset.py` cohort sizing & slot offset)
        let ds_cfg = md.dataset_config.clone().unwrap_or_default();
        let tps = ds_cfg.tokens_per_sample.unwrap_or(seq_len + 1).max(seq_len + 1);
        let default_tb = if md.is_v17_model(&spec) { 2usize } else { 4usize };
        let slot = md.resolved_slot(cohort_mode);
        let (shard_tokens, shard_dl) = self
            .fetch_token_slice(
                &ds_cfg,
                slot,
                cohort_mode,
                tps,
                target_micro_steps,
                req_batch,
                default_tb,
            )
            .await?;
        downloaded_bytes += shard_dl;
        let n_windows = (shard_tokens.len() / tps).max(1);

        // 3. Train local micro-steps matching upstream `rounds.py` + `warmup.py` + `guard.py`
        let task_round = active_round_id.or(md.current_round);
        let sc = md.shard_config.as_ref();
        let peers: Option<Vec<String>> = sc.and_then(|s| s.peer_gpus.as_ref()).map(|list| {
            list.iter()
                .take(8)
                .map(|p| p.chars().take(64).collect())
                .collect()
        });
        if let Ok(json) = serde_json::to_string(&serde_json::json!({
            "taskId": md.task_id,
            "pool": sc.and_then(|s| s.shard_id.as_deref()),
            "chunk": ds_cfg.chunk_idx,
            "steps": target_micro_steps,
            "round": task_round,
            "epoch": ds_cfg.epoch,
            "poolSize": sc.and_then(|s| s.total),
            "peers": peers,
        })) {
            println!("[task] {json}");
        }
        println!("[status] training");
        if let Some(c) = &self.cfg.control {
            c.begin_round(round_num, md.global_step, target_micro_steps as u32);
        }

        let t_train = Instant::now();
        let measure_layout = std::env::var_os("CG_PROFILE_COHORT").is_some();
        let mut after_warmup = None;
        let bg_heartbeat = if !self.cfg.heartbeat_interval.is_zero() {
            Some(BackgroundHeartbeat::start(
                self.http.clone(),
                self.base_url().to_owned(),
                self.base_headers(),
                self.cfg.heartbeat_interval,
                active_round_id,
                md.task_id.clone(),
                self.cfg.stop_flag.clone(),
            ))
        } else {
            None
        };
        let mut cohort_sampler = CohortWindowOrder::new(slot, n_windows);
        let non_cohort_seed_base: u32 = ((slot & 0xffff) as u32).wrapping_mul(997);

        let mut micro_step = 0usize;
        let mut opt_applied = 0usize;
        let mut opt_skipped = 0usize;
        let nonfinite_limit = if cohort_mode { 1usize } else { 3usize };
        let mut loss_sum = 0.0_f64;
        let mut loss_count = 0usize;
        let mut total_tokens = 0usize;
        let mut aborted_reason: Option<String> = None;

        while micro_step < target_micro_steps {
            if self.is_stopped() {
                aborted_reason = Some("Training interrupted. Partial progress was not submitted.".into());
                break;
            }
            tokio::task::yield_now().await;
            if let Some(verdict) = bg_heartbeat.as_ref().and_then(|hb| hb.take_verdict()) {
                match verdict {
                    HeartbeatVerdict::Continue => {}
                    HeartbeatVerdict::EndRound(msg) => {
                        aborted_reason = Some(msg);
                        break;
                    }
                    HeartbeatVerdict::Rejected(detail) => {
                        bail!("coordinator rejected this client during the round: {detail}");
                    }
                }
            }

            {
                let engine = self.engine.as_mut().expect("engine initialized");
                engine.zero_grads();
            }

            let mut accum_samples = 0usize;
            let mut accum_sub_steps = 0usize;

            for mi in 0..grad_accum {
                if micro_step >= target_micro_steps || self.is_stopped() {
                    break;
                }
                if let Some(verdict) = bg_heartbeat.as_ref().and_then(|hb| hb.take_verdict()) {
                    match verdict {
                        HeartbeatVerdict::Continue => {}
                        HeartbeatVerdict::EndRound(msg) => {
                            aborted_reason = Some(msg);
                            break;
                        }
                        HeartbeatVerdict::Rejected(detail) => {
                            bail!("coordinator rejected this client during the round: {detail}");
                        }
                    }
                }
                let t_step = Instant::now();
                // Draw exact `req_batch` windows for this micro-step
                let window_ids = if cohort_mode {
                    cohort_sampler.windows_at(micro_step * req_batch, req_batch)
                } else {
                    let sd = non_cohort_seed_base
                        .wrapping_add((micro_step as u32).wrapping_mul(1000))
                        .wrapping_add(mi as u32);
                    mt19937::LegacyRandomState::from_u32(sd).randint(n_windows, req_batch)
                };

                // If VRAM required splitting `req_batch` into smaller `eff_b` sub-batches,
                // process the EXACT same `window_ids` in chunks of `eff_b`!
                let mut micro_loss_sum = 0.0_f64;
                let mut micro_chunks = 0usize;
                let mut micro_tokens = 0usize;
                let next_step = micro_step + 1;
                let want_preview = next_step == 1 || next_step % 10 == 0;
                let mut preview_cards = Vec::new();

                let engine = self.engine.as_mut().expect("engine initialized");
                for (chunk_idx, chunk) in window_ids.chunks(eff_b).enumerate() {
                    let cb = chunk.len();
                    let mut batch_toks = Vec::with_capacity(cb * (seq_len + 1));
                    for &w_idx in chunk {
                        let start_off = w_idx * tps;
                        batch_toks.extend_from_slice(&shard_tokens[start_off..start_off + seq_len + 1]);
                    }
                    let capture = want_preview && chunk_idx == 0;
                    engine.set_capture_preview(capture);
                    let rep = engine.forward_backward_microbatch(&batch_toks, cb, seq_len)?;
                    if capture {
                        engine.set_capture_preview(false);
                        preview_cards = engine.take_preview_cards();
                    }
                    let reported_loss = select_reported_step_loss(&rep);
                    if reported_loss.is_finite() {
                        micro_loss_sum += f64::from(reported_loss) * (cb as f64);
                    }
                    micro_chunks += cb;
                    micro_tokens += rep.tokens;
                    accum_sub_steps += 1;
                }

                micro_step += 1;
                accum_samples += micro_chunks;
                total_tokens += micro_tokens;

                let step_loss = if micro_chunks > 0 {
                    (micro_loss_sum / (micro_chunks as f64)) as f32
                } else {
                    0.0
                };
                if step_loss.is_finite() && micro_chunks > 0 {
                    loss_sum += f64::from(step_loss);
                    loss_count += 1;
                }

                let elapsed_total = t_train.elapsed().as_secs_f64().max(1e-4);
                let live_tps = (total_tokens as f64) / elapsed_total;
                let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                let rem_steps = target_micro_steps.saturating_sub(micro_step);
                let left_min = (rem_steps as f64)
                    * ((elapsed_total * 1000.0 / (micro_step as f64)).max(step_ms * 0.25) / 60_000.0);

                println!(
                    "[train] step {micro_step}/{target_micro_steps} loss={step_loss:.4} tps={} left={left_min:.2}m",
                    live_tps.round() as u64
                );
                if !preview_cards.is_empty() {
                    if let Ok(json) = serde_json::to_string(&serde_json::json!({
                        "step": micro_step,
                        "cards": preview_cards,
                    })) {
                        println!("[preview] {json}");
                    }
                }
                if let Some(c) = &self.cfg.control {
                    c.record_local_step(micro_step as u32, f64::from(step_loss), live_tps);
                }
            }

            if aborted_reason.is_some()
                || self.is_stopped()
                || accum_sub_steps == 0
                || accum_samples == 0
            {
                if aborted_reason.is_none() && self.is_stopped() {
                    aborted_reason =
                        Some("Training interrupted. Partial progress was not submitted.".into());
                }
                break;
            }

            // Linear warmup (upstream `warmup._warmup_lr_scale(applied, warmup_steps)`):
            // scale = min(1.0, (applied + 1) / warmup_steps) before stepping!
            let lr_scale = if warmup_steps > 0 {
                (((opt_applied + 1) as f32) / (warmup_steps as f32)).min(1.0)
            } else {
                1.0
            };
            let step_lr = base_lr * lr_scale;

            let opt_rep = {
                let engine = self.engine.as_mut().expect("engine initialized");
                engine.set_learning_rates(step_lr, step_lr);
                engine.optimizer_step(1.0 / (accum_sub_steps as f32))?
            };

            if opt_rep.skipped_overflow {
                opt_skipped += 1;
                println!(
                    "[guard] skipped non-finite optimizer step ({opt_skipped}/{nonfinite_limit}) at micro_step={micro_step}"
                );
                if opt_skipped >= nonfinite_limit {
                    self.clear_solo_ef();
                    aborted_reason = Some(format!(
                        "Aborted round after {opt_skipped} non-finite optimizer step(s); partial progress discarded."
                    ));
                    break;
                }
            } else {
                opt_applied += 1;
                if measure_layout && opt_applied == 1 {
                    after_warmup = Some((Instant::now(), total_tokens));
                }
            }
        }
        drop(bg_heartbeat);

        let train_secs = t_train.elapsed().as_secs_f64().max(1e-4);
        let observed_tok_s = (total_tokens as f64) / train_secs;
        if let Some((start, skipped)) = after_warmup {
            let measured = total_tokens - skipped;
            let elapsed = start.elapsed().as_secs_f64().max(1e-4);
            println!("[layout] measured={} seconds={elapsed:.6} tok_s={:.2} total_tok_s={observed_tok_s:.2}",
                measured, measured as f64 / elapsed);
        }
        if !self.is_stopped() && total_tokens > 0 && train_secs >= 0.05 {
            match active_prec {
                PrecisionMode::Bf16 | PrecisionMode::F16 => {
                    self.last_observed_tok_s_bf16 = Some(observed_tok_s);
                }
                PrecisionMode::F32 | PrecisionMode::Auto => {
                    self.last_observed_tok_s_fp32 = Some(observed_tok_s);
                }
            }
        }

        if let Some(reason) = aborted_reason {
            println!("{reason}");
            self.ctrl_log(&reason);
            println!("[status] waiting");
            return Ok(None);
        }
        if cohort_mode && micro_step != target_micro_steps {
            println!(
                "[COHORT] only completed {micro_step}/{target_micro_steps} steps; aborting upload"
            );
            println!("[status] waiting");
            return Ok(None);
        }

        let avg_loss = if loss_count > 0 {
            (loss_sum / (loss_count as f64)) as f32
        } else {
            0.0
        };

        // 4. Export weights, verify ALL weights are finite (never risk a 24h subnet ban!), and compute delta
        let end_weights = self
            .engine
            .as_ref()
            .expect("engine initialized")
            .export_master_weights();
        let weights_finite = end_weights
            .values()
            .all(|v| v.iter().all(|x| x.is_finite()));
        if !weights_finite {
            println!(
                "The trained weights contain NaN/Inf; discarding this task without uploading."
            );
            self.clear_solo_ef();
            println!("[status] waiting");
            return Ok(None);
        }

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

        // Negotiate SPK3 strictly from `crossCheck.controlCodec == "v17-fp32-1"` (matching
        // upstream `delta_encode.py`): when the coordinator runs with `USE_SPK3=False` and omits
        // `controlCodec`, we MUST send SPK2 (`controlCodec` omitted) or the server rejects with
        // HTTP 400 ("wrong sparse container for this server").
        let use_spk3 = should_use_spk3(
            cc.and_then(|c| c.control_codec.as_deref()),
            total_core,
            sparse_frac,
        );
        let use_ef = is_solo_task && !cohort_mode;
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

        // Persist updated Solo Error-Feedback residual atomically so restarts keep continuity!
        if ef_used {
            if let Some(buf) = &self.solo_ef_residual {
                if let Err(err) =
                    save_solo_ef_residual(&self.cfg.state_dir, self.solo_ef_tag.as_deref(), buf)
                {
                    eprintln!("[v17] warning: could not persist solo_ef_residual.f16: {err}");
                }
            }
        }

        // 5. Encode sparse Engram delta (`q4` or `bf16`)
        let (has_engram, eg_indices, eg_values) = match (
            &spec.engram,
            &start_engram,
            end_weights.get("engram.table.weight"),
        ) {
            (Some(eg), Some(init_eg), Some(cur_eg)) => {
                let enc =
                    encode_engram_sparse_delta(cur_eg, init_eg, eg.dim, engram_codec, 0.995, 0.10)?;
                (true, enc.row_indices, enc.row_values_bytes)
            }
            _ => (false, Vec::new(), Vec::new()),
        };

        let actual_autocast = match active_prec {
            PrecisionMode::Bf16 | PrecisionMode::F16 => "bf16".to_owned(),
            PrecisionMode::F32 | PrecisionMode::Auto => "fp32".to_owned(),
        };
        let control_codec = use_spk3.then(|| SPK3_WIRE_TAG.to_owned());
        let delta_schema = if emb_beta < 1.0 {
            "embproj1".to_owned()
        } else {
            "plain".to_owned()
        };

        let meta = V17SubmitMeta {
            task_id: md.task_id.clone(),
            global_step: md.global_step,
            steps_completed: micro_step,
            local_steps: micro_step,
            optimizer_steps: opt_applied,
            accum: grad_accum,
            tokens_processed: total_tokens,
            avg_loss,
            loss: avg_loss,
            cross_check_used: cohort_mode,
            actual_seed: if cohort_mode {
                cc.and_then(|c| c.target_seed)
            } else {
                None
            },
            actual_steps: micro_step,
            actual_batch_size: req_batch,
            declared_batch_size: self.cfg.requested_batch.max(1),
            oom_downscales: 0,
            actual_optimizer: if quantized { "adamw8bit" } else { "adamw_fp32" }.to_owned(),
            actual_autocast,
            actual_deltanet_kernel: "torch".to_owned(),
            actual_lr: base_lr_f64,
            actual_warmup_steps: warmup_steps,
            control_codec,
            ticket_id: md
                .ticket
                .as_ref()
                .and_then(|t| t.get("ticketId"))
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            async_peer: md.async_peer.clone(),
            paradigm: "backprop".to_owned(),
            delta_schema,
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

        // Final rollover check right before uploading (matches `heartbeat.commit()`)
        if !self.cfg.heartbeat_interval.is_zero() {
            match self
                .check_heartbeat_and_rollover(active_round_id, &md.task_id)
                .await
            {
                HeartbeatVerdict::Continue => {}
                HeartbeatVerdict::EndRound(msg) => {
                    println!("{msg} Skipping stale upload.");
                    println!("[status] waiting");
                    return Ok(None);
                }
                HeartbeatVerdict::Rejected(detail) => {
                    bail!("coordinator rejected this client before upload: {detail}");
                }
            }
        }

        // 7. Submit to coordinator
        println!(
            "[CODEC] base={} ({} B, ctrl={:?}) engram={} rows ({}) schema={} gzip={:.1} MB",
            meta.base_codec,
            meta.base_bytes,
            meta.control_codec,
            meta.engram_sparse_count,
            meta.engram_codec,
            meta.delta_schema,
            gzip_payload.len() as f64 / (1024.0 * 1024.0),
        );
        let accepted = match self.submit_delta_gzip(&meta, &gzip_payload).await {
            Ok(ok) => ok,
            Err(err) => {
                emit_task_end(&meta.task_id, "lost", &err.to_string());
                return Err(err);
            }
        };
        if let Some(c) = &self.cfg.control {
            c.record_round_complete(
                total_tokens as u64,
                false,
                downloaded_bytes,
                gzip_payload.len(),
                avg_loss,
                observed_tok_s,
            );
            c.set_status("Waiting");
        }
        println!("[status] waiting");

        Ok(Some(V17RoundOutcome {
            task_id: md.task_id,
            global_step: md.global_step,
            steps_completed: micro_step,
            optimizer_steps: opt_applied,
            tokens_processed: total_tokens,
            avg_loss,
            observed_tok_s,
            compressed_delta_bytes: gzip_payload.len(),
            accepted,
        }))
    }

    /// Runs a lightweight coordinator-dispatched `taskType="verify_delta"` job (`broker-verify-v1`).
    async fn run_broker_verify_job(&mut self, md: &V17TaskMetadata) -> Result<()> {
        let t0 = Instant::now();
        let job_id = md
            .verify_job_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .context("verify_delta task missing verifyJobId")?;
        let delta_meta = md
            .delta
            .as_ref()
            .context("verify_delta task missing delta descriptor")?;
        let eval_spec = md
            .eval
            .as_ref()
            .context("verify_delta task missing eval descriptor")?;
        let spec = self.cfg.spec.clone();
        let seq_len = eval_spec
            .seq_len
            .or_else(|| md.model_config.as_ref().and_then(|mc| mc.max_seq_len))
            .unwrap_or(self.cfg.default_seq_len);
        let rev = md.resolved_hf_revision().unwrap_or("");
        println!(
            "[BROKER] Verifying sparse delta {job_id} ({} held-out windows{}, rev={})...",
            eval_spec.window_indices.len(),
            md.train_eval
                .as_ref()
                .map(|te| format!(" + {} train probe windows", te.window_indices.len()))
                .unwrap_or_default(),
            &rev[..rev.len().min(10)]
        );
        println!("[status] preparing");
        self.ctrl_status("Preparing");

        let result: Result<()> = async {
            // 1. Load base weights from HF cache (or inline fallback if configured).
            let (mut base_core, mut base_engram) = if md.has_external_weights() {
                let (m_url, m_sha) = md.resolved_model_file();
                let (e_url, e_sha) = md.resolved_engram_file();
                let m_size = md
                    .weights
                    .as_ref()
                    .and_then(|w| w.files.as_ref())
                    .and_then(|f| f.model.as_ref())
                    .and_then(|x| x.size);
                let e_size = md
                    .weights
                    .as_ref()
                    .and_then(|w| w.files.as_ref())
                    .and_then(|f| f.engram.as_ref())
                    .and_then(|x| x.size);
                let hf_repo = md.resolved_hf_repo();
                let hf_rev = md.resolved_hf_revision();
                let (model_path, _) = self
                    .resolve_weight_blob(
                        "model",
                        m_url,
                        hf_repo,
                        hf_rev,
                        m_sha,
                        m_size,
                        md.weights.as_ref(),
                    )
                    .await?;
                let engram_path = if md.engram_params != Some(0)
                    && spec.engram.is_some()
                    && (e_url.is_some() || hf_repo.is_some())
                {
                    let (ep, _) = self
                        .resolve_weight_blob(
                            "engram",
                            e_url,
                            hf_repo,
                            hf_rev,
                            e_sha,
                            e_size,
                            md.weights.as_ref(),
                        )
                        .await?;
                    Some(ep)
                } else {
                    None
                };
                load_v17_flat_blobs(&spec, &model_path, engram_path.as_deref())?
            } else {
                let (c, e, _) = self.fetch_inline_weights(&spec).await?;
                (c, e)
            };

            if self.is_stopped() {
                bail!("stop requested during broker verify");
            }

            // 2. Download anonymized BVD1 sparse delta & verify SHA-256.
            let delta_url = if delta_meta.url.starts_with("http://")
                || delta_meta.url.starts_with("https://")
            {
                delta_meta.url.clone()
            } else {
                format!("{}{}", self.base_url(), delta_meta.url)
            };
            let resp = self
                .http
                .get(&delta_url)
                .headers(self.base_headers())
                .timeout(Duration::from_secs(120))
                .send()
                .await
                .with_context(|| format!("GET {delta_url}"))?;
            if !resp.status().is_success() {
                let code = resp.status();
                let detail = resp.text().await.unwrap_or_default();
                bail!("GET {delta_url} failed (HTTP {code}): {detail}");
            }
            let raw_bvd1 = resp.bytes().await?;
            if delta_meta.total_bytes > 0 && raw_bvd1.len() != delta_meta.total_bytes {
                bail!(
                    "truncated BVD1 delta: got {} bytes, expected {}",
                    raw_bvd1.len(),
                    delta_meta.total_bytes
                );
            }
            let delta_sha = hex::encode(Sha256::digest(&raw_bvd1));
            if !delta_meta.sha256.is_empty() && !delta_sha.eq_ignore_ascii_case(&delta_meta.sha256)
            {
                bail!(
                    "BVD1 SHA-256 mismatch: {} != {}",
                    &delta_sha[..delta_sha.len().min(12)],
                    &delta_meta.sha256[..delta_meta.sha256.len().min(12)]
                );
            }
            let decoded = decode_bvd1_payload(&raw_bvd1)?;
            drop(raw_bvd1);

            // 3. Fetch exact deterministic held-out & optional train-shard probe windows.
            let default_tb = if spec.vocab_size <= 65_536 { 2 } else { 4 };
            let eval_tps = eval_spec.tokens_per_sample.unwrap_or(seq_len + 1);
            let eval_ds = V17DatasetConfig {
                repo_id: eval_spec.repo_id.clone(),
                chunk_idx: Some(eval_spec.chunk_idx),
                chunk_url: eval_spec.chunk_url.clone(),
                sub_chunk_size: eval_spec.sub_chunk_size,
                tokens_per_sample: Some(eval_tps),
                token_bytes: eval_spec.token_bytes,
                ..Default::default()
            };
            let eval_slot = eval_spec.slice_slot.unwrap_or(eval_spec.seed);
            let (eval_toks, _) = self
                .fetch_token_slice(
                    &eval_ds,
                    eval_slot,
                    false,
                    eval_tps,
                    eval_spec.window_indices.len().max(1),
                    1,
                    default_tb,
                )
                .await?;
            let eval_n_win = eval_toks.len() / eval_tps;
            if eval_n_win == 0 {
                bail!("empty held-out eval slice for chunk {}", eval_spec.chunk_idx);
            }
            let eval_windows: Vec<Vec<i64>> = eval_spec
                .window_indices
                .iter()
                .map(|&raw_idx| {
                    let k = raw_idx % eval_n_win;
                    eval_toks[k * eval_tps..(k + 1) * eval_tps].to_vec()
                })
                .collect();

            let train_windows: Option<Vec<Vec<i64>>> = if let Some(te) = md.train_eval.as_ref() {
                if te.window_indices.is_empty() {
                    None
                } else {
                    let t_tps = te.tokens_per_sample.unwrap_or(seq_len + 1);
                    let t_ds = V17DatasetConfig {
                        repo_id: te.repo_id.clone(),
                        chunk_idx: Some(te.chunk_idx),
                        chunk_url: te.chunk_url.clone(),
                        sub_chunk_size: te.sub_chunk_size,
                        tokens_per_sample: Some(t_tps),
                        token_bytes: te.token_bytes,
                        ..Default::default()
                    };
                    let train_slot = te.slice_slot.unwrap_or(te.slot);
                    let (t_toks, _) = self
                        .fetch_token_slice(
                            &t_ds,
                            train_slot,
                            te.cohort_mode,
                            t_tps,
                            te.steps.max(1),
                            te.batch_size.max(1),
                            default_tb,
                        )
                        .await?;
                    let t_n_win = t_toks.len() / t_tps;
                    if t_n_win == 0 {
                        None
                    } else {
                        let mut order = CohortWindowOrder::new(train_slot, t_n_win);
                        let wins: Vec<Vec<i64>> = te
                            .window_indices
                            .iter()
                            .map(|&pos| {
                                let w = if te.cohort_mode {
                                    order.windows_at(pos, 1)[0]
                                } else {
                                    pos % t_n_win
                                };
                                t_toks[w * t_tps..(w + 1) * t_tps].to_vec()
                            })
                            .collect();
                        Some(wins)
                    }
                }
            } else {
                None
            };

            // 4. Initialize or reload BurnComputeEngine with base weights.
            if let Some(eng) = self.engine.as_mut() {
                let mut combined = base_core.clone();
                if let Some(eg) = &base_engram {
                    combined.insert("engram.table.weight".into(), eg.clone());
                }
                eng.reload_weights(&combined)?;
            } else {
                let eng = BurnComputeEngine::from_host_weights(
                    spec.clone(),
                    base_core.clone(),
                    base_engram.clone(),
                    self.cfg.device,
                    PrecisionMode::Auto,
                    self.cfg.vram_limit_bytes,
                    self.cfg.requested_batch.max(1),
                    seq_len,
                )?;
                eng.self_check()?;
                self.engine = Some(eng);
            }

            let prec_label = {
                let eng = self.engine.as_ref().expect("engine initialized");
                match eng.capabilities().active_precision {
                    PrecisionMode::F32 => "fp32",
                    PrecisionMode::F16 => "fp16",
                    PrecisionMode::Bf16 | PrecisionMode::Auto => "bf16",
                }
            };
            let backend_label = self.backend_header_tag().to_owned();
            let cache_key = format!(
                "{}|{}|{}|{}|{:?}|{}|{}",
                rev,
                eval_spec.chunk_idx,
                eval_slot,
                eval_spec.seed,
                eval_spec.window_indices,
                backend_label,
                prec_label
            );

            // 5. Evaluate base losses (with per-revision cache for held-out windows).
            let base_losses: Vec<f32> = if let Some((_, cached)) = self
                .broker_base_loss_cache
                .iter()
                .find(|(k, _)| k == &cache_key)
            {
                cached.clone()
            } else {
                let eng = self.engine.as_mut().expect("engine initialized");
                let mut out = Vec::with_capacity(eval_windows.len());
                for win in &eval_windows {
                    let loss = eng.eval_loss_only(win, 1, seq_len)?;
                    if !loss.is_finite() {
                        bail!("non-finite base eval loss ({loss})");
                    }
                    out.push(loss);
                }
                self.broker_base_loss_cache.push((cache_key, out.clone()));
                if self.broker_base_loss_cache.len() > BROKER_BASE_LOSS_CACHE_MAX {
                    self.broker_base_loss_cache.remove(0);
                }
                out
            };

            let train_base_losses: Option<Vec<f32>> = if let Some(tws) = &train_windows {
                let eng = self.engine.as_mut().expect("engine initialized");
                let mut out = Vec::with_capacity(tws.len());
                for win in tws {
                    let loss = eng.eval_loss_only(win, 1, seq_len)?;
                    if !loss.is_finite() {
                        bail!("non-finite train base eval loss ({loss})");
                    }
                    out.push(loss);
                }
                Some(out)
            } else {
                None
            };

            // 6. Apply decoded sparse delta in-place and reload candidate weights.
            apply_bvd1_to_weight_maps(&spec, &mut base_core, base_engram.as_mut(), &decoded)?;
            {
                let eng = self.engine.as_mut().expect("engine initialized");
                let mut combined = base_core;
                if let Some(eg) = base_engram {
                    combined.insert("engram.table.weight".into(), eg);
                }
                eng.reload_weights(&combined)?;
            }

            // 7. Evaluate candidate losses on exact same held-out & train probe windows.
            let cand_losses: Vec<f32> = {
                let eng = self.engine.as_mut().expect("engine initialized");
                let mut out = Vec::with_capacity(eval_windows.len());
                for win in &eval_windows {
                    let loss = eng.eval_loss_only(win, 1, seq_len)?;
                    if !loss.is_finite() {
                        bail!("non-finite candidate eval loss ({loss})");
                    }
                    out.push(loss);
                }
                out
            };
            let train_cand_losses: Option<Vec<f32>> = if let Some(tws) = &train_windows {
                let eng = self.engine.as_mut().expect("engine initialized");
                let mut out = Vec::with_capacity(tws.len());
                for win in tws {
                    let loss = eng.eval_loss_only(win, 1, seq_len)?;
                    if !loss.is_finite() {
                        bail!("non-finite train candidate eval loss ({loss})");
                    }
                    out.push(loss);
                }
                Some(out)
            } else {
                None
            };

            let eval_s = t0.elapsed().as_secs_f64();
            let mut body = serde_json::json!({
                "verifyJobId": job_id,
                "deltaSha256": delta_sha,
                "baseLosses": base_losses,
                "candLosses": cand_losses,
                "evalSeconds": eval_s,
                "backend": backend_label,
                "precision": prec_label,
                "engine": ENGINE_HEADER_VALUE,
            });
            if let (Some(tb), Some(tc)) = (&train_base_losses, &train_cand_losses) {
                body["trainBaseLosses"] = serde_json::json!(tb);
                body["trainCandLosses"] = serde_json::json!(tc);
            }

            let submit_url = format!("{}/fl/verify/submit", self.base_url());
            let resp = self
                .http
                .post(&submit_url)
                .headers(self.base_headers())
                .json(&body)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .with_context(|| format!("POST {submit_url}"))?;
            let status = resp.status();
            let resp_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("POST /fl/verify/submit HTTP {status}: {resp_text}");
            }
            let d_ho: f64 = cand_losses
                .iter()
                .zip(base_losses.iter())
                .map(|(&c, &b)| f64::from(c - b))
                .sum::<f64>()
                / (base_losses.len().max(1) as f64);
            let verdict = serde_json::from_str::<serde_json::Value>(&resp_text)
                .ok()
                .and_then(|v| v.get("outcome").and_then(|x| x.as_str()).map(str::to_owned))
                .unwrap_or_else(|| "ok".to_owned());
            println!(
                "[BROKER] Verified {job_id} in {eval_s:.1}s (dLoss={d_ho:+.5}, verdict={verdict})"
            );
            self.ctrl_log(&format!(
                "[BROKER] Verified {job_id} in {eval_s:.1}s (dLoss={d_ho:+.5}, verdict={verdict})"
            ));
            println!("[status] waiting");
            Ok(())
        }
        .await;

        if result.is_err() {
            self.release_broker_verify_job(job_id).await;
            println!("[status] waiting");
        }
        result
    }

    async fn release_broker_verify_job(&self, job_id: &str) {
        let url = format!("{}/fl/verify/release", self.base_url());
        let _ = self
            .http
            .post(&url)
            .headers(self.base_headers())
            .json(&serde_json::json!({ "verifyJobId": job_id }))
            .timeout(Duration::from_secs(10))
            .send()
            .await;
    }

    pub async fn run_loop(&mut self) -> Result<()> {
        prune_hf_weight_cache(&self.cfg.state_dir, &[]);
        let mut completed = 0usize;
        let mut consecutive_failures = 0usize;
        loop {
            if self.is_stopped() {
                break;
            }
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
                    for _ in 0..delay {
                        if self.is_stopped() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
                Ok(None) => {
                    if self.last_was_broker_verify {
                        self.last_was_broker_verify = false;
                        continue;
                    }
                    for _ in 0..5 {
                        if self.is_stopped() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
                Err(e) => {
                    if self.is_stopped() {
                        break;
                    }
                    if e.downcast_ref::<V17AuthExpired>().is_some() {
                        println!("[status] idle");
                        self.ctrl_status("Idle");
                        return Err(e);
                    }
                    consecutive_failures += 1;
                    println!(
                        "Round failed ({consecutive_failures} in a row). Retrying in 5s... ({e})"
                    );
                    self.ctrl_log(&format!("Round failed: {e}"));
                    if self.cfg.max_rounds > 0 && consecutive_failures >= 3 {
                        return Err(e);
                    }
                    for _ in 0..5 {
                        if self.is_stopped() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
            }
        }
        println!("[status] idle");
        self.ctrl_status("Idle");
        Ok(())
    }
}

// ============================================================================
// Persistence & Helpers
// ============================================================================

fn emit_task_end(task_id: &str, result: &str, detail: &str) {
    let truncated: String = detail.chars().take(160).collect();
    if let Ok(json) = serde_json::to_string(&serde_json::json!({
        "taskId": task_id,
        "result": result,
        "detail": truncated,
    })) {
        println!("[task_end] {json}");
    }
}

fn broker_verify_client_enabled() -> bool {
    match std::env::var("CROWDGPT_BROKER_VERIFY_CLIENT") {
        Ok(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    }
}

#[derive(Debug, Clone)]
enum DecodedBvd1Base {
    Sparse {
        indices: Vec<u32>,
        values: Vec<f32>,
    },
    Dense(Vec<f32>),
}

#[derive(Debug, Clone)]
struct DecodedBvd1 {
    model_size: usize,
    base: DecodedBvd1Base,
    engram_dim: usize,
    engram_rows: Vec<u32>,
    engram_values: Vec<f32>,
}

fn decode_bvd1_payload(raw: &[u8]) -> Result<DecodedBvd1> {
    if raw.len() < 8 || &raw[0..4] != BVD1_MAGIC {
        bail!("invalid BVD1 magic or truncated header");
    }
    let hdr_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if hdr_len == 0 || 8 + hdr_len > raw.len() {
        bail!("invalid BVD1 header length {hdr_len}");
    }
    let hdr: serde_json::Value =
        serde_json::from_slice(&raw[8..8 + hdr_len]).context("parse BVD1 header JSON")?;
    let model_size = hdr
        .get("modelSize")
        .and_then(|v| v.as_u64())
        .context("BVD1 header missing modelSize")? as usize;
    let base_bytes = hdr
        .get("baseBytes")
        .and_then(|v| v.as_u64())
        .context("BVD1 header missing baseBytes")? as usize;
    let engram_dim = hdr
        .get("engramDim")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let base_codec = hdr
        .get("baseCodec")
        .and_then(|v| v.as_str())
        .unwrap_or("sparse");

    let base_off = 8 + hdr_len;
    let tail_off = base_off + base_bytes;
    if tail_off > raw.len() {
        bail!("truncated BVD1 base block: {} < {tail_off}", raw.len());
    }
    let base_raw = &raw[base_off..tail_off];
    let base = if base_raw.len() >= 4 && &base_raw[0..4] == SPK3_MAGIC {
        if model_size != SPK3_MODEL_PARAMS {
            bail!("SPK3 model_size mismatch: {model_size} != {SPK3_MODEL_PARAMS}");
        }
        let (indices, values) = decode_spk3_flat(base_raw)?;
        DecodedBvd1Base::Sparse { indices, values }
    } else if base_raw.len() >= 4 && &base_raw[0..4] == SPK2_MAGIC {
        let dec = decode_spk2(base_raw, model_size)?;
        DecodedBvd1Base::Sparse {
            indices: dec.indices,
            values: dec.values,
        }
    } else if base_raw.len() >= 4 && &base_raw[0..4] == SPK1_MAGIC {
        let (indices, values) = decode_spk1(base_raw, model_size)?;
        DecodedBvd1Base::Sparse { indices, values }
    } else if base_codec == "dense" && base_raw.len() == model_size * 2 {
        let vals: Vec<f32> = base_raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        DecodedBvd1Base::Dense(vals)
    } else {
        bail!("unsupported BVD1 base block (codec={base_codec})");
    };

    let (engram_rows, engram_values) = decode_engram_bf16_tail(&raw[tail_off..], engram_dim)?;
    Ok(DecodedBvd1 {
        model_size,
        base,
        engram_dim,
        engram_rows,
        engram_values,
    })
}

fn apply_bvd1_to_weight_maps(
    spec: &ModelSpec,
    core: &mut BTreeMap<String, Vec<f32>>,
    mut engram: Option<&mut Vec<f32>>,
    dec: &DecodedBvd1,
) -> Result<usize> {
    let layout = parameter_layout(spec);
    let total_params: usize = layout.iter().map(|(_, n, _)| *n).sum();
    if total_params != dec.model_size {
        bail!(
            "BVD1 model_size {} does not match spec core params {total_params}",
            dec.model_size
        );
    }
    let mut touched = 0usize;
    match &dec.base {
        DecodedBvd1Base::Dense(vals) => {
            let mut off = 0usize;
            for (name, numel, _) in &layout {
                let dst = core
                    .get_mut(name)
                    .with_context(|| format!("missing weight '{name}' in base map"))?;
                for (d, &v) in dst.iter_mut().zip(vals[off..off + numel].iter()) {
                    *d += v;
                }
                off += *numel;
                touched += *numel;
            }
        }
        DecodedBvd1Base::Sparse { indices, values } => {
            let mut off = 0usize;
            for (name, numel, _) in &layout {
                let end = off + *numel;
                let lo = indices.partition_point(|&i| (i as usize) < off);
                let hi = indices.partition_point(|&i| (i as usize) < end);
                if hi > lo {
                    let dst = core
                        .get_mut(name)
                        .with_context(|| format!("missing weight '{name}' in base map"))?;
                    for k in lo..hi {
                        let local = (indices[k] as usize) - off;
                        dst[local] += values[k];
                    }
                    touched += hi - lo;
                }
                off = end;
            }
        }
    }

    if let (Some(eg), true) = (engram.as_deref_mut(), !dec.engram_rows.is_empty()) {
        let dim = dec.engram_dim;
        if dim > 0 && eg.len() % dim == 0 {
            let n_buckets = eg.len() / dim;
            for (r_idx, &row_u32) in dec.engram_rows.iter().enumerate() {
                let row = row_u32 as usize;
                if row < n_buckets {
                    let dst_off = row * dim;
                    let src_off = r_idx * dim;
                    for j in 0..dim {
                        eg[dst_off + j] += dec.engram_values[src_off + j];
                    }
                }
            }
        }
    }
    Ok(touched)
}

fn solo_ef_path(state_dir: &Path, device_tag: Option<&str>) -> PathBuf {
    match device_tag {
        Some(tag) if !tag.is_empty() => {
            let clean: String = tag
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            if !clean.is_empty() {
                return state_dir.join(format!("solo_ef_residual_{clean}.f16"));
            }
            state_dir.join("solo_ef_residual.f16")
        }
        _ => state_dir.join("solo_ef_residual.f16"),
    }
}

fn load_solo_ef_residual(state_dir: &Path, device_tag: Option<&str>) -> Option<Vec<f16>> {
    let bytes = std::fs::read(solo_ef_path(state_dir, device_tag)).ok()?;
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    let out: Vec<f16> = bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect();
    Some(out)
}

fn save_solo_ef_residual(state_dir: &Path, device_tag: Option<&str>, buf: &[f16]) -> Result<()> {
    let mut raw = Vec::with_capacity(buf.len() * 2);
    for &v in buf {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let dst = solo_ef_path(state_dir, device_tag);
    let tmp = dst.with_extension(format!("f16.{}.tmp", std::process::id()));
    std::fs::write(&tmp, &raw)?;
    std::fs::rename(&tmp, &dst)?;
    Ok(())
}

fn infer_initial_gpu_name(choice: BackendChoice) -> String {
    if matches!(choice, BackendChoice::Cpu) {
        return "CPU (Burn Flex)".to_owned();
    }
    let idx = match choice {
        BackendChoice::Cuda(i) | BackendChoice::Rocm(i) | BackendChoice::Vulkan(i) => i,
        BackendChoice::Metal | BackendChoice::Auto | BackendChoice::Cpu => 0,
    };
    let devs = cg_model_burn::backend::list_physical_devices();
    if let Some(name) = devs
        .get(idx)
        .or_else(|| devs.first())
        .and_then(|v| v.get("name"))
        .and_then(|v| v.as_str())
    {
        return name.to_owned();
    }
    format!("{choice:?}")
}

/// Selects the scalar step loss reported to the coordinator and dashboard.
///
/// Matches the PyTorch Crowd-v1.7 client (`loss_summary.NextTokenCE`), which reports pure
/// unscaled next-token cross-entropy rather than the training objective (`CE + 0.2 * MTP + z_loss`).
fn select_reported_step_loss(rep: &cg_engine::MicroStepReport) -> f32 {
    if rep.next_token_ce.is_finite() && (rep.next_token_ce > 0.0 || rep.total_loss <= 0.0) {
        rep.next_token_ce
    } else {
        rep.total_loss
    }
}

fn should_use_spk3(
    requested_control_codec: Option<&str>,
    total_core: usize,
    sparse_frac: f32,
) -> bool {
    let want = requested_control_codec
        .map(str::trim)
        .filter(|s| !s.is_empty());
    want == Some(SPK3_WIRE_TAG)
        && total_core == SPK3_MODEL_PARAMS
        && (sparse_frac - 0.0625).abs() < 1e-6
}

fn resolve_round_precision(cohort_mode: bool, target_autocast: Option<&str>) -> PrecisionMode {
    if cohort_mode {
        if let Some(raw) = target_autocast {
            match raw.trim().to_ascii_lowercase().as_str() {
                "fp32" | "float32" | "f32" => return PrecisionMode::F32,
                // Reduced-precision cohorts advertise `bf16` on the coordinator wire; map to
                // `Auto` so CUDA sm_80+/ROCm pick native BF16 while Vulkan/Metal pick F16
                // (verified 0.9716 SPK3 cosine vs PyTorch BF16 FLA at T=4096) without failing.
                "bf16" | "bfloat16" => return PrecisionMode::Auto,
                "fp16" | "float16" | "f16" => return PrecisionMode::F16,
                _ => {}
            }
        }
    }
    if let Ok(raw) = std::env::var("CROWDGPT_DTYPE") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "float32" | "f32" => return PrecisionMode::F32,
            "bf16" | "bfloat16" => return PrecisionMode::Bf16,
            "fp16" | "float16" | "f16" => return PrecisionMode::F16,
            _ => {}
        }
    }
    PrecisionMode::Auto
}

fn async_peer_enabled() -> bool {
    std::env::var("CROWDGPT_ASYNC_PEER")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn checkpoint_diff_enabled() -> bool {
    std::env::var("CROWDGPT_CHECKPOINT_DIFF")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Parses an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ` or `+00:00`) to Unix epoch ms.
fn parse_iso8601_utc_ms(raw: &str) -> Option<f64> {
    let s = raw.trim();
    let core = s
        .strip_suffix('Z')
        .or_else(|| s.strip_suffix('z'))
        .or_else(|| s.strip_suffix("+00:00"))?;
    let (date, time) = core.split_once('T').or_else(|| core.split_once('t'))?;
    let mut d_it = date.split('-');
    let year: i64 = d_it.next()?.parse().ok()?;
    let month: u32 = d_it.next()?.parse().ok()?;
    let day: u32 = d_it.next()?.parse().ok()?;
    if d_it.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let time_no_frac = time.split('.').next()?;
    let mut t_it = time_no_frac.split(':');
    let hour: i64 = t_it.next()?.parse().ok()?;
    let min: i64 = t_it.next()?.parse().ok()?;
    let sec: i64 = t_it.next()?.parse().ok()?;
    if t_it.next().is_some() || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    // Howard Hinnant's exact civil-from-days inverse (days since 1970-01-01).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m_adj = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * m_adj + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    let secs = days * 86_400 + hour * 3_600 + min * 60 + sec;
    Some((secs as f64) * 1000.0)
}

/// Exact port of `crowdgpt/client/training/projection.py::_emb_shared_beta`.
pub fn emb_shared_beta(created_ms: Option<f64>, override_beta: Option<f64>) -> f64 {
    let env_beta = std::env::var("CROWDGPT_EMB_SHARED").ok();
    let mut beta = env_beta
        .as_deref()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(DEFAULT_EMB_SHARED);
    if env_beta.as_deref().is_none_or(|s| s.trim().is_empty()) {
        if let Some(ov) = override_beta.filter(|v| v.is_finite()) {
            beta = ov.clamp(0.0, 1.0);
        }
    }
    if beta >= 1.0 {
        return 1.0;
    }
    let cutoff_ms = std::env::var("CROWDGPT_EMB_SHARED_AT")
        .ok()
        .and_then(|s| parse_iso8601_utc_ms(&s))
        .unwrap_or(DEFAULT_EMB_SHARED_AT_MS);
    match created_ms {
        Some(ts) if ts.is_finite() && ts >= cutoff_ms => beta,
        _ => 1.0,
    }
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn find_cached_blob(
    blobs_dir: &Path,
    role: &str,
    clean_sha: &str,
    expected_size: Option<u64>,
) -> Option<PathBuf> {
    let prefix = format!("{role}__{clean_sha}__");
    let entries = std::fs::read_dir(blobs_dir).ok()?;
    for ent in entries.flatten() {
        let name_os = ent.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if name.starts_with(&prefix) && name.ends_with(".safetensors") {
            let p = ent.path();
            if let Some(sz) = expected_size {
                if std::fs::metadata(&p).ok().map(|m| m.len()) != Some(sz) {
                    continue;
                }
            }
            touch_mtime(&p);
            return Some(p);
        }
    }
    None
}

fn validate_checkpoint_diff_row<'a>(
    diff: &'a V17CheckpointDiff,
    role: &str,
    revision: &str,
    repo: &str,
    target_hash: &str,
    size: u64,
    step: Option<u64>,
) -> Result<&'a V17CheckpointDiffFile> {
    if diff.codec != CHECKPOINT_DIFF_CODEC
        || !matches!(role, "model" | "engram")
        || !repo.contains('/')
        || !is_lower_hex(revision, 40)
        || !is_lower_hex(&diff.base_revision, 40)
        || diff.base_revision == revision
        || step != Some(diff.step)
        || diff.base_step >= diff.step
    {
        bail!("invalid checkpoint diff metadata");
    }
    let Some(row) = diff.files.get(role) else {
        bail!("checkpoint diff missing role '{role}'");
    };
    if row.target_sha256 != target_hash
        || !is_lower_hex(&row.target_sha256, 64)
        || !is_lower_hex(&row.base_sha256, 64)
        || !is_lower_hex(&row.patch_sha256, 64)
        || row.base_sha256 == target_hash
        || size == 0
        || size > CHECKPOINT_DIFF_MAX_BYTES
        || row.size != size
        || row.patch_size == 0
        || row.patch_size.saturating_mul(10) > size.saturating_mul(9)
    {
        bail!("incompatible checkpoint diff row for '{role}'");
    }
    Ok(row)
}

/// Exact bounded streaming port of `crowdgpt/client/transfer/checkpoint_diff.py::reconstruct`.
fn reconstruct_checkpoint_diff(
    base_path: &Path,
    patch_bytes: &[u8],
    dest_path: &Path,
    row: &V17CheckpointDiffFile,
) -> Result<()> {
    let size = row.size as usize;
    if std::fs::metadata(base_path)?.len() != row.size
        || (patch_bytes.len() as u64) != row.patch_size
    {
        bail!("checkpoint diff size mismatch");
    }
    let mut base_file = std::fs::File::open(base_path)?;
    let tmp_path = dest_path.with_extension(format!("rebuild.{}.tmp", std::process::id()));
    let mut out_file = std::fs::File::create(&tmp_path)?;

    let mut old_hasher = Sha256::new();
    let mut new_hasher = Sha256::new();
    let mut delta_hasher = Sha256::new();

    let mut patch_off = 0usize;
    let mut offset = 0usize;
    let mut before_buf = vec![0u8; CHECKPOINT_DIFF_BLOCK];
    let mut diff_buf = Vec::with_capacity(CHECKPOINT_DIFF_BLOCK);

    let res = (|| -> Result<()> {
        while offset < size {
            let n = CHECKPOINT_DIFF_BLOCK.min(size - offset);
            base_file.read_exact(&mut before_buf[..n])?;
            if patch_off + 4 > patch_bytes.len() {
                bail!("truncated checkpoint patch frame header");
            }
            let hdr = &patch_bytes[patch_off..patch_off + 4];
            let frame_len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
            patch_off += 4;
            if frame_len == 0
                || frame_len > CHECKPOINT_DIFF_BLOCK + 1024
                || patch_off + frame_len > patch_bytes.len()
            {
                bail!("invalid checkpoint patch frame length {frame_len}");
            }
            let frame = &patch_bytes[patch_off..patch_off + frame_len];
            patch_off += frame_len;

            diff_buf.clear();
            let mut dec = ZlibDecoder::new(frame);
            dec.read_to_end(&mut diff_buf)?;
            if diff_buf.len() != n {
                bail!(
                    "checkpoint patch block length mismatch: got {}, expected {n}",
                    diff_buf.len()
                );
            }
            old_hasher.update(&before_buf[..n]);
            delta_hasher.update(hdr);
            delta_hasher.update(frame);
            for i in 0..n {
                before_buf[i] ^= diff_buf[i];
            }
            new_hasher.update(&before_buf[..n]);
            out_file.write_all(&before_buf[..n])?;
            offset += n;
        }
        let mut extra = [0u8; 1];
        if base_file.read(&mut extra)? != 0 || patch_off != patch_bytes.len() {
            bail!("trailing bytes in checkpoint diff inputs");
        }
        out_file.flush()?;
        let old_hex = hex::encode(old_hasher.finalize());
        let new_hex = hex::encode(new_hasher.finalize());
        let delta_hex = hex::encode(delta_hasher.finalize());
        if old_hex != row.base_sha256
            || new_hex != row.target_sha256
            || delta_hex != row.patch_sha256
        {
            bail!("checkpoint diff SHA-256 verification failed");
        }
        Ok(())
    })();

    drop(out_file);
    if let Err(err) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    atomic_install_blob(&tmp_path, dest_path)?;
    touch_mtime(dest_path);
    Ok(())
}

fn touch_mtime(path: &Path) {
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

fn atomic_install_blob(tmp_path: &Path, dest_path: &Path) -> Result<()> {
    match std::fs::rename(tmp_path, dest_path) {
        Ok(()) => Ok(()),
        Err(err) => {
            // Another concurrent GPU process may have finished installing the exact same
            // content-addressed blob first (Windows rename fails with AlreadyExists).
            if dest_path.is_file() {
                let _ = std::fs::remove_file(tmp_path);
                Ok(())
            } else {
                let _ = std::fs::remove_file(tmp_path);
                Err(err.into())
            }
        }
    }
}

/// Records the active checkpoint-diff anchor sidecar (`<role>.anchor`) in the exact two-line
/// format used by upstream `crowdgpt/client/transfer/{weights,hf_cache}.py` so PyTorch and
/// CrowdGPT v2 can share `checkpoints/hf_weights/blobs/` seamlessly.
fn record_role_anchor(blobs_dir: &Path, role: &str, target_path: &Path, base_path: &Path) {
    let (Some(target_name), Some(base_name)) = (
        target_path.file_name().and_then(|s| s.to_str()),
        base_path.file_name().and_then(|s| s.to_str()),
    ) else {
        return;
    };
    let anchor_path = blobs_dir.join(format!("{role}.anchor"));
    let tmp = blobs_dir.join(format!(".{role}.anchor.{}.tmp", std::process::id()));
    let body = format!("{target_name}\n{base_name}\n");
    if std::fs::write(&tmp, body.as_bytes()).is_ok() {
        let _ = std::fs::rename(&tmp, &anchor_path).or_else(|_| {
            // On Windows, rename fails if destination already exists.
            let _ = std::fs::remove_file(&anchor_path);
            std::fs::rename(&tmp, &anchor_path)
        });
        let _ = std::fs::remove_file(&tmp);
    }
}

fn read_role_anchor(blobs_dir: &Path, role: &str) -> Option<(String, String)> {
    let raw = std::fs::read_to_string(blobs_dir.join(format!("{role}.anchor"))).ok()?;
    let mut lines = raw.lines().map(str::trim).filter(|l| !l.is_empty());
    let target = lines.next()?.to_owned();
    let anchor = lines.next()?.to_owned();
    Some((target, anchor))
}

/// Prunes old content-addressed Hugging Face weight blobs under `<state_dir>/hf_weights/blobs/`
/// matching upstream `crowdgpt/client/transfer/hf_cache.py`:
/// - removes legacy per-revision folders under `hf_weights/`
/// - keeps the newest `CROWDGPT_HF_CACHE_KEEP` (default 1) blob(s) per role plus any active
///   `keep_paths` and any active `<role>.anchor` base whose target is current
/// - enforces the global size cap `CROWDGPT_HF_CACHE_MAX_GB` (default 6.0 GiB) by evicting
///   oldest non-active blobs first
/// - removes orphaned `*.tmp` / `*.part` files older than 1 hour (multi-GPU safe)
fn prune_hf_weight_cache(state_dir: &Path, keep_paths: &[&Path]) {
    let max_keep = std::env::var("CROWDGPT_HF_CACHE_KEEP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_MAX_CACHED_REVISIONS);
    let max_bytes = std::env::var("CROWDGPT_HF_CACHE_MAX_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.5)
        .map(|gb| (gb * (1024.0 * 1024.0 * 1024.0)) as u64)
        .unwrap_or(DEFAULT_MAX_HF_CACHE_BYTES);
    let _ = prune_hf_weight_cache_with_limits(
        state_dir,
        keep_paths,
        max_keep,
        max_bytes,
        Duration::from_secs(STALE_TMP_AGE_SECS),
    );
}

fn prune_hf_weight_cache_with_limits(
    state_dir: &Path,
    keep_paths: &[&Path],
    max_keep_per_role: usize,
    max_total_bytes: u64,
    stale_tmp_age: Duration,
) -> (usize, u64) {
    let hf_root = state_dir.join("hf_weights");
    if !hf_root.is_dir() {
        return (0, 0);
    }

    let mut removed_files = 0usize;
    let mut freed_bytes = 0u64;

    // 1. Remove legacy per-revision folders (anything other than `blobs`)
    if let Ok(entries) = std::fs::read_dir(&hf_root) {
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_dir() && ent.file_name().to_str() != Some("blobs") {
                if std::fs::remove_dir_all(&p).is_ok() {
                    println!(
                        "[cache] removed legacy revision folder {}",
                        ent.file_name().to_string_lossy()
                    );
                }
            }
        }
    }

    let blobs_dir = hf_root.join("blobs");
    if !blobs_dir.is_dir() {
        return (removed_files, freed_bytes);
    }

    let keep_names: std::collections::HashSet<String> = keep_paths
        .iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
        .collect();
    let max_keep = max_keep_per_role.max(1);
    let now = std::time::SystemTime::now();

    // 2. Group *.safetensors blobs by role and collect stale *.tmp / *.part files
    let mut groups: BTreeMap<String, Vec<(std::time::SystemTime, u64, String, PathBuf)>> =
        BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir(&blobs_dir) {
        for ent in entries.flatten() {
            let name_os = ent.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let path = ent.path();
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let sz = meta.len();

            if name.ends_with(".safetensors") {
                let role = name.split("__").next().unwrap_or("blob").to_owned();
                groups
                    .entry(role)
                    .or_default()
                    .push((mtime, sz, name.to_owned(), path));
            } else if name.ends_with(".tmp") || name.ends_with(".part") {
                if now.duration_since(mtime).unwrap_or_default() >= stale_tmp_age
                    && std::fs::remove_file(&path).is_ok()
                {
                    removed_files += 1;
                    freed_bytes += sz;
                    println!("[cache] removed stale {name}");
                }
            }
        }
    }

    // 3. Per-role pruning: keep newest `max_keep`, active `keep_names`, and active `<role>.anchor`
    let mut survivors: Vec<(std::time::SystemTime, u64, String, PathBuf)> = Vec::new();
    for (role, mut files) in groups {
        files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.2.cmp(&a.2)));
        let anchor_pair = read_role_anchor(&blobs_dir, &role);
        let newest_name = files.first().map(|x| x.2.clone());

        for (idx, item) in files.into_iter().enumerate() {
            let keep_by_rank = idx < max_keep;
            let keep_by_active = keep_names.contains(&item.2);
            let keep_by_anchor = anchor_pair.as_ref().is_some_and(|(target, anchor)| {
                newest_name.as_deref() == Some(target.as_str()) && item.2 == *anchor
            });
            if keep_by_rank || keep_by_active || keep_by_anchor {
                survivors.push(item);
            } else if std::fs::remove_file(&item.3).is_ok() {
                removed_files += 1;
                freed_bytes += item.1;
                println!(
                    "[cache] pruned old {role} weights ({:.0} MB)",
                    (item.1 as f64) / (1024.0 * 1024.0)
                );
            } else {
                // Keep in survivor list if still present (e.g. locked on Windows by another GPU)
                if item.3.exists() {
                    survivors.push(item);
                }
            }
        }
    }

    // 4. Global size cap across all roles (oldest first, never deleting active `keep_names`)
    survivors.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let mut total_bytes: u64 = survivors.iter().map(|x| x.1).sum();
    for item in survivors {
        if total_bytes <= max_total_bytes {
            break;
        }
        if keep_names.contains(&item.2) {
            continue;
        }
        if std::fs::remove_file(&item.3).is_ok() {
            total_bytes = total_bytes.saturating_sub(item.1);
            removed_files += 1;
            freed_bytes += item.1;
            println!(
                "[cache] pruned {} for size cap ({:.0} MB)",
                item.2,
                (item.1 as f64) / (1024.0 * 1024.0)
            );
        }
    }

    (removed_files, freed_bytes)
}

/// Loads or creates the persistent machine ID in `<state_dir>/device_id.json`
/// (`{"id": "<16-hex>", "created": <unix_s>}`), matching `crowdgpt/client/core/device_id.py`
/// and `crowdgpt-rs` so switching engines keeps the same coordinator device identity.
///
/// Honors `CROWDGPT_DEVICE_ID` (when set to an 8..=32 char ID) without touching `device_id.json`,
/// allowing multi-GPU workers launched by `--gpu N` to share `<state_dir>` while presenting
/// distinct per-GPU `X-Client-Device` identities to the coordinator.
fn load_or_create_device_id(state_dir: &Path) -> Result<String> {
    let env_override = std::env::var("CROWDGPT_DEVICE_ID").ok();
    load_or_create_device_id_with_override(state_dir, env_override.as_deref())
}

fn load_or_create_device_id_with_override(
    state_dir: &Path,
    env_override: Option<&str>,
) -> Result<String> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if (8..=32).contains(&trimmed.len()) {
            return Ok(trimmed.to_owned());
        }
    }
    let json_path = state_dir.join("device_id.json");
    let read_json_id = |p: &Path| -> Option<String> {
        let raw = std::fs::read_to_string(p).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let id = val.get("id")?.as_str()?.trim();
        if (8..=32).contains(&id.len()) {
            Some(id.to_owned())
        } else {
            None
        }
    };
    if let Some(id) = read_json_id(&json_path) {
        return Ok(id);
    }

    // Legacy fallback: migrate `device_id.txt` if present from earlier standalone runs.
    let legacy_path = state_dir.join("device_id.txt");
    let initial_id = std::fs::read_to_string(&legacy_path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| (8..=32).contains(&s.len()))
        .unwrap_or_else(|| {
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let mixed = now_ns
                .wrapping_mul(6364136223846793005)
                .wrapping_add((std::process::id() as u64) << 32)
                ^ 0x9e37_79b9_7f4a_7c15;
            format!("{mixed:016x}")
        });

    let created = cg_proto::unix_now_secs() as f64;
    let payload = serde_json::json!({ "id": initial_id, "created": created }).to_string();
    for _ in 0..3 {
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&json_path)
        {
            Ok(mut f) => {
                let _ = f.write_all(payload.as_bytes());
                let _ = f.flush();
                let _ = f.sync_all();
                return Ok(initial_id);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                for _ in 0..20 {
                    if let Some(winner) = read_json_id(&json_path) {
                        return Ok(winner);
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                let _ = std::fs::remove_file(&json_path);
            }
            Err(_) => return Ok(initial_id),
        }
    }
    Ok(initial_id)
}

// ============================================================================
// Unit & Protocol E2E Tests
// ============================================================================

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
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    #[test]
    fn measured_layout_rejects_stale_incompatible_and_invalid_files() {
        let state = std::env::temp_dir().join(format!("cg_tune_mock_{}", std::process::id()));
        let client = V17CoordinatorClient::new(V17ClientConfig {
            server_url: "http://127.0.0.1".into(),
            device: BackendChoice::Cpu,
            layout: "max".into(),
            vram_limit_bytes: 32 << 30,
            max_rounds: 1,
            token: None,
            anon: true,
            state_dir: state.clone(),
            requested_batch: 2,
            default_seq_len: 4096,
            spec: ModelSpec::crowd_v1_7(),
            heartbeat_interval: Duration::ZERO,
            pause_cfg: ActivityPauseConfig::default(),
            stop_flag: None,
            control: None,
        }).unwrap();
        let file = state.join("cohort-layout.json");
        let valid = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"), "device": "Cpu",
            "gpu": client.detected_gpu_name, "budget": client.cfg.vram_limit_bytes,
            "seq": 4096, "model": client.cfg.spec.name, "batch": 2
        });
        std::fs::write(&file, valid.to_string()).unwrap();
        assert_eq!(client.measured_microbatch(4096), Some(2));
        assert_eq!(client.measured_microbatch(2048), None);
        for key in ["version", "device", "gpu", "budget", "model", "batch"] {
            let mut bad = valid.clone();
            bad[key] = serde_json::json!(3);
            std::fs::write(&file, bad.to_string()).unwrap();
            assert_eq!(client.measured_microbatch(4096), None, "{key}");
        }
        std::fs::write(&file, "{").unwrap();
        assert_eq!(client.measured_microbatch(4096), None);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(client.measured_microbatch(4096), None);
        std::fs::remove_dir_all(state).unwrap();
    }

    fn flexible_task() -> V17CrossCheckConfig {
        serde_json::from_value(serde_json::json!({
            "enabled": true, "targetSeed": 7, "targetLocalSteps": 48,
            "targetBatchSize": 2, "targetAccumSteps": 8, "flexibleMicrobatch": true
        })).unwrap()
    }

    #[test]
    fn flexible_layout_requires_an_explicit_seeded_assignment() {
        let strict: V17CrossCheckConfig = serde_json::from_value(serde_json::json!({
            "enabled": true, "targetSeed": 7, "targetLocalSteps": 48,
            "targetBatchSize": 2, "targetAccumSteps": 8
        })).unwrap();
        assert_eq!(strict.local_layout(4), None);
        for task in [
            V17CrossCheckConfig { enabled: false, ..flexible_task() },
            V17CrossCheckConfig { target_seed: None, ..flexible_task() },
            V17CrossCheckConfig { target_local_steps: None, ..flexible_task() },
            V17CrossCheckConfig { target_batch_size: None, ..flexible_task() },
            V17CrossCheckConfig { target_accum_steps: None, ..flexible_task() },
            V17CrossCheckConfig { target_accum_steps: Some(0), ..flexible_task() },
            V17CrossCheckConfig { target_local_steps: Some(usize::MAX), ..flexible_task() },
            V17CrossCheckConfig { target_accum_steps: Some(usize::MAX), ..flexible_task() },
        ] {
            assert_eq!(task.local_layout(4), None);
        }
        for batch in [0, 2, 3, 5, 16, usize::MAX] {
            assert_eq!(flexible_task().local_layout(batch), None);
        }
    }

    #[test]
    fn flexible_layout_preserves_windows_and_partial_optimizer_steps() {
        fn groups((steps, batch, accum): (usize, usize, usize)) -> Vec<Vec<usize>> {
            let mut reader = CohortWindowOrder::new(7, 13);
            let samples: Vec<_> = (0..steps)
                .flat_map(|i| reader.windows_at(i * batch, batch))
                .collect();
            samples.chunks(batch * accum).map(<[usize]>::to_vec).collect()
        }
        for batch in [1, 4, 8] {
            let layout = flexible_task().local_layout(batch).unwrap();
            assert_eq!(layout, (96 / batch, batch, 16 / batch));
            assert_eq!(groups(layout), groups((48, 2, 8)));
        }
        let mut partial = flexible_task();
        partial.target_local_steps = Some(18);
        assert_eq!(partial.local_layout(8), None);
        assert_eq!(groups(partial.local_layout(4).unwrap()), groups((18, 2, 8)));
        partial.target_accum_steps = Some(3);
        assert_eq!(partial.local_layout(4), None);
    }

    #[test]
    fn mt19937_matches_numpy_randomstate_bit_for_bit() {
        // Golden vectors verified directly against NumPy 2.5.5 `np.random.RandomState`:
        let p0 = mt19937::LegacyRandomState::from_seed_slice(&[0, 0]).permutation(10);
        assert_eq!(p0, vec![3, 7, 6, 4, 1, 0, 2, 8, 5, 9]);

        let p1 = mt19937::LegacyRandomState::from_seed_slice(&[12345, 0]).permutation(17);
        assert_eq!(&p1[..12], &[14, 11, 10, 2, 7, 0, 15, 8, 6, 5, 12, 13]);
        assert_eq!(&p1[p1.len() - 4..], &[3, 16, 4, 9]);

        let p2 = mt19937::LegacyRandomState::from_seed_slice(&[0xdead_beef, 3]).permutation(64);
        assert_eq!(&p2[..12], &[5, 63, 26, 51, 35, 4, 21, 43, 1, 50, 42, 0]);
        assert_eq!(&p2[p2.len() - 4..], &[49, 59, 60, 6]);

        let p3 = mt19937::LegacyRandomState::from_seed_slice(&[42, 1]).permutation(2557);
        assert_eq!(
            &p3[..12],
            &[290, 1615, 2286, 595, 709, 3, 816, 96, 947, 1078, 746, 1351]
        );
        assert_eq!(&p3[p3.len() - 4..], &[2367, 2493, 2315, 1087]);

        assert_eq!(
            mt19937::LegacyRandomState::from_u32(0).randint(100, 4),
            vec![44, 47, 64, 67]
        );
        assert_eq!(
            mt19937::LegacyRandomState::from_u32(42).randint(2557, 4),
            vec![860, 1294, 1130, 1095]
        );
        assert_eq!(
            mt19937::LegacyRandomState::from_u32(123456).randint(512, 8),
            vec![65, 234, 498, 49, 56, 171, 239, 43]
        );
    }

    #[test]
    fn cohort_slice_bytes_matches_upstream_formula() {
        const MIB: usize = 1024 * 1024;
        // 566 steps * bs=2 * tps=2049 * 2 bytes = 4.64 MiB -> clamped up to server sub_size 10 MiB
        assert_eq!(
            cohort_slice_bytes(10 * MIB, 256 * MIB, 2049, 566, 2, 2),
            10 * MIB
        );
        // Large task exceeding 10 MiB grows to ceil(MiB), capped at 64 MiB
        assert_eq!(
            cohort_slice_bytes(10 * MIB, 256 * MIB, 2049, 3000, 2, 2),
            24 * MIB
        );
        assert_eq!(
            cohort_slice_bytes(10 * MIB, 256 * MIB, 2049, 20000, 2, 2),
            64 * MIB
        );
        // Never exceeds chunk size
        assert_eq!(
            cohort_slice_bytes(10 * MIB, 4 * MIB, 2049, 566, 2, 2),
            4 * MIB
        );
    }

    #[test]
    fn solo_ef_residual_persists_atomically_across_restarts() {
        let tmp = std::env::temp_dir().join(format!("cg_solo_ef_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let data = vec![
            f16::from_f32(0.125),
            f16::from_f32(-0.5),
            f16::from_f32(3.25),
            f16::from_f32(0.0),
        ];
        save_solo_ef_residual(&tmp, None, &data).unwrap();
        let loaded = load_solo_ef_residual(&tmp, None).expect("reload solo ef");
        assert_eq!(loaded, data);
        save_solo_ef_residual(&tmp, Some("abc12345-deadbeef"), &data).unwrap();
        assert!(tmp.join("solo_ef_residual_abc12345-deadbeef.f16").exists());
        let loaded_gpu = load_solo_ef_residual(&tmp, Some("abc12345-deadbeef")).expect("reload gpu ef");
        assert_eq!(loaded_gpu, data);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct MockCoordState {
        inline_blob: Vec<u8>,
        shard_bytes: Vec<u8>,
        current_round: AtomicU64,
        rollover_after_task: bool,
        received_submits: Mutex<Vec<Vec<u8>>>,
        received_task_headers: Mutex<Vec<(String, String)>>,
    }

    fn build_mock_task_assets(spec: &ModelSpec) -> (Vec<u8>, Vec<u8>) {
        let (core_w, engram_w) = cg_model_burn::weights::init_deterministic(spec, 42);
        let layout = parameter_layout(spec);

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

        // uint16 token shard matching v1.7 default `tokenBytes = 2`
        let mut shard_bytes = Vec::new();
        for i in 0..4096u32 {
            let tok = ((i * 13 + 7) % (spec.vocab_size as u32)) as u16;
            shard_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        (inline_blob, shard_bytes)
    }

    #[tokio::test]
    async fn v17_coordinator_protocol_e2e_mock_round_headers_warmup_and_ef() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let (inline_blob, shard_bytes) = build_mock_task_assets(&spec);

        let state = Arc::new(MockCoordState {
            inline_blob,
            shard_bytes,
            current_round: AtomicU64::new(7),
            rollover_after_task: false,
            received_submits: Mutex::new(Vec::new()),
            received_task_headers: Mutex::new(Vec::new()),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let chunk_url = format!("{base_url}/chunks/chunk_0000.bin");

        let chunk_url_for_route = chunk_url.clone();
        let app = Router::new()
            .route(
                "/fl/round_status",
                get(|State(st): State<Arc<MockCoordState>>| async move {
                    Json(serde_json::json!({
                        "current_round": st.current_round.load(Ordering::Relaxed),
                        "status": "open",
                        "max_round_hours": 2.0,
                        "round_elapsed_hours": 0.25
                    }))
                }),
            )
            .route(
                "/fl/heartbeat",
                get(|| async { Json(serde_json::json!({ "status": "ok" })) }),
            )
            .route(
                "/fl/task",
                get(move |State(st): State<Arc<MockCoordState>>, headers: AxumHeaders, axum::extract::RawQuery(q): axum::extract::RawQuery| {
                    let cu = chunk_url_for_route.clone();
                    async move {
                        if q.unwrap_or_default().contains("skip_weights=true") {
                            let mut hdrs = st.received_task_headers.lock().unwrap();
                            for (k, v) in &headers {
                                if let Ok(s) = v.to_str() {
                                    hdrs.push((k.as_str().to_owned(), s.to_owned()));
                                }
                            }
                            let body = serde_json::to_vec(&serde_json::json!({
                                "taskId": "mock-task-001",
                                "globalStep": 100,
                                "createdAt": 1796500000000.0,
                                "modelVersion": "v1.7",
                                "localSteps": 4,
                                "modelConfig": { "maxSeqLen": 32, "version": "v1.7", "embShared": 0.1 },
                                "datasetConfig": { "chunkUrl": cu, "tokenBytes": 2, "subChunkSize": 8192, "tokensPerSample": 33 },
                                "shardConfig": { "slot": 0 },
                                "crossCheck": {
                                    "enabled": false,
                                    "controlCodec": "v17-fp32-1",
                                    "targetLocalSteps": 4,
                                    "targetBatchSize": 1,
                                    "targetAccumSteps": 2,
                                    "targetSparseFrac": 0.0625,
                                    "targetEngramCodec": "q4",
                                    "targetLr": 1e-3,
                                    "targetWarmupSteps": 2
                                }
                            }))
                            .unwrap();
                            ([(CONTENT_TYPE, "application/json")], body)
                        } else {
                            ([(CONTENT_TYPE, "application/octet-stream")], st.inline_blob.clone())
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
                    assert_eq!(
                        headers.get("x-client-spk3").and_then(|v| v.to_str().ok()),
                        Some(SPK3_WIRE_TAG)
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
        let _ = std::fs::remove_dir_all(&tmp_state);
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
            heartbeat_interval: Duration::from_secs(15),
            pause_cfg: ActivityPauseConfig {
                enabled: false,
                ..Default::default()
            },
            stop_flag: None,
            control: None,
        })
        .unwrap();

        let outcome = client.run_one_round(1).await.unwrap().expect("round outcome");
        assert!(outcome.accepted);
        assert_eq!(outcome.task_id, "mock-task-001");
        assert_eq!(outcome.steps_completed, 4);
        assert_eq!(outcome.optimizer_steps, 2); // 4 micro-steps / accum=2
        assert!(outcome.avg_loss.is_finite());

        // Verify upstream X-Client-* headers were sent on `/fl/task`
        {
            let hdrs = state.received_task_headers.lock().unwrap();
            let find = |name: &str| hdrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
            assert_eq!(find("x-client-engine"), Some(ENGINE_HEADER_VALUE));
            assert_eq!(find("x-client-model-versions"), Some("v1.7"));
            assert_eq!(find("x-client-deltanet-kernel"), Some("torch"));
            assert_eq!(find("x-client-compiled"), Some("0"));
            assert_eq!(find("x-client-spk3"), Some("v17-fp32-1"));
            assert_eq!(find("x-client-checkpoint-diff"), Some("xor-zlib-v1"));
            assert_eq!(find("x-client-delta-codec"), Some("sparse"));
            assert_eq!(find("x-client-engram-codec"), Some("q4"));
            assert_eq!(find("x-client-engram"), Some("1"));
            assert_eq!(find("x-client-target-lr"), Some("1"));
            assert_eq!(find("x-client-target-warmup"), Some("1"));
            assert_eq!(find("x-client-optim"), Some("adamw32"));
            assert_eq!(find("x-client-backend"), Some("CPU"));
        }

        // Verify device_id.json was created in upstream CrowdGPT format
        let dev_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(tmp_state.join("device_id.json")).unwrap(),
        )
        .unwrap();
        let dev_id = dev_json["id"].as_str().expect("device_id.json id");
        assert!((8..=32).contains(&dev_id.len()));

        // Verify Solo-EF residual was persisted atomically to disk
        assert!(solo_ef_path(&tmp_state, None).exists());

        // Decompress & inspect the exact HTTP POST payload received by the mock coordinator!
        let submits = state.received_submits.lock().unwrap();
        assert_eq!(submits.len(), 1);
        let mut raw = Vec::new();
        GzDecoder::new(&submits[0][..]).read_to_end(&mut raw).unwrap();
        let meta_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let meta: serde_json::Value = serde_json::from_slice(&raw[4..4 + meta_len]).unwrap();
        assert_eq!(meta["taskId"], "mock-task-001");
        assert_eq!(meta["localSteps"], 4);
        assert_eq!(meta["optimizerSteps"], 2);
        assert_eq!(meta["accum"], 2);
        assert_eq!(meta["deltaCodec"], "sparse");
        // Tiny test model encodes SPK2 (not canonical 661M SPK3), so controlCodec must be omitted.
        assert!(meta.get("controlCodec").is_none() || meta["controlCodec"].is_null());
        assert_eq!(meta["deltaSchema"], "embproj1");
        assert_eq!(meta["actualOptimizer"], "adamw_fp32");
        assert_eq!(meta["actualAutocast"], "fp32");
        assert_eq!(meta["actualDeltaNetKernel"], "torch");
        assert_eq!(meta["actualLr"], 1e-3);
        assert_eq!(meta["actualWarmupSteps"], 2);
        assert_eq!(meta["engramCodec"], "q4");
        assert_eq!(meta["hasEngram"], true);
        assert_eq!(meta["errorFeedbackUsed"], true);
        let base_bytes = meta["baseBytes"].as_u64().unwrap() as usize;
        let base_slice = &raw[4 + meta_len..4 + meta_len + base_bytes];
        let dec = cg_codec::spk3::decode_spk2(base_slice, spec.core_param_count()).unwrap();
        assert_eq!(dec.total, spec.core_param_count());
        assert!(dec.values.iter().all(|v| v.is_finite()));

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp_state);
    }

    #[tokio::test]
    async fn v17_aborts_stale_round_immediately_on_rollover() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let (inline_blob, shard_bytes) = build_mock_task_assets(&spec);

        let state = Arc::new(MockCoordState {
            inline_blob,
            shard_bytes,
            current_round: AtomicU64::new(10),
            rollover_after_task: true,
            received_submits: Mutex::new(Vec::new()),
            received_task_headers: Mutex::new(Vec::new()),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let chunk_url = format!("{base_url}/chunks/chunk_0000.bin");

        let chunk_url_for_route = chunk_url.clone();
        let app = Router::new()
            .route(
                "/fl/round_status",
                get(|State(st): State<Arc<MockCoordState>>| async move {
                    Json(serde_json::json!({
                        "current_round": st.current_round.load(Ordering::Relaxed),
                        "status": "open"
                    }))
                }),
            )
            .route(
                "/fl/heartbeat",
                get(|State(st): State<Arc<MockCoordState>>| async move {
                    if st.rollover_after_task {
                        // Simulate coordinator advancing to round 11 mid-training!
                        st.current_round.store(11, Ordering::Relaxed);
                    }
                    Json(serde_json::json!({ "status": "ok" }))
                }),
            )
            .route(
                "/fl/task",
                get(move |State(st): State<Arc<MockCoordState>>, axum::extract::RawQuery(q): axum::extract::RawQuery| {
                    let cu = chunk_url_for_route.clone();
                    async move {
                        if q.unwrap_or_default().contains("skip_weights=true") {
                            let body = serde_json::to_vec(&serde_json::json!({
                                "taskId": "mock-rollover-001",
                                "globalStep": 200,
                                "modelConfig": { "maxSeqLen": 32, "version": "v1.7" },
                                "datasetConfig": { "chunkUrl": cu, "tokenBytes": 2, "subChunkSize": 8192 },
                                "crossCheck": {
                                    "enabled": true,
                                    "targetSeed": 77,
                                    "targetLocalSteps": 6,
                                    "targetBatchSize": 1,
                                    "targetAccumSteps": 1
                                }
                            }))
                            .unwrap();
                            ([(CONTENT_TYPE, "application/json")], body)
                        } else {
                            ([(CONTENT_TYPE, "application/octet-stream")], st.inline_blob.clone())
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
                post(|State(st): State<Arc<MockCoordState>>, body: Bytes| async move {
                    st.received_submits.lock().unwrap().push(body.to_vec());
                    Json(serde_json::json!({ "ok": true }))
                }),
            )
            .with_state(state.clone());

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp_state = std::env::temp_dir().join(format!("cg_v17_rollover_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_state);
        let mut client = V17CoordinatorClient::new(V17ClientConfig {
            server_url: base_url,
            device: BackendChoice::Cpu,
            layout: "max".into(),
            vram_limit_bytes: 8 * 1024 * 1024 * 1024,
            max_rounds: 1,
            token: None,
            anon: true,
            state_dir: tmp_state.clone(),
            requested_batch: 1,
            default_seq_len: 32,
            spec,
            // Trigger rollover check immediately after the first optimizer step!
            heartbeat_interval: Duration::from_millis(1),
            pause_cfg: ActivityPauseConfig {
                enabled: false,
                ..Default::default()
            },
            stop_flag: None,
            control: None,
        })
        .unwrap();

        let outcome = client.run_one_round(1).await.unwrap();
        assert!(outcome.is_none(), "stale round must abort cleanly without submitting");
        assert!(
            state.received_submits.lock().unwrap().is_empty(),
            "stale round must NEVER POST /fl/submit"
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp_state);
    }

    #[test]
    fn device_id_reuses_python_client_json_and_resolves_cohort_precision() {
        let tmp = std::env::temp_dir().join(format!("cg_devid_interop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("device_id.json"),
            r#"{"id":"a1b2c3d4e5f60708","created":1700000000.0}"#,
        )
        .unwrap();
        assert_eq!(load_or_create_device_id(&tmp).unwrap(), "a1b2c3d4e5f60708");
        assert_eq!(
            load_or_create_device_id_with_override(&tmp, Some("deadbeef01234567")).unwrap(),
            "deadbeef01234567"
        );
        // Verify override did not clobber device_id.json
        assert_eq!(load_or_create_device_id(&tmp).unwrap(), "a1b2c3d4e5f60708");
        let _ = std::fs::remove_dir_all(&tmp);

        assert_eq!(
            resolve_round_precision(true, Some("fp32")),
            PrecisionMode::F32
        );
        assert_eq!(
            resolve_round_precision(true, Some("BF16")),
            PrecisionMode::Auto
        );
        assert_eq!(
            resolve_round_precision(false, Some("fp32")),
            PrecisionMode::Auto
        );

        // Exact UTC ISO-8601 cutoff & emb_shared_beta parity with projection.py
        assert_eq!(
            parse_iso8601_utc_ms("2026-12-05T18:00:00Z"),
            Some(DEFAULT_EMB_SHARED_AT_MS)
        );
        assert_eq!(emb_shared_beta(None, Some(0.1)), 1.0);
        assert_eq!(
            emb_shared_beta(Some(DEFAULT_EMB_SHARED_AT_MS - 1.0), Some(0.1)),
            1.0
        );
        assert!((emb_shared_beta(Some(DEFAULT_EMB_SHARED_AT_MS), Some(0.1)) - 0.1).abs() < 1e-12);
        assert!((emb_shared_beta(Some(DEFAULT_EMB_SHARED_AT_MS + 1000.0), None) - 0.1).abs() < 1e-12);
        assert_eq!(
            emb_shared_beta(Some(DEFAULT_EMB_SHARED_AT_MS + 1000.0), Some(1.0)),
            1.0
        );
    }

    #[test]
    fn spk3_negotiation_follows_server_control_codec() {
        assert!(!should_use_spk3(None, SPK3_MODEL_PARAMS, 0.0625));
        assert!(!should_use_spk3(Some(""), SPK3_MODEL_PARAMS, 0.0625));
        assert!(!should_use_spk3(Some("   "), SPK3_MODEL_PARAMS, 0.0625));
        assert!(should_use_spk3(Some("v17-fp32-1"), SPK3_MODEL_PARAMS, 0.0625));
        assert!(!should_use_spk3(Some("v17-fp32-1"), SPK3_MODEL_PARAMS, 0.03125));
        assert!(!should_use_spk3(Some("v17-fp32-1"), 1_000_000, 0.0625));
        assert!(!should_use_spk3(Some("other-codec"), SPK3_MODEL_PARAMS, 0.0625));
    }

    #[test]
    fn checkpoint_diff_xor_zlib_v1_reconstructs_and_verifies_multi_block_payload() {
        use flate2::write::ZlibEncoder;
        let tmp = std::env::temp_dir().join(format!("cg_cdiff_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 600 KiB payload spanning 3 blocks (256 KiB + 256 KiB + 88 KiB)
        let size = 600 * 1024usize;
        let base_data: Vec<u8> = (0..size).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
        let mut target_data = base_data.clone();
        // Mutate a sparse subset of bytes (mimicking a BF16 checkpoint step update)
        for i in (0..size).step_by(97) {
            target_data[i] ^= 0x3c;
        }
        let base_path = tmp.join("base.safetensors");
        let dest_path = tmp.join("target.safetensors");
        std::fs::write(&base_path, &base_data).unwrap();

        let mut patch = Vec::new();
        for off in (0..size).step_by(CHECKPOINT_DIFF_BLOCK) {
            let end = (off + CHECKPOINT_DIFF_BLOCK).min(size);
            let xor_blk: Vec<u8> = base_data[off..end]
                .iter()
                .zip(target_data[off..end].iter())
                .map(|(a, b)| a ^ b)
                .collect();
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(3));
            enc.write_all(&xor_blk).unwrap();
            let comp = enc.finish().unwrap();
            patch.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            patch.extend_from_slice(&comp);
        }

        let row = V17CheckpointDiffFile {
            base_sha256: hex::encode(Sha256::digest(&base_data)),
            target_sha256: hex::encode(Sha256::digest(&target_data)),
            size: size as u64,
            patch_sha256: hex::encode(Sha256::digest(&patch)),
            patch_size: patch.len() as u64,
        };
        reconstruct_checkpoint_diff(&base_path, &patch, &dest_path, &row).unwrap();
        assert_eq!(std::fs::read(&dest_path).unwrap(), target_data);

        // Corrupt 1 byte in patch -> must reject & clean up temp file
        let mut bad_patch = patch.clone();
        let last = bad_patch.len() - 1;
        bad_patch[last] ^= 0xff;
        let bad_dest = tmp.join("bad.safetensors");
        assert!(reconstruct_checkpoint_diff(&base_path, &bad_patch, &bad_dest, &row).is_err());
        assert!(!bad_dest.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn task_metadata_deserializes_dashboard_shard_and_epoch_fields() {
        let raw = serde_json::json!({
            "taskId": "task-abc-123",
            "globalStep": 500,
            "currentRound": 42,
            "shardConfig": {
                "slot": 7,
                "shardId": "pool_r42_9",
                "total": 2,
                "peerGpus": ["NVIDIA GeForce RTX 5080"]
            },
            "datasetConfig": {
                "chunkIdx": 1234,
                "epoch": 3,
                "tokensPerSample": 4097
            }
        });
        let md: V17TaskMetadata = serde_json::from_value(raw).expect("parse task metadata");
        let sc = md.shard_config.as_ref().expect("shardConfig");
        let dc = md.dataset_config.as_ref().expect("datasetConfig");
        assert_eq!(md.task_id, "task-abc-123");
        assert_eq!(md.current_round, Some(42));
        assert_eq!(sc.shard_id.as_deref(), Some("pool_r42_9"));
        assert_eq!(sc.total, Some(2));
        assert_eq!(
            sc.peer_gpus.as_deref(),
            Some(&["NVIDIA GeForce RTX 5080".to_owned()][..])
        );
        assert_eq!(dc.chunk_idx, Some(1234));
        assert_eq!(dc.epoch, Some(3));
    }

    #[test]
    fn prune_hf_weight_cache_bounds_blobs_respects_anchor_and_cleans_stale_tmp() {
        let tmp = std::env::temp_dir().join(format!(
            "cg_hf_prune_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let blobs = tmp.join("hf_weights").join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let legacy_dir = tmp.join("hf_weights").join("old_rev_dir");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::write(legacy_dir.join("stale.bin"), vec![1u8; 64]).unwrap();

        let write_with_age = |name: &str, size: usize, age_secs: u64| -> PathBuf {
            let p = blobs.join(name);
            std::fs::write(&p, vec![0xABu8; size]).unwrap();
            let t = std::time::SystemTime::now() - Duration::from_secs(age_secs);
            std::fs::OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(t)
                .unwrap();
            p
        };

        // 4 model blobs (oldest -> newest) + 3 engram blobs
        let m_old1 = write_with_age("model__1111__1024.safetensors", 1024, 400);
        let m_anchor = write_with_age("model__2222__1024.safetensors", 1024, 300);
        let m_old2 = write_with_age("model__3333__1024.safetensors", 1024, 200);
        let m_cur = write_with_age("model__4444__1024.safetensors", 1024, 10);

        let e_old = write_with_age("engram__aaaa__512.safetensors", 512, 300);
        let e_cur = write_with_age("engram__bbbb__512.safetensors", 512, 10);

        let stale_tmp = write_with_age(".model__9999.123.tmp", 256, 7200);
        let fresh_tmp = write_with_age(".model__8888.456.tmp", 256, 5);

        // Record active anchor pointing m_cur -> m_anchor
        record_role_anchor(&blobs, "model", &m_cur, &m_anchor);

        let (removed, freed) = prune_hf_weight_cache_with_limits(
            &tmp,
            &[m_cur.as_path(), e_cur.as_path()],
            1,
            10_000,
            Duration::from_secs(3600),
        );

        assert!(!legacy_dir.exists(), "legacy revision dir should be removed");
        assert!(!m_old1.exists() && !m_old2.exists(), "old model blobs pruned");
        assert!(m_cur.exists(), "current model blob kept");
        assert!(m_anchor.exists(), "active anchor base kept while target is current");
        assert!(!e_old.exists() && e_cur.exists(), "only newest engram blob kept");
        assert!(!stale_tmp.exists(), "stale >1h tmp file removed");
        assert!(fresh_tmp.exists(), "fresh active tmp file preserved");
        assert_eq!(removed, 4);
        assert_eq!(freed, 1024 + 1024 + 512 + 256);

        // Tight size cap evicts anchor first while NEVER deleting actively kept m_cur / e_cur
        let (cap_removed, _) = prune_hf_weight_cache_with_limits(
            &tmp,
            &[m_cur.as_path(), e_cur.as_path()],
            1,
            1600,
            Duration::from_secs(3600),
        );
        assert_eq!(cap_removed, 1);
        assert!(!m_anchor.exists(), "anchor evicted under tight size cap");
        assert!(m_cur.exists() && e_cur.exists(), "active keep_paths never deleted");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reported_step_loss_prefers_pure_next_token_ce() {
        let rep = cg_engine::MicroStepReport {
            total_loss: 3.51,
            next_token_ce: 2.72,
            mtp_ce: 3.92,
            aux_loss: 0.006,
            tokens: 8192,
            forward_ms: 10.0,
            backward_ms: 20.0,
            total_ms: 30.0,
        };
        assert!((select_reported_step_loss(&rep) - 2.72).abs() < 1e-6);

        let fallback_nan = cg_engine::MicroStepReport {
            next_token_ce: f32::NAN,
            ..rep.clone()
        };
        assert!((select_reported_step_loss(&fallback_nan) - 3.51).abs() < 1e-6);

        let fallback_unset = cg_engine::MicroStepReport {
            next_token_ce: 0.0,
            ..rep
        };
        assert!((select_reported_step_loss(&fallback_unset) - 3.51).abs() < 1e-6);
    }

    #[test]
    fn merge_heartbeat_verdicts_prioritizes_rejected_over_end_round() {
        assert!(matches!(
            merge_heartbeat_verdicts(
                HeartbeatVerdict::EndRound("rollover".into()),
                HeartbeatVerdict::Rejected("blocked".into()),
            ),
            HeartbeatVerdict::Rejected(_)
        ));
        assert!(matches!(
            merge_heartbeat_verdicts(
                HeartbeatVerdict::Continue,
                HeartbeatVerdict::EndRound("cutoff".into()),
            ),
            HeartbeatVerdict::EndRound(_)
        ));
        assert!(matches!(
            merge_heartbeat_verdicts(HeartbeatVerdict::Continue, HeartbeatVerdict::Continue),
            HeartbeatVerdict::Continue
        ));
    }

    #[tokio::test]
    async fn background_heartbeat_delivers_end_round_asynchronously() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route(
                "/fl/heartbeat",
                get(|| async { Json(serde_json::json!({ "status": "ok", "task": "gone" })) }),
            )
            .route(
                "/fl/round_status",
                get(|| async { Json(serde_json::json!({ "current_round": 5, "status": "open" })) }),
            );
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let hb = BackgroundHeartbeat::start(
            reqwest::Client::new(),
            format!("http://{addr}"),
            HeaderMap::new(),
            Duration::from_millis(5),
            Some(5),
            "task-async-hb".into(),
            None,
        );
        // Immediate poll returns None without blocking.
        assert!(hb.take_verdict().is_none());

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut got = None;
        while Instant::now() < deadline {
            if let Some(v) = hb.take_verdict() {
                got = Some(v);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            matches!(got, Some(HeartbeatVerdict::EndRound(_))),
            "expected async EndRound verdict, got {got:?}"
        );
        drop(hb);
        srv.abort();
    }

    #[tokio::test]
    async fn broker_verify_end_to_end_honest_vs_poisoned() {
        use axum::extract::Path as AxumPath;
        use axum::http::HeaderMap as AxumHeaderMap;
        use axum::routing::post;
        use cg_engine::ComputeEngine;
        use std::sync::atomic::AtomicUsize;

        let spec = ModelSpec::tiny_v1_7_oracle();
        let core_params = spec.core_param_count();
        let eg_params = spec.engram_table_param_count();
        let seq_len = 32usize;
        let tps = seq_len + 1;

        // Build deterministic synthetic token chunk (32 repeating windows).
        let vocab = spec.vocab_size as u16;
        let mut chunk_bytes = Vec::new();
        for w in 0..32u16 {
            for t in 0..tps as u16 {
                let tok = ((w + t) % vocab).to_le_bytes();
                chunk_bytes.extend_from_slice(&tok);
            }
        }

        // Build initial weights on CPU and compute one real SGD step to get an honest delta,
        // plus a 6x sign-flipped poisoned delta.
        let mut base_eng = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            1,
            seq_len,
            42,
        )
        .unwrap();
        let layout = parameter_layout(&spec);
        // Pre-warm base weights for 12 steps on the same token distribution so base_loss is
        // well below uniform ln(vocab) (~3.0 vs 5.55), matching a real mid-training checkpoint.
        base_eng.set_learning_rate(6e-3);
        for step in 0..12usize {
            let w = step % 4;
            let win: Vec<i64> = (0..tps)
                .map(|t| ((w + t) % spec.vocab_size) as i64)
                .collect();
            let _ = base_eng.forward_backward_microbatch(&win, 1, seq_len).unwrap();
            let _ = base_eng.optimizer_step(1.0).unwrap();
        }
        let init_weights = base_eng.export_master_weights();

        // Serialize flat bf16 model weights for mock HF serving.
        let mut model_bf16 = Vec::with_capacity(core_params * 2);
        let mut init_flat = Vec::with_capacity(core_params);
        for (name, _, _) in &layout {
            for &v in &init_weights[name] {
                let b = bf16::from_f32(v);
                model_bf16.extend_from_slice(&b.to_le_bytes());
                init_flat.push(b.to_f32());
            }
        }
        // Reload quantized bf16 base so base matches served file exactly.
        let mut q_base_map = BTreeMap::new();
        let mut off = 0usize;
        for (name, numel, _) in &layout {
            q_base_map.insert(name.clone(), init_flat[off..off + numel].to_vec());
            off += *numel;
        }
        if eg_params > 0 {
            q_base_map.insert("engram.table.weight".into(), vec![0.0_f32; eg_params]);
        }
        base_eng.reload_weights(&q_base_map).unwrap();

        // Train 6 steps on windows 0..4 to produce an honest improvement delta.
        base_eng.set_learning_rate(4e-3);
        for step in 0..6usize {
            let w = step % 4;
            let win: Vec<i64> = (0..tps)
                .map(|t| ((w + t) % spec.vocab_size) as i64)
                .collect();
            let _ = base_eng.forward_backward_microbatch(&win, 1, seq_len).unwrap();
            let _ = base_eng.optimizer_step(1.0).unwrap();
        }
        let trained_weights = base_eng.export_master_weights();
        let mut honest_delta = Vec::with_capacity(core_params);
        for (name, _, _) in &layout {
            for (&t_v, &b_v) in trained_weights[name].iter().zip(q_base_map[name].iter()) {
                honest_delta.push(t_v - b_v);
            }
        }
        let poison_delta: Vec<f32> = honest_delta.iter().map(|&d| -4.0 * d).collect();

        let eg_dim = spec.engram.as_ref().map(|e| e.dim).unwrap_or(0);
        let eg_buckets = spec.engram.as_ref().map(|e| e.buckets).unwrap_or(0);
        let make_bvd1 = |delta: &[f32], eg_sign: f32| -> (Vec<u8>, String) {
            let (spk2_bytes, _) = encode_spk2(delta, 0.25, None).unwrap();
            let mut eg_tail = Vec::new();
            if eg_dim > 0 && eg_buckets >= 2 {
                let rows: [u32; 2] = [0, 1];
                eg_tail.extend_from_slice(&(rows.len() as u32).to_le_bytes());
                for &r in &rows {
                    eg_tail.extend_from_slice(&r.to_le_bytes());
                }
                for _ in 0..(rows.len() * eg_dim) {
                    eg_tail.extend_from_slice(&bf16::from_f32(0.005 * eg_sign).to_le_bytes());
                }
            } else {
                eg_tail.extend_from_slice(&0u32.to_le_bytes());
            }
            let hdr = serde_json::json!({
                "protocol": BROKER_VERIFY_PROTOCOL,
                "modelSize": core_params,
                "baseCodec": "sparse",
                "baseBytes": spk2_bytes.len(),
                "engramTailBytes": eg_tail.len(),
                "engramDim": eg_dim,
                "engramBuckets": eg_buckets,
            });
            let hb = serde_json::to_vec(&hdr).unwrap();
            let mut out = Vec::new();
            out.extend_from_slice(BVD1_MAGIC);
            out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
            out.extend_from_slice(&hb);
            out.extend_from_slice(&spk2_bytes);
            out.extend_from_slice(&eg_tail);
            let sha = hex::encode(Sha256::digest(&out));
            (out, sha)
        };
        let (honest_bvd1, honest_sha) = make_bvd1(&honest_delta, 1.0);
        let (poison_bvd1, poison_sha) = make_bvd1(&poison_delta, -1.0);

        // Save model_bf16 as safetensors via BurnComputeEngine helper? No — serve as raw flat blob
        // through /weights/model.bin? Even simpler: serve safetensors via save_hf_checkpoint!
        let tmp = std::env::temp_dir().join(format!(
            "cg_broker_verify_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let make_flat_safetensors = |raw_bf16: &[u8], numel: usize| -> Vec<u8> {
            let hdr = format!(
                "{{\"weights\":{{\"dtype\":\"BF16\",\"shape\":[{numel}],\"data_offsets\":[0,{}]}}}}",
                raw_bf16.len()
            );
            let hb = hdr.as_bytes();
            let mut out = Vec::with_capacity(8 + hb.len() + raw_bf16.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(hb);
            out.extend_from_slice(raw_bf16);
            out
        };
        let st_bytes = Arc::new(make_flat_safetensors(&model_bf16, core_params));
        let st_sha = hex::encode(Sha256::digest(&*st_bytes));
        let mut engram_bf16 = Vec::with_capacity(eg_params * 2);
        if let Some(eg_vals) = init_weights.get("engram.table.weight") {
            for &v in eg_vals {
                engram_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        } else if eg_params > 0 {
            engram_bf16.resize(eg_params * 2, 0);
        }
        let has_eg = !engram_bf16.is_empty();
        let eg_bytes = Arc::new(if has_eg {
            make_flat_safetensors(&engram_bf16, eg_params)
        } else {
            Vec::new()
        });
        let eg_sha = hex::encode(Sha256::digest(&*eg_bytes));

        let submissions: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let saw_broker_hdr = Arc::new(AtomicBool::new(false));
        let task_idx = Arc::new(AtomicUsize::new(0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");

        let task_idx_c = task_idx.clone();
        let saw_hdr_c = saw_broker_hdr.clone();
        let base_url_c = base_url.clone();
        let st_sha_c = st_sha.clone();
        let eg_sha_c = eg_sha.clone();
        let h_sha_c = honest_sha.clone();
        let p_sha_c = poison_sha.clone();
        let h_len = honest_bvd1.len();
        let p_len = poison_bvd1.len();
        let h_blob = Arc::new(honest_bvd1);
        let p_blob = Arc::new(poison_bvd1);
        let chunk_arc = Arc::new(chunk_bytes);
        let subs_c = submissions.clone();

        let app = Router::new()
            .route(
                "/fl/round_status",
                get(|| async { Json(serde_json::json!({ "current_round": 1, "status": "open" })) }),
            )
            .route(
                "/fl/task",
                get(move |headers: AxumHeaderMap| {
                    let task_idx = task_idx_c.clone();
                    let saw_hdr = saw_hdr_c.clone();
                    let base_url = base_url_c.clone();
                    let st_sha = st_sha_c.clone();
                    let eg_sha = eg_sha_c.clone();
                    let h_sha = h_sha_c.clone();
                    let p_sha = p_sha_c.clone();
                    async move {
                        if headers
                            .get("x-client-broker-verify")
                            .and_then(|v| v.to_str().ok())
                            == Some(BROKER_VERIFY_PROTOCOL)
                        {
                            saw_hdr.store(true, Ordering::SeqCst);
                        }
                        let n = task_idx.fetch_add(1, Ordering::SeqCst);
                        let (jid, sha, len) = if n == 0 {
                            ("bv_honest", h_sha, h_len)
                        } else {
                            ("bv_poison", p_sha, p_len)
                        };
                        let mut files = serde_json::json!({
                            "model": {
                                "url": format!("{base_url}/weights/model_bf16.safetensors"),
                                "sha256": st_sha
                            }
                        });
                        if has_eg {
                            files["engram"] = serde_json::json!({
                                "url": format!("{base_url}/weights/engram_bf16.safetensors"),
                                "sha256": eg_sha
                            });
                        }
                        Json(serde_json::json!({
                            "taskType": "verify_delta",
                            "protocol": BROKER_VERIFY_PROTOCOL,
                            "verifyJobId": jid,
                            "leaseSeconds": 120,
                            "currentRound": 1,
                            "globalStep": 10,
                            "modelVersion": "v1.7",
                            "modelSize": core_params,
                            "engramParams": if has_eg { eg_params } else { 0 },
                            "weights": {
                                "source": "huggingface",
                                "repo": "test/tiny",
                                "revision": "rev_tiny_1",
                                "step": 10,
                                "files": files
                            },
                            "delta": {
                                "url": format!("/fl/verify/delta/{jid}"),
                                "codec": "sparse",
                                "totalBytes": len,
                                "sha256": sha
                            },
                            "eval": {
                                "chunkUrl": format!("{base_url}/chunks/chunk_0000.bin"),
                                "chunkIdx": 0,
                                "subChunkSize": 65536,
                                "tokensPerSample": tps,
                                "tokenBytes": 2,
                                "seqLen": seq_len,
                                "seed": 0,
                                "sliceSlot": 0,
                                "windowCount": 4,
                                "windowIndices": [0, 1, 2, 3]
                            },
                            "trainEval": {
                                "chunkUrl": format!("{base_url}/chunks/chunk_0000.bin"),
                                "chunkIdx": 0,
                                "subChunkSize": 65536,
                                "tokensPerSample": tps,
                                "tokenBytes": 2,
                                "seqLen": seq_len,
                                "slot": 0,
                                "sliceSlot": 0,
                                "cohortMode": false,
                                "steps": 6,
                                "batchSize": 1,
                                "windowCount": 2,
                                "windowIndices": [0, 1]
                            }
                        }))
                    }
                }),
            )
            .route(
                "/weights/model_bf16.safetensors",
                get({
                    let st = st_bytes.clone();
                    move || {
                        let st = st.clone();
                        async move { (*st).clone() }
                    }
                }),
            )
            .route(
                "/weights/engram_bf16.safetensors",
                get({
                    let eg = eg_bytes.clone();
                    move || {
                        let eg = eg.clone();
                        async move { (*eg).clone() }
                    }
                }),
            )
            .route(
                "/chunks/chunk_0000.bin",
                get({
                    let ch = chunk_arc.clone();
                    move || {
                        let ch = ch.clone();
                        async move { (*ch).clone() }
                    }
                }),
            )
            .route(
                "/fl/verify/delta/{job_id}",
                get({
                    let h = h_blob.clone();
                    let p = p_blob.clone();
                    move |AxumPath(job_id): AxumPath<String>| {
                        let h = h.clone();
                        let p = p.clone();
                        async move {
                            if job_id == "bv_honest" {
                                (*h).clone()
                            } else {
                                (*p).clone()
                            }
                        }
                    }
                }),
            )
            .route(
                "/fl/verify/submit",
                post(move |Json(body): Json<serde_json::Value>| {
                    let subs = subs_c.clone();
                    async move {
                        subs.lock().unwrap().push(body);
                        Json(serde_json::json!({ "status": "ok", "outcome": "accepted" }))
                    }
                }),
            );

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let cfg = V17ClientConfig {
            server_url: base_url,
            device: BackendChoice::Cpu,
            layout: "v1.7".into(),
            vram_limit_bytes: 4 * 1024 * 1024 * 1024,
            max_rounds: 0,
            token: Some("tok_broker".into()),
            anon: false,
            state_dir: tmp.join("state"),
            requested_batch: 1,
            default_seq_len: seq_len,
            spec,
            heartbeat_interval: Duration::from_secs(60),
            pause_cfg: ActivityPauseConfig::default(),
            stop_flag: None,
            control: None,
        };
        let mut client = V17CoordinatorClient::new(cfg).unwrap();

        // Job 1 (honest) + Job 2 (poisoned)
        assert!(client.run_one_round(1).await.unwrap().is_none());
        assert!(client.last_was_broker_verify);
        assert!(client.run_one_round(2).await.unwrap().is_none());
        assert!(saw_broker_hdr.load(Ordering::SeqCst));
        // Second job on the exact same revision hit the per-revision base_loss cache!
        assert_eq!(client.broker_base_loss_cache.len(), 1);

        let subs = submissions.lock().unwrap();
        assert_eq!(subs.len(), 2);
        let mean_delta = |v: &serde_json::Value| -> f64 {
            let b = v["baseLosses"].as_array().unwrap();
            let c = v["candLosses"].as_array().unwrap();
            b.iter()
                .zip(c.iter())
                .map(|(bv, cv)| cv.as_f64().unwrap() - bv.as_f64().unwrap())
                .sum::<f64>()
                / (b.len() as f64)
        };
        let d_honest = mean_delta(&subs[0]);
        let d_poison = mean_delta(&subs[1]);
        assert!(
            d_honest < -0.05,
            "honest delta should drop loss, got d_honest={d_honest}"
        );
        assert!(
            d_poison > 0.2,
            "poisoned delta should spike loss, got d_poison={d_poison}"
        );
        // Verify trainEval probe losses were computed & submitted too
        let mean_train_delta = |v: &serde_json::Value| -> f64 {
            let b = v["trainBaseLosses"].as_array().unwrap();
            let c = v["trainCandLosses"].as_array().unwrap();
            assert_eq!(b.len(), 2);
            assert_eq!(c.len(), 2);
            b.iter()
                .zip(c.iter())
                .map(|(bv, cv)| cv.as_f64().unwrap() - bv.as_f64().unwrap())
                .sum::<f64>()
                / (b.len() as f64)
        };
        assert!(
            mean_train_delta(&subs[0]) < -0.05,
            "honest trainEval should drop loss"
        );
        assert!(
            mean_train_delta(&subs[1]) > 0.2,
            "poison trainEval should spike loss"
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
