//! HTTP/JSON protocol DTOs shared between `cg-coord`, `cg-agg`, and `cg-client`.

use crate::model_spec::ModelSpec;
use crate::scheduler::WallClockSchedulerConfig;
use crate::ticket::SignedTicket;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub backend: String,
    pub device_name: String,
    pub vram_bytes: u64,
    pub precision: String,
    pub calibrated_tok_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseRequest {
    pub volunteer_id: String,
    pub hardware: HardwareProfile,
    /// Latest global step cached locally by the volunteer (enables small Checkpoint-Diff downloads!).
    pub cached_step: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresignedDownload {
    pub key: String,
    pub url: String,
    pub sha256: Option<String>,
    /// True if this object is an incremental `CGPT2` Checkpoint-Diff from `cached_step -> base_step`,
    /// false if it is a full `model.safetensors` checkpoint.
    pub is_diff: bool,
    pub from_step: Option<u64>,
    pub to_step: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseResponse {
    pub signed_ticket: SignedTicket,
    pub model_spec: ModelSpec,
    /// Presigned checkpoint or incremental diff chain to reach `base_step`.
    pub weight_downloads: Vec<PresignedDownload>,
    /// Presigned URL to fetch the training binary token shard (`CGS1`).
    pub shard_download_url: String,
    /// Presigned PUT URL where the volunteer uploads its `CGPT2` delta payload.
    pub delta_upload_url: String,
    /// Coordinator public key (hex) for client-side verification.
    pub coord_public_key_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatRequest {
    pub ticket_id: String,
    pub volunteer_id: String,
    pub completed_local_steps: u32,
    pub observed_tok_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub ok: bool,
    pub current_global_step: u64,
    pub should_abort_stale: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitDeltaRequest {
    pub signed_ticket: SignedTicket,
    pub delta_object_key: String,
    pub delta_sha256: String,
    pub delta_bytes: u64,
    pub mean_train_loss: f32,
    pub observed_tok_s: f64,
    pub wall_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitDeltaResponse {
    pub submission_id: String,
    pub accepted_for_verification: bool,
    pub current_global_step: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingDeltaJob {
    pub submission_id: String,
    pub signed_ticket: SignedTicket,
    pub delta_object_key: String,
    pub delta_sha256: String,
    pub delta_bytes: u64,
    pub delta_download_url: String,
    pub shard_download_url: String,
    pub volunteer_trust: f64,
    pub volunteer_accepted_rounds: u64,
    pub mean_train_loss: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationLayer {
    Layer1CpuFilter,
    Layer2CanaryGate,
    Layer3SpotAudit,
    Accepted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaVerdict {
    pub submission_id: String,
    pub volunteer_id: String,
    pub accepted: bool,
    pub severe_attack: bool,
    pub stage: VerificationLayer,
    pub reason: String,
    pub lag: u64,
    pub effective_weight: f64,
    pub delta_l2_norm: f64,
    pub cosine_with_momentum: Option<f64>,
    pub canary_loss_before: Option<f64>,
    pub canary_loss_after: Option<f64>,
    pub spot_audit_cosine: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitVerdictRequest {
    pub verdicts: Vec<DeltaVerdict>,
    pub new_global_step: u64,
    pub new_checkpoint_key: Option<String>,
    pub new_checkpoint_sha256: Option<String>,
    pub diff_from_step: Option<u64>,
    pub diff_key: Option<String>,
    pub diff_sha256: Option<String>,
    pub heldout_loss: Option<f64>,
    pub heldout_ppl: Option<f64>,
    pub total_tokens_added: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitVerdictResponse {
    pub ok: bool,
    pub global_step: u64,
    pub total_tokens_trained: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterStatusResponse {
    pub model_name: String,
    pub model_spec_sha256: String,
    pub global_step: u64,
    pub total_tokens_trained: u64,
    pub active_leases: usize,
    pub pending_submissions: usize,
    pub accepted_submissions: u64,
    pub rejected_submissions: u64,
    pub latest_heldout_loss: Option<f64>,
    pub latest_heldout_ppl: Option<f64>,
    pub coord_public_key_hex: String,
    pub scheduler: WallClockSchedulerConfig,
}

/// CrowdGPT `nutrition.json` provenance & transparency summary published alongside checkpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NutritionReport {
    pub schema_version: String,
    pub model_name: String,
    pub model_spec_sha256: String,
    pub global_step: u64,
    pub total_tokens_trained: u64,
    pub accepted_contributions: u64,
    pub rejected_contributions: u64,
    pub heldout_loss: Option<f64>,
    pub heldout_ppl: Option<f64>,
    pub updated_at_unix: u64,
    pub dataset_filter_audited: bool,
}
