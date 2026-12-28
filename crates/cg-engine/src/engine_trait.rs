use crate::budget::VramBudgetPlan;
use crate::device::EngineCapabilities;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewCard {
    pub context_ids: Vec<u32>,
    pub target_id: u32,
    pub pred_id: u32,
    pub prob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicroStepReport {
    pub total_loss: f32,
    pub next_token_ce: f32,
    pub mtp_ce: f32,
    pub aux_loss: f32,
    pub tokens: usize,
    pub forward_ms: f64,
    pub backward_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizerStepReport {
    pub step: u64,
    pub grad_norm: f64,
    pub grad_scale: f32,
    pub skipped_overflow: bool,
    pub host_optim_ms: f64,
    pub weight_sync_ms: f64,
}

/// Core architectural seam isolating the GPU compute engine from the Coordinator,
/// Codec, Protocol, and Volunteer Client Shell.
/// If Gate-0 ever requires pivoting from Burn to Direct-CubeCL, ONLY this trait's impl swaps.
pub trait ComputeEngine {
    fn capabilities(&self) -> &EngineCapabilities;
    fn budget_plan(&self) -> &VramBudgetPlan;

    /// Runs a minimal GPU compute + GEMM sanity check against CPU reference.
    fn self_check(&self) -> Result<()>;

    /// Executes one forward + backward micro-batch (tokens shape `[batch, seq_len + 1]`)
    /// and accumulates parameter gradients into the engine's gradient buffers.
    fn forward_backward_microbatch(
        &mut self,
        tokens: &[i64],
        batch: usize,
        seq_len: usize,
    ) -> Result<MicroStepReport>;

    /// Applies accumulated gradients via optimizer and syncs updated weights back to GPU.
    fn optimizer_step(&mut self, grad_scale: f32) -> Result<OptimizerStepReport>;

    /// Zeroes accumulated gradients before a new optimizer window.
    fn zero_grads(&mut self);

    /// Exports current FP32 master weights (for CGPT2 delta encoding / Safetensors / parity tests).
    fn export_master_weights(&self) -> BTreeMap<String, Vec<f32>>;
}
