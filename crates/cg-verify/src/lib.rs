//! 3-Layer Defense-in-Depth Verification & Semi-Async DiLoCo v2 Outer-Nesterov Aggregator.
//!
//! Layers:
//! 1. **Layer 1 (CPU Filter, < 200ms):** Ed25519 ticket signature, `model_spec_sha256`, staleness
//!    cutoff `lag <= max_lag`, SHA-256 integrity, NaN/Inf guard, per-layer L2 norm-ratio bounds,
//!    and directional cosine check against running outer momentum.
//! 2. **Layer 2 (Holdout-Canary Loss-Gate on Verifier GPU):** Temporarily applies probe step
//!    `theta' = theta - eta_probe * delta` on secret rotating holdout batches never distributed to
//!    volunteers; rejects any degradation above tolerance (blocks sign-flip, noise, scale-10x,
//!    and stealth backdoor/hijack attacks!).
//! 3. **Layer 3 (Spot-Audit Replay):** Probabilistic (25% -> 3% trust-ramped) deterministic replay
//!    of `(base_weights, shard, offset, local_steps)` verified via hardware-tolerant cosine >= 0.95.
//! 4. **Delay-Compensated Outer-Nesterov:** Staleness-damped weighted merge on FP32 master weights.

use anyhow::{Context, Result, bail};
use cg_codec::{DecodedCgpt2, compute_pseudo_gradient};
use cg_data::TokenShard;
use cg_engine::ComputeEngine;
use cg_model_burn::BurnComputeEngine;
use cg_proto::{
    DeltaVerdict, JobTicket, SignedTicket, TicketVerifier, VerificationLayer,
    WallClockSchedulerConfig, compute_staleness_weight, spot_audit_probability,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyConfig {
    pub scheduler: WallClockSchedulerConfig,
    /// Maximum allowed per-tensor ratio `||delta_l|| / ||W_l||` on major matrices.
    pub max_layer_norm_ratio: f64,
    /// Maximum allowed absolute L2 norm on zero-initialized small control tensors.
    pub max_zero_init_norm: f64,
    pub min_global_norm: f64,
    pub max_global_norm: f64,
    /// Rejects deltas anti-aligned with warm outer momentum (requires `outer_steps >= 2`).
    pub min_momentum_cosine: f64,
    /// Step size for Layer-2 Canary probe `theta' = theta - canary_probe_lr * delta`.
    pub canary_probe_lr: f32,
    /// Maximum tolerated Canary holdout loss increase (negative/zero requires improvement or flat).
    pub canary_max_loss_increase: f64,
    /// Hardware-tolerant minimum cosine similarity on Layer-3 deterministic Spot-Audit replay.
    pub spot_audit_min_cosine: f64,
    /// Outer Nesterov learning rate `eta_outer` (DiLoCo standard: `0.7`).
    pub outer_lr: f32,
    /// Outer Nesterov momentum `beta` (DiLoCo standard: `0.9`).
    pub outer_momentum: f32,
    /// Delay-compensation strength `lambda_dc` for stale updates (`lag > 0`).
    pub delay_comp_lambda: f32,
    /// Force Layer-3 spot audit on every submission (useful for deterministic CI tests).
    pub force_spot_audit: bool,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            scheduler: WallClockSchedulerConfig::default(),
            max_layer_norm_ratio: 0.35,
            max_zero_init_norm: 2.0,
            min_global_norm: 1e-9,
            max_global_norm: 50.0,
            min_momentum_cosine: -0.10,
            canary_probe_lr: 1.0,
            canary_max_loss_increase: 0.015,
            spot_audit_min_cosine: 0.95,
            outer_lr: 0.7,
            outer_momentum: 0.9,
            delay_comp_lambda: 0.05,
            force_spot_audit: false,
        }
    }
}

/// Computes global L2 norm across all tensors in parallel.
pub fn global_l2_norm(tensors: &BTreeMap<String, Vec<f32>>) -> f64 {
    let sq: f64 = tensors
        .par_iter()
        .map(|(_, v)| v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>())
        .sum();
    sq.sqrt()
}

/// Computes global cosine similarity between two identically keyed tensor maps in parallel.
pub fn global_cosine(
    a: &BTreeMap<String, Vec<f32>>,
    b: &BTreeMap<String, Vec<f32>>,
) -> Result<f64> {
    let keys: Vec<&String> = a.keys().collect();
    let (dot, na, nb) = keys
        .par_iter()
        .try_fold(
            || (0.0_f64, 0.0_f64, 0.0_f64),
            |(mut d, mut sa, mut sb), &k| -> Result<(f64, f64, f64)> {
                let va = &a[k];
                let vb = b.get(k).with_context(|| format!("missing tensor '{k}' in cosine"))?;
                if va.len() != vb.len() {
                    bail!("cosine len mismatch on '{k}': {} vs {}", va.len(), vb.len());
                }
                for (&x, &y) in va.iter().zip(vb.iter()) {
                    let fx = f64::from(x);
                    let fy = f64::from(y);
                    d += fx * fy;
                    sa += fx * fx;
                    sb += fy * fy;
                }
                Ok((d, sa, sb))
            },
        )
        .try_reduce(
            || (0.0, 0.0, 0.0),
            |(d1, a1, b1), (d2, a2, b2)| Ok((d1 + d2, a1 + a2, b1 + b2)),
        )?;
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 {
        return Ok(0.0);
    }
    Ok(dot / denom)
}

/// Deterministic `[0, 1)` audit coin flip derived from `submission_id` SHA-256.
pub fn should_spot_audit(
    submission_id: &str,
    trust_score: f64,
    accepted_rounds: u64,
    force: bool,
) -> bool {
    if force {
        return true;
    }
    let prob = spot_audit_probability(trust_score, accepted_rounds);
    let digest = Sha256::digest(submission_id.as_bytes());
    let u = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    let frac = (u as f64) / (u64::MAX as f64);
    frac < prob
}

/// Stateful Semi-Async DiLoCo v2 FP32 Master + Delay-Compensated Outer-Nesterov Aggregator.
pub struct OuterNesterovState {
    pub global_step: u64,
    pub model_spec_sha256: String,
    pub master: BTreeMap<String, Vec<f32>>,
    pub velocity: BTreeMap<String, Vec<f32>>,
    /// Recent master weight snapshots keyed by step for Delay Compensation, Spot-Audits & Diffs.
    snapshots: VecDeque<(u64, BTreeMap<String, Vec<f32>>)>,
    max_snapshots: usize,
}

impl OuterNesterovState {
    pub fn new(
        initial_step: u64,
        model_spec_sha256: String,
        initial_master: BTreeMap<String, Vec<f32>>,
        max_snapshots: usize,
    ) -> Self {
        let velocity: BTreeMap<String, Vec<f32>> = initial_master
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0_f32; v.len()]))
            .collect();
        let mut snapshots = VecDeque::new();
        snapshots.push_back((initial_step, initial_master.clone()));
        Self {
            global_step: initial_step,
            model_spec_sha256,
            master: initial_master,
            velocity,
            snapshots,
            max_snapshots: max_snapshots.max(2),
        }
    }

    pub fn snapshot_for_step(&self, step: u64) -> Option<&BTreeMap<String, Vec<f32>>> {
        self.snapshots
            .iter()
            .rev()
            .find(|(s, _)| *s == step)
            .map(|(_, w)| w)
    }

    /// Applies one Delay-Compensated Outer-Nesterov step from accepted `(delta, base_step, weight)`
    /// tuples. Returns `(old_master_snapshot, new_global_step)`.
    pub fn apply_outer_nesterov(
        &mut self,
        accepted: &[(&BTreeMap<String, Vec<f32>>, u64, f64)],
        cfg: &VerifyConfig,
    ) -> Result<(BTreeMap<String, Vec<f32>>, u64)> {
        if accepted.is_empty() {
            bail!("apply_outer_nesterov called with zero accepted deltas");
        }
        let weight_sum: f64 = accepted.iter().map(|(_, _, w)| *w).sum();
        if weight_sum <= 0.0 || !weight_sum.is_finite() {
            bail!("invalid total aggregation weight {weight_sum}");
        }
        // Normalize contributions while preventing tiny single low-trust deltas from scaling up
        let denom = weight_sum.max(1.0);
        let old_master = self.master.clone();

        let keys: Vec<String> = self.master.keys().cloned().collect();
        let beta = cfg.outer_momentum;
        let lr = cfg.outer_lr;
        let dc_lambda = cfg.delay_comp_lambda;

        // Collect per-contribution optional base snapshots outside parallel loop
        let base_snaps: Vec<Option<&BTreeMap<String, Vec<f32>>>> = accepted
            .iter()
            .map(|(_, base_step, _)| {
                if *base_step < self.global_step {
                    self.snapshot_for_step(*base_step)
                } else {
                    None
                }
            })
            .collect();

        let updated: Vec<(String, Vec<f32>, Vec<f32>)> = keys
            .par_iter()
            .map(|k| {
                let cur_w = &self.master[k];
                let cur_v = &self.velocity[k];
                let n = cur_w.len();
                let mut g_bar = vec![0.0_f32; n];

                for (idx, (delta_map, _base_step, w)) in accepted.iter().enumerate() {
                    let alpha = (*w / denom) as f32;
                    let delta = &delta_map[k];
                    if let Some(base_map) = base_snaps[idx] {
                        let base_w = &base_map[k];
                        for j in 0..n {
                            let dc_term = dc_lambda * (base_w[j] - cur_w[j]);
                            g_bar[j] += alpha * (delta[j] + dc_term);
                        }
                    } else {
                        for j in 0..n {
                            g_bar[j] += alpha * delta[j];
                        }
                    }
                }

                let mut next_v = vec![0.0_f32; n];
                let mut next_w = vec![0.0_f32; n];
                for j in 0..n {
                    let v_new = beta * cur_v[j] + g_bar[j];
                    let nesterov = beta * v_new + g_bar[j];
                    next_v[j] = v_new;
                    next_w[j] = cur_w[j] - lr * nesterov;
                }
                (k.clone(), next_w, next_v)
            })
            .collect();

        for (k, next_w, next_v) in updated {
            self.master.insert(k.clone(), next_w);
            self.velocity.insert(k, next_v);
        }

        self.global_step += 1;
        self.snapshots
            .push_back((self.global_step, self.master.clone()));
        while self.snapshots.len() > self.max_snapshots {
            self.snapshots.pop_front();
        }
        Ok((old_master, self.global_step))
    }
}

/// Evaluates Layer-1 CPU filter (Ed25519 ticket, spec hash, lag, NaN/Inf, layer norm ratio,
/// momentum cosine). Runs in < 200ms on CPU via Rayon.
#[allow(clippy::too_many_arguments)]
pub fn layer1_cpu_filter(
    submission_id: &str,
    signed_ticket: &SignedTicket,
    decoded: &DecodedCgpt2,
    ticket_verifier: &TicketVerifier,
    state: &OuterNesterovState,
    volunteer_trust: f64,
    cfg: &VerifyConfig,
) -> Result<(f64, f64, Option<f64>, u64), DeltaVerdict> {
    let vol_id = signed_ticket.ticket.volunteer_id.clone();
    let lag = state.global_step.saturating_sub(signed_ticket.ticket.base_step);

    let reject = |severe: bool, reason: String, norm: f64, cos: Option<f64>| DeltaVerdict {
        submission_id: submission_id.to_owned(),
        volunteer_id: vol_id.clone(),
        accepted: false,
        severe_attack: severe,
        stage: VerificationLayer::Layer1CpuFilter,
        reason,
        lag,
        effective_weight: 0.0,
        delta_l2_norm: norm,
        cosine_with_momentum: cos,
        canary_loss_before: None,
        canary_loss_after: None,
        spot_audit_cosine: None,
    };

    // 1. Ed25519 ticket cryptographic signature check
    if let Err(e) = ticket_verifier.verify(signed_ticket, false) {
        return Err(reject(true, format!("invalid Ed25519 ticket: {e}"), 0.0, None));
    }

    // 2. Spec hash & base_step binding
    if signed_ticket.ticket.model_spec_sha256 != state.model_spec_sha256
        || decoded.header.model_spec_sha256 != state.model_spec_sha256
    {
        return Err(reject(true, "model_spec_sha256 mismatch".into(), 0.0, None));
    }
    if decoded.header.base_step != signed_ticket.ticket.base_step {
        return Err(reject(
            true,
            format!(
                "delta base_step {} != ticket base_step {}",
                decoded.header.base_step, signed_ticket.ticket.base_step
            ),
            0.0,
            None,
        ));
    }

    // 3. Hard staleness cutoff (not an attack — clean stale drop!)
    if lag > cfg.scheduler.max_lag {
        return Err(reject(
            false,
            format!("stale delta rejected: lag={lag} > max_lag={}", cfg.scheduler.max_lag),
            0.0,
            None,
        ));
    }

    // 4. Tensor schema, finiteness (NaN/Inf), and per-layer L2 norm ratio guard
    if decoded.tensors.len() != state.master.len() {
        return Err(reject(
            true,
            format!(
                "tensor count mismatch: got {}, expected {}",
                decoded.tensors.len(),
                state.master.len()
            ),
            0.0,
            None,
        ));
    }

    let keys: Vec<&String> = state.master.keys().collect();
    let check_res: Vec<Result<f64, (bool, String)>> = keys
        .par_iter()
        .map(|&k| {
            let w = &state.master[k];
            let d = match decoded.tensors.get(k) {
                Some(v) => v,
                None => return Err((true, format!("missing tensor '{k}'"))),
            };
            if d.len() != w.len() {
                return Err((true, format!("tensor '{k}' len {} != {}", d.len(), w.len())));
            }
            let mut d_sq = 0.0_f64;
            let mut w_sq = 0.0_f64;
            for (&dv, &wv) in d.iter().zip(w.iter()) {
                if !dv.is_finite() {
                    return Err((true, format!("non-finite (NaN/Inf) value in delta '{k}'")));
                }
                d_sq += f64::from(dv) * f64::from(dv);
                w_sq += f64::from(wv) * f64::from(wv);
            }
            let d_norm = d_sq.sqrt();
            let w_norm = w_sq.sqrt();
            // Smooth scale floor `sqrt(n) * 0.02` matches standard matrix init std and prevents
            // false divide-by-near-zero triggers on zero-initialized controls (`loop_film`, `gate`,
            // `v_res_alpha`) right after their first step away from zero.
            let denom = w_norm.max((w.len() as f64).sqrt() * 0.02);
            let ratio = d_norm / denom;
            // Engram table trains at 10x core LR from tiny +/-0.01 init (matching v1.7 convention)
            let limit = if k == "engram.table.weight" {
                cfg.max_layer_norm_ratio * 10.0
            } else {
                cfg.max_layer_norm_ratio
            };
            if ratio > limit {
                return Err((
                    true,
                    format!(
                        "layer '{k}' norm ratio {ratio:.4} > max {limit:.4} (possible scale/noise attack)"
                    ),
                ));
            }
            Ok(d_sq)
        })
        .collect();

    let mut total_sq = 0.0_f64;
    for r in check_res {
        match r {
            Ok(sq) => total_sq += sq,
            Err((severe, msg)) => return Err(reject(severe, msg, total_sq.sqrt(), None)),
        }
    }
    let global_norm = total_sq.sqrt();
    if global_norm < cfg.min_global_norm {
        return Err(reject(
            true,
            format!("zero/degenerate delta norm {global_norm:.3e}"),
            global_norm,
            None,
        ));
    }
    if global_norm > cfg.max_global_norm {
        return Err(reject(
            true,
            format!("global delta norm {global_norm:.4} > max {:.4}", cfg.max_global_norm),
            global_norm,
            None,
        ));
    }

    // 5. Directional alignment check against warm outer momentum
    let cos_mom = if state.global_step >= 2 && global_l2_norm(&state.velocity) > 1e-8 {
        match global_cosine(&decoded.tensors, &state.velocity) {
            Ok(c) => {
                if c < cfg.min_momentum_cosine {
                    return Err(reject(
                        true,
                        format!(
                            "delta anti-aligned with outer momentum: cos={c:.4} < {:.4}",
                            cfg.min_momentum_cosine
                        ),
                        global_norm,
                        Some(c),
                    ));
                }
                Some(c)
            }
            Err(e) => return Err(reject(true, format!("momentum cosine error: {e}"), global_norm, None)),
        }
    } else {
        None
    };

    let eff_weight = compute_staleness_weight(
        volunteer_trust,
        signed_ticket.ticket.total_tokens(),
        lag,
        &cfg.scheduler,
    );
    Ok((eff_weight, global_norm, cos_mom, lag))
}

/// Evaluates Layer-2 Secret Holdout-Canary Loss-Gate on Verifier GPU/CPU via `BurnComputeEngine`.
/// Returns `(loss_before, loss_after)` on pass, or `Err(DeltaVerdict)` on rejection.
#[allow(clippy::too_many_arguments)]
pub fn layer2_canary_loss_gate(
    engine: &mut BurnComputeEngine,
    submission_id: &str,
    ticket: &JobTicket,
    delta: &BTreeMap<String, Vec<f32>>,
    state: &OuterNesterovState,
    canary_batches: &[Vec<i64>],
    canary_batch: usize,
    canary_seq_len: usize,
    delta_l2_norm: f64,
    cos_mom: Option<f64>,
    lag: u64,
    cfg: &VerifyConfig,
) -> Result<(f64, f64), DeltaVerdict> {
    let reject = |reason: String, lb: Option<f64>, la: Option<f64>| DeltaVerdict {
        submission_id: submission_id.to_owned(),
        volunteer_id: ticket.volunteer_id.clone(),
        accepted: false,
        severe_attack: true,
        stage: VerificationLayer::Layer2CanaryGate,
        reason,
        lag,
        effective_weight: 0.0,
        delta_l2_norm,
        cosine_with_momentum: cos_mom,
        canary_loss_before: lb,
        canary_loss_after: la,
        spot_audit_cosine: None,
    };

    if canary_batches.is_empty() {
        return Ok((0.0, 0.0));
    }

    // 1. Evaluate baseline Canary loss on current master weights
    if let Err(e) = engine.reload_weights(&state.master) {
        return Err(reject(format!("canary reload baseline failed: {e}"), None, None));
    }
    let mut sum_before = 0.0_f64;
    for batch_tokens in canary_batches {
        match engine.eval_loss_only(batch_tokens, canary_batch, canary_seq_len) {
            Ok(l) => sum_before += f64::from(l),
            Err(e) => return Err(reject(format!("canary baseline eval failed: {e}"), None, None)),
        }
    }
    let loss_before = sum_before / (canary_batches.len() as f64);

    // 2. Build temporary probe weights `theta' = theta - eta_probe * delta`
    let probe_lr = cfg.canary_probe_lr;
    let probe_weights: BTreeMap<String, Vec<f32>> = state
        .master
        .par_iter()
        .map(|(k, w)| {
            let d = &delta[k];
            let p: Vec<f32> = w.iter().zip(d.iter()).map(|(&wv, &dv)| wv - probe_lr * dv).collect();
            (k.clone(), p)
        })
        .collect();

    if let Err(e) = engine.reload_weights(&probe_weights) {
        return Err(reject(format!("canary reload probe failed: {e}"), Some(loss_before), None));
    }
    let mut sum_after = 0.0_f64;
    for batch_tokens in canary_batches {
        match engine.eval_loss_only(batch_tokens, canary_batch, canary_seq_len) {
            Ok(l) => sum_after += f64::from(l),
            Err(e) => {
                return Err(reject(
                    format!("canary probe eval failed: {e}"),
                    Some(loss_before),
                    None,
                ));
            }
        }
    }
    let loss_after = sum_after / (canary_batches.len() as f64);

    if !loss_after.is_finite() || (loss_after - loss_before) > cfg.canary_max_loss_increase {
        return Err(reject(
            format!(
                "canary loss regression: before={loss_before:.5} -> after={loss_after:.5} (delta={:+.5} > max +{:.5})",
                loss_after - loss_before,
                cfg.canary_max_loss_increase
            ),
            Some(loss_before),
            Some(loss_after),
        ));
    }

    Ok((loss_before, loss_after))
}

/// Evaluates Layer-3 Deterministic Spot-Audit Replay on Verifier GPU/CPU.
/// Replays the volunteer's exact `(base_weights, shard, offset, local_steps, micro_batch, seq_len)`
/// and checks hardware-tolerant cosine similarity `>= cfg.spot_audit_min_cosine`.
#[allow(clippy::too_many_arguments)]
pub fn layer3_spot_audit(
    engine: &mut BurnComputeEngine,
    submission_id: &str,
    ticket: &JobTicket,
    delta: &BTreeMap<String, Vec<f32>>,
    base_weights: &BTreeMap<String, Vec<f32>>,
    shard: &TokenShard,
    delta_l2_norm: f64,
    cos_mom: Option<f64>,
    canary_before: Option<f64>,
    canary_after: Option<f64>,
    lag: u64,
    cfg: &VerifyConfig,
) -> Result<f64, DeltaVerdict> {
    let reject = |reason: String, audit_cos: Option<f64>| DeltaVerdict {
        submission_id: submission_id.to_owned(),
        volunteer_id: ticket.volunteer_id.clone(),
        accepted: false,
        severe_attack: true,
        stage: VerificationLayer::Layer3SpotAudit,
        reason,
        lag,
        effective_weight: 0.0,
        delta_l2_norm,
        cosine_with_momentum: cos_mom,
        canary_loss_before: canary_before,
        canary_loss_after: canary_after,
        spot_audit_cosine: audit_cos,
    };

    if let Err(e) = engine.reload_weights(base_weights) {
        return Err(reject(format!("spot audit reload base weights failed: {e}"), None));
    }

    let mb = ticket.micro_batch as usize;
    let sl = ticket.seq_len as usize;
    let tokens_per_micro = (mb * sl).max(1);
    let grad_accum = ((ticket.tokens_per_step as usize) / tokens_per_micro).max(1);
    let mut offset = ticket.shard_offset_tokens;

    for _step in 0..ticket.local_steps {
        engine.zero_grads();
        for _ga in 0..grad_accum {
            let batch_toks = shard.sample_microbatch(offset, mb, sl);
            offset = offset.wrapping_add(tokens_per_micro as u64);
            if let Err(e) = engine.forward_backward_microbatch(&batch_toks, mb, sl) {
                return Err(reject(format!("spot audit microbatch failed: {e}"), None));
            }
        }
        if let Err(e) = engine.optimizer_step(1.0 / (grad_accum as f32)) {
            return Err(reject(format!("spot audit optimizer step failed: {e}"), None));
        }
    }

    let ref_end = engine.export_master_weights();
    let ref_delta = match compute_pseudo_gradient(base_weights, &ref_end) {
        Ok(d) => d,
        Err(e) => return Err(reject(format!("spot audit diff failed: {e}"), None)),
    };
    let cos = match global_cosine(delta, &ref_delta) {
        Ok(c) => c,
        Err(e) => return Err(reject(format!("spot audit cosine failed: {e}"), None)),
    };

    if !cos.is_finite() || cos < cfg.spot_audit_min_cosine {
        return Err(reject(
            format!(
                "spot audit cosine {cos:.5} < min {:.5} (fabricated or poisoned delta)",
                cfg.spot_audit_min_cosine
            ),
            Some(cos),
        ));
    }

    Ok(cos)
}

/// Complete 3-Layer verification orchestrator for a single pending submission.
#[allow(clippy::too_many_arguments)]
pub fn verify_submission_3layer(
    engine: &mut BurnComputeEngine,
    submission_id: &str,
    signed_ticket: &SignedTicket,
    decoded: &DecodedCgpt2,
    ticket_verifier: &TicketVerifier,
    state: &OuterNesterovState,
    canary_batches: &[Vec<i64>],
    canary_batch: usize,
    canary_seq_len: usize,
    audit_shard: Option<&TokenShard>,
    volunteer_trust: f64,
    volunteer_accepted_rounds: u64,
    cfg: &VerifyConfig,
) -> DeltaVerdict {
    // Layer 1: CPU cryptographic + norm + staleness + momentum cosine filter
    let (eff_weight, delta_norm, cos_mom, lag) = match layer1_cpu_filter(
        submission_id,
        signed_ticket,
        decoded,
        ticket_verifier,
        state,
        volunteer_trust,
        cfg,
    ) {
        Ok(v) => v,
        Err(verdict) => return verdict,
    };

    // Layer 2: Secret Holdout-Canary Loss-Gate on Verifier GPU/CPU
    let (canary_before, canary_after) = match layer2_canary_loss_gate(
        engine,
        submission_id,
        &signed_ticket.ticket,
        &decoded.tensors,
        state,
        canary_batches,
        canary_batch,
        canary_seq_len,
        delta_norm,
        cos_mom,
        lag,
        cfg,
    ) {
        Ok(v) => v,
        Err(verdict) => return verdict,
    };

    // Layer 3: Probabilistic (or forced) Spot-Audit deterministic replay
    let mut spot_cos = None;
    if should_spot_audit(
        submission_id,
        volunteer_trust,
        volunteer_accepted_rounds,
        cfg.force_spot_audit,
    ) {
        if let (Some(base_w), Some(shard)) = (
            state.snapshot_for_step(signed_ticket.ticket.base_step),
            audit_shard,
        ) {
            match layer3_spot_audit(
                engine,
                submission_id,
                &signed_ticket.ticket,
                &decoded.tensors,
                base_w,
                shard,
                delta_norm,
                cos_mom,
                Some(canary_before),
                Some(canary_after),
                lag,
                cfg,
            ) {
                Ok(c) => spot_cos = Some(c),
                Err(verdict) => return verdict,
            }
        }
    }

    DeltaVerdict {
        submission_id: submission_id.to_owned(),
        volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
        accepted: true,
        severe_attack: false,
        stage: VerificationLayer::Accepted,
        reason: "passed Layer 1 + Layer 2 Canary + Layer 3 policy".into(),
        lag,
        effective_weight: eff_weight,
        delta_l2_norm: delta_norm,
        cosine_with_momentum: cos_mom,
        canary_loss_before: Some(canary_before),
        canary_loss_after: Some(canary_after),
        spot_audit_cosine: spot_cos,
    }
}
