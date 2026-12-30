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
    DeltaVerdict, JobTicket, ModelSpec, SignedTicket, TicketVerifier, VerificationLayer,
    WallClockSchedulerConfig, compute_staleness_weight, resolve_ticket_optim_profile,
    spot_audit_probability,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::Arc;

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
    /// Base backoff delay (seconds) after an infrastructure deferral before retry (`idea_017`).
    #[serde(default = "default_defer_backoff_secs")]
    pub defer_backoff_secs: u64,
    /// Maximum infrastructure deferrals before neutral `infra_expired` termination (`idea_017`).
    #[serde(default = "default_max_defer_retries")]
    pub max_defer_retries: u32,
}

fn default_defer_backoff_secs() -> u64 {
    5
}

fn default_max_defer_retries() -> u32 {
    10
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
            defer_backoff_secs: default_defer_backoff_secs(),
            max_defer_retries: default_max_defer_retries(),
        }
    }
}

/// Computes global L2 norm across all tensors in parallel.
pub fn global_l2_norm<V: Borrow<Vec<f32>> + Sync>(tensors: &BTreeMap<String, V>) -> f64 {
    let sq: f64 = tensors
        .par_iter()
        .map(|(_, v)| {
            let s: &[f32] = v.borrow();
            s.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
        })
        .sum();
    sq.sqrt()
}

/// Computes global cosine similarity between two tensor maps across all keys of `b` (or both).
pub fn global_cosine<V1, V2>(
    a: &BTreeMap<String, V1>,
    b: &BTreeMap<String, V2>,
) -> Result<f64>
where
    V1: Borrow<Vec<f32>> + Sync,
    V2: Borrow<Vec<f32>> + Sync,
{
    let keys: Vec<&String> = b.keys().collect();
    let (dot, na, nb) = keys
        .par_iter()
        .try_fold(
            || (0.0_f64, 0.0_f64, 0.0_f64),
            |(mut d, mut sa, mut sb), &k| -> Result<(f64, f64, f64)> {
                let va: &[f32] = a
                    .get(k)
                    .with_context(|| format!("missing tensor '{k}' in cosine LHS"))?
                    .borrow();
                let vb: &[f32] = b[k].borrow();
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
///
/// Uses **copy-on-write `Arc<Vec<f32>>` per tensor** across `master` and all `snapshots` so frozen
/// anchor weights and inactive expert slices share a SINGLE host-RAM allocation across the entire
/// snapshot retention window (solving the 178 GiB full-clone server RAM blocker on 4B-A1B MoE!).
pub struct OuterNesterovState {
    pub global_step: u64,
    pub model_spec_sha256: String,
    pub master: BTreeMap<String, Arc<Vec<f32>>>,
    /// Outer velocity allocated ONLY for active trainable keys (frozen anchor & `load_bias` omitted!).
    pub velocity: BTreeMap<String, Vec<f32>>,
    /// Frozen anchor tensor keys validated as exact-zero in Layer 1 and skipped during outer merges.
    pub frozen_keys: BTreeSet<String>,
    /// Recent master weight snapshots keyed by step for Delay Compensation, Spot-Audits & Diffs.
    snapshots: VecDeque<(u64, BTreeMap<String, Arc<Vec<f32>>>)>,
    max_snapshots: usize,
}

impl OuterNesterovState {
    pub fn new(
        initial_step: u64,
        model_spec_sha256: String,
        initial_master: BTreeMap<String, Vec<f32>>,
        max_snapshots: usize,
    ) -> Self {
        Self::new_with_frozen(
            initial_step,
            model_spec_sha256,
            initial_master,
            BTreeSet::new(),
            max_snapshots,
        )
    }

    /// Spec-aware constructor enforcing `ModelSpec::is_param_frozen` (incl. `FullAnchor` + Host Engram!).
    pub fn new_with_spec(
        initial_step: u64,
        spec: &ModelSpec,
        initial_master: BTreeMap<String, Vec<f32>>,
        max_snapshots: usize,
    ) -> Self {
        let frozen_keys: BTreeSet<String> = initial_master
            .keys()
            .filter(|k| spec.is_param_frozen(k))
            .cloned()
            .collect();
        Self::new_with_frozen(
            initial_step,
            spec.spec_sha256(),
            initial_master,
            frozen_keys,
            max_snapshots,
        )
    }

    pub fn new_with_frozen(
        initial_step: u64,
        model_spec_sha256: String,
        initial_master: BTreeMap<String, Vec<f32>>,
        frozen_keys: BTreeSet<String>,
        max_snapshots: usize,
    ) -> Self {
        let master: BTreeMap<String, Arc<Vec<f32>>> = initial_master
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let velocity: BTreeMap<String, Vec<f32>> = master
            .iter()
            .filter(|(k, _)| !frozen_keys.contains(*k) && !k.ends_with(".moe.router.load_bias"))
            .map(|(k, v)| (k.clone(), vec![0.0_f32; v.len()]))
            .collect();
        let mut snapshots = VecDeque::new();
        snapshots.push_back((initial_step, master.clone()));
        Self {
            global_step: initial_step,
            model_spec_sha256,
            master,
            velocity,
            frozen_keys,
            snapshots,
            max_snapshots: max_snapshots.max(2),
        }
    }

    pub fn snapshot_for_step(&self, step: u64) -> Option<&BTreeMap<String, Arc<Vec<f32>>>> {
        self.snapshots
            .iter()
            .rev()
            .find(|(s, _)| *s == step)
            .map(|(_, w)| w)
    }

    /// Counts distinct backing `Vec<f32>` allocations in bytes across `master` + all retained `snapshots`
    /// (verifies bounded copy-on-write host RAM across retention windows!).
    pub fn unique_snapshot_bytes(&self) -> usize {
        let mut seen: HashSet<*const Vec<f32>> = HashSet::new();
        let mut bytes = 0usize;
        let mut visit = |m: &BTreeMap<String, Arc<Vec<f32>>>| {
            for v in m.values() {
                if seen.insert(Arc::as_ptr(v)) {
                    bytes += v.len() * std::mem::size_of::<f32>();
                }
            }
        };
        visit(&self.master);
        for (_, snap) in &self.snapshots {
            visit(snap);
        }
        bytes
    }

    /// Applies one Delay-Compensated Outer-Nesterov step from accepted `(delta, base_step, weight)`
    /// tuples. Returns `(old_master_snapshot, new_global_step)`.
    ///
    /// Preserves bitwise immutability of all `frozen_keys` and selection-only `.moe.router.load_bias`
    /// tensors, and shares `Arc<Vec<f32>>` pointers for frozen/inactive tensors (zero RAM copy!).
    pub fn apply_outer_nesterov(
        &mut self,
        accepted: &[(&BTreeMap<String, Vec<f32>>, u64, f64)],
        cfg: &VerifyConfig,
    ) -> Result<(BTreeMap<String, Arc<Vec<f32>>>, u64)> {
        if accepted.is_empty() {
            bail!("apply_outer_nesterov called with zero accepted deltas");
        }
        let weight_sum: f64 = accepted.iter().map(|(_, _, w)| *w).sum();
        if weight_sum <= 0.0 || !weight_sum.is_finite() {
            bail!("invalid total aggregation weight {weight_sum}");
        }
        // Normalize contributions while preventing tiny single low-trust deltas from scaling up
        let denom = weight_sum.max(1.0);
        // O(num_tensors) pointer clone — ZERO float buffers copied!
        let old_master = self.master.clone();

        let keys: Vec<String> = self.master.keys().cloned().collect();
        let beta = cfg.outer_momentum;
        let lr = cfg.outer_lr;
        let dc_lambda = cfg.delay_comp_lambda;

        // Collect per-contribution optional base snapshots outside parallel loop
        let base_snaps: Vec<Option<&BTreeMap<String, Arc<Vec<f32>>>>> = accepted
            .iter()
            .map(|(_, base_step, _)| {
                if *base_step < self.global_step {
                    self.snapshot_for_step(*base_step)
                } else {
                    None
                }
            })
            .collect();

        let updated: Vec<Option<(String, Arc<Vec<f32>>, Vec<f32>)>> = keys
            .par_iter()
            .map(|k| {
                // Strictly skip frozen anchor tensors & selection-only load_bias (zero drift, zero copy!)
                if self.frozen_keys.contains(k) || k.ends_with(".moe.router.load_bias") {
                    return None;
                }
                let cur_w = &self.master[k];
                let cur_v = match self.velocity.get(k) {
                    Some(v) => v,
                    None => return None,
                };
                let n = cur_w.len();
                let mut g_bar = vec![0.0_f32; n];
                let mut any_active_contrib = false;

                for (idx, (delta_map, _base_step, w)) in accepted.iter().enumerate() {
                    let delta = &delta_map[k];
                    // Gate activity PER CONTRIBUTION BEFORE delay compensation (Astra `idea_002` P0 fix!):
                    // A stale worker with a wholly zero raw slice NEVER trained this expert and MUST
                    // contribute neither raw delta nor `lambda * (base - cur)` compensation!
                    if !delta.iter().any(|&x| x != 0.0) {
                        continue;
                    }
                    any_active_contrib = true;
                    let alpha = (*w / denom) as f32;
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

                // Strict no-drift invariant: skip if no worker trained this tensor OR if active
                // packets cancelled out identically (zero velocity resurrection, Arc reused!).
                if !any_active_contrib || !g_bar.iter().any(|&x| x.abs() > 1e-12) {
                    return None;
                }

                let mut next_v = vec![0.0_f32; n];
                let mut next_w = vec![0.0_f32; n];
                for j in 0..n {
                    let v_new = beta * cur_v[j] + g_bar[j];
                    let nesterov = beta * v_new + g_bar[j];
                    next_v[j] = v_new;
                    next_w[j] = cur_w[j] - lr * nesterov;
                }
                Some((k.clone(), Arc::new(next_w), next_v))
            })
            .collect();

        for item in updated.into_iter().flatten() {
            let (k, next_w, next_v) = item;
            self.master.insert(k.clone(), next_w);
            self.velocity.insert(k, next_v);
        }

        self.global_step += 1;
        // O(num_tensors) Arc::clone — unchanged/frozen tensors take ZERO extra RAM!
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
            let must_be_zero = state.frozen_keys.contains(k) || k.ends_with(".moe.router.load_bias");
            let mut d_sq = 0.0_f64;
            let mut w_sq = 0.0_f64;
            for (&dv, &wv) in d.iter().zip(w.iter()) {
                if !dv.is_finite() {
                    return Err((true, format!("non-finite (NaN/Inf) value in delta '{k}'")));
                }
                if must_be_zero && dv != 0.0 {
                    return Err((
                        true,
                        format!("immutable/selection-only tensor '{k}' modified in delta (val={dv:.3e})"),
                    ));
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

    // 2. Build temporary probe weights `theta' = theta - eta_probe * delta` (zero-copy Arc for frozen/selection keys!)
    let probe_lr = cfg.canary_probe_lr;
    let probe_weights: BTreeMap<String, Arc<Vec<f32>>> = state
        .master
        .par_iter()
        .map(|(k, w)| {
            if state.frozen_keys.contains(k) || k.ends_with(".moe.router.load_bias") {
                return (k.clone(), Arc::clone(w));
            }
            let d = &delta[k];
            let p: Vec<f32> = w.iter().zip(d.iter()).map(|(&wv, &dv)| wv - probe_lr * dv).collect();
            (k.clone(), Arc::new(p))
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

/// Outcome of a Layer-3 deterministic Spot-Audit replay (Astra `idea_016`).
#[derive(Debug, Clone)]
pub enum Layer3AuditOutcome {
    /// Completed `H` committed updates with finite cosine `>= spot_audit_min_cosine`.
    Passed(f64),
    /// Completed `H` committed updates, but cosine failed `< spot_audit_min_cosine` (severe attack).
    Rejected(DeltaVerdict),
    /// Infrastructure or comparability failure (missing shard/snapshot, reload/compute error, or
    /// exhausted overflow retries). MUST NEVER accept and MUST NEVER penalize volunteer trust.
    Deferred(String),
}

/// Outcome of the complete 3-layer submission verification pipeline (Astra `idea_016`).
#[derive(Debug, Clone)]
pub enum VerifySubmissionOutcome {
    /// Terminal verdict (accepted or rejected) ready to commit to `cg-coord`.
    Verdict(DeltaVerdict),
    /// Non-terminal audit deferral: do NOT merge, do NOT credit tokens, do NOT alter volunteer
    /// trust or rejection counters; leave pending for retry on recovery.
    Deferred {
        submission_id: String,
        volunteer_id: String,
        reason: String,
        /// True when this submission was selected for Layer-3 Spot-Audit (must persist `audit_required = 1`).
        audit_required: bool,
    },
}

/// Evaluates Layer-3 Deterministic Spot-Audit Replay on Verifier GPU/CPU (Astra `idea_016` hardened).
/// Replays the volunteer's exact `(base_weights, shard, offset, local_steps, micro_batch, seq_len)`,
/// enforces `H` committed updates with the same bounded overflow-rewind policy as `cg-client`,
/// separates infrastructure/incomparability failures into `Layer3AuditOutcome::Deferred`, and checks
/// hardware-tolerant cosine similarity `>= cfg.spot_audit_min_cosine`.
#[allow(clippy::too_many_arguments)]
pub fn layer3_spot_audit_checked<V: Borrow<Vec<f32>> + Sync>(
    engine: &mut BurnComputeEngine,
    submission_id: &str,
    ticket: &JobTicket,
    delta: &BTreeMap<String, Vec<f32>>,
    base_weights: &BTreeMap<String, V>,
    shard: &TokenShard,
    delta_l2_norm: f64,
    cos_mom: Option<f64>,
    canary_before: Option<f64>,
    canary_after: Option<f64>,
    lag: u64,
    cfg: &VerifyConfig,
) -> Layer3AuditOutcome {
    let reject_severe = |reason: String, audit_cos: Option<f64>| {
        Layer3AuditOutcome::Rejected(DeltaVerdict {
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
        })
    };

    let geom = match ticket.validate_lease_geometry() {
        Ok(g) => g,
        Err(e) => {
            return Layer3AuditOutcome::Deferred(format!(
                "spot audit invalid lease geometry (deferred fail-closed): {e}"
            ));
        }
    };

    if let Err(e) = engine.reload_weights(base_weights) {
        return Layer3AuditOutcome::Deferred(format!("spot audit reload base weights failed: {e}"));
    }

    let mb = geom.micro_batch;
    let sl = geom.seq_len;
    let tokens_per_micro = geom.tokens_per_micro;
    let grad_accum = geom.grad_accum;
    let mut offset = ticket.shard_offset_tokens;
    let mut committed_updates = 0u32;
    const MAX_OVERFLOW_RETRIES: usize = 4;

    for step_i in 0..ticket.local_steps {
        let step_start_offset = offset;
        let mut retries = 0usize;
        loop {
            offset = step_start_offset;
            engine.zero_grads();
            for _ga in 0..grad_accum {
                let batch_toks = shard.sample_microbatch(offset, mb, sl);
                offset = offset.wrapping_add(tokens_per_micro);
                if let Err(e) = engine.forward_backward_microbatch(&batch_toks, mb, sl) {
                    return Layer3AuditOutcome::Deferred(format!(
                        "spot audit microbatch failed on step {}: {e}",
                        step_i + 1
                    ));
                }
            }
            match engine.optimizer_step(1.0 / (grad_accum as f32)) {
                Ok(rep) if !rep.skipped_overflow => {
                    committed_updates += 1;
                    break;
                }
                Ok(_) => {
                    retries += 1;
                    if retries > MAX_OVERFLOW_RETRIES {
                        return Layer3AuditOutcome::Deferred(format!(
                            "spot audit step {}/{} skipped optimizer update on overflow {} times (incomparable replay)",
                            step_i + 1,
                            ticket.local_steps,
                            retries
                        ));
                    }
                }
                Err(e) => {
                    return Layer3AuditOutcome::Deferred(format!(
                        "spot audit optimizer step failed on step {}: {e}",
                        step_i + 1
                    ));
                }
            }
        }
    }

    if committed_updates != ticket.local_steps {
        return Layer3AuditOutcome::Deferred(format!(
            "spot audit committed {committed_updates} updates != expected {}",
            ticket.local_steps
        ));
    }

    let ref_end = engine.export_master_weights();
    let ref_delta = match compute_pseudo_gradient(base_weights, &ref_end) {
        Ok(d) => d,
        Err(e) => return Layer3AuditOutcome::Deferred(format!("spot audit diff failed: {e}")),
    };
    let cos = match global_cosine(delta, &ref_delta) {
        Ok(c) => c,
        Err(e) => return Layer3AuditOutcome::Deferred(format!("spot audit cosine failed: {e}")),
    };

    if !cos.is_finite() || cos < cfg.spot_audit_min_cosine {
        return reject_severe(
            format!(
                "spot audit cosine {cos:.5} < min {:.5} (fabricated or poisoned delta)",
                cfg.spot_audit_min_cosine
            ),
            Some(cos),
        );
    }

    Layer3AuditOutcome::Passed(cos)
}

/// Backward-compatible wrapper over [`layer3_spot_audit_checked`].
/// Maps infrastructure deferrals to a non-accepted, non-severe verdict (`severe_attack: false`).
#[allow(clippy::too_many_arguments)]
pub fn layer3_spot_audit<V: Borrow<Vec<f32>> + Sync>(
    engine: &mut BurnComputeEngine,
    submission_id: &str,
    ticket: &JobTicket,
    delta: &BTreeMap<String, Vec<f32>>,
    base_weights: &BTreeMap<String, V>,
    shard: &TokenShard,
    delta_l2_norm: f64,
    cos_mom: Option<f64>,
    canary_before: Option<f64>,
    canary_after: Option<f64>,
    lag: u64,
    cfg: &VerifyConfig,
) -> Result<f64, DeltaVerdict> {
    match layer3_spot_audit_checked(
        engine,
        submission_id,
        ticket,
        delta,
        base_weights,
        shard,
        delta_l2_norm,
        cos_mom,
        canary_before,
        canary_after,
        lag,
        cfg,
    ) {
        Layer3AuditOutcome::Passed(cos) => Ok(cos),
        Layer3AuditOutcome::Rejected(v) => Err(v),
        Layer3AuditOutcome::Deferred(reason) => Err(DeltaVerdict {
            submission_id: submission_id.to_owned(),
            volunteer_id: ticket.volunteer_id.clone(),
            accepted: false,
            severe_attack: false,
            stage: VerificationLayer::Layer3SpotAudit,
            reason,
            lag,
            effective_weight: 0.0,
            delta_l2_norm,
            cosine_with_momentum: cos_mom,
            canary_loss_before: canary_before,
            canary_loss_after: canary_after,
            spot_audit_cosine: None,
        }),
    }
}

/// Complete 3-Layer verification orchestrator with fail-closed selected Layer-3 deferral,
/// persisted `audit_required`, neutral `infra_expired` aging, strict lease geometry (`idea_019`),
/// and fail-closed signed `inner_optim_profile` validation.
#[allow(clippy::too_many_arguments)]
pub fn verify_submission_3layer_with_policy(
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
    persisted_audit_required: bool,
    prior_defer_count: u32,
    cfg: &VerifyConfig,
) -> VerifySubmissionOutcome {
    let lag_now = state
        .global_step
        .saturating_sub(signed_ticket.ticket.base_step);

    // 0a. Authenticate Ed25519 ticket signature FIRST so tampered tickets always trigger Layer-1 severe reject!
    if let Err(e) = ticket_verifier.verify(signed_ticket, false) {
        return VerifySubmissionOutcome::Verdict(DeltaVerdict {
            submission_id: submission_id.to_owned(),
            volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
            accepted: false,
            severe_attack: true,
            stage: VerificationLayer::Layer1CpuFilter,
            reason: format!("invalid Ed25519 ticket: {e}"),
            lag: lag_now,
            effective_weight: 0.0,
            delta_l2_norm: 0.0,
            cosine_with_momentum: None,
            canary_loss_before: None,
            canary_loss_after: None,
            spot_audit_cosine: None,
        });
    }

    // 0b. Neutral `infra_expired` protection (Astra `idea_017`): if a previously deferred submission
    // aged past `max_lag` or exhausted bounded infra retries, close it neutrally (zero merge,
    // zero token credit, zero volunteer trust penalty!).
    if prior_defer_count > 0
        && (lag_now > cfg.scheduler.max_lag || prior_defer_count >= cfg.max_defer_retries)
    {
        return VerifySubmissionOutcome::Verdict(DeltaVerdict {
            submission_id: submission_id.to_owned(),
            volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
            accepted: false,
            severe_attack: false,
            stage: VerificationLayer::InfraExpired,
            reason: format!(
                "deferred submission neutrally expired after {prior_defer_count} infra deferrals (lag={lag_now}, max_lag={})",
                cfg.scheduler.max_lag
            ),
            lag: lag_now,
            effective_weight: 0.0,
            delta_l2_norm: 0.0,
            cosine_with_momentum: None,
            canary_loss_before: None,
            canary_loss_after: None,
            spot_audit_cosine: None,
        });
    }

    // 0c. Strict lease geometry check (`idea_019`): malformed coordinator-signed geometry must never
    // credit mismatched tokens or penalize an honest volunteer!
    if let Err(e) = signed_ticket.ticket.validate_lease_geometry() {
        return VerifySubmissionOutcome::Verdict(DeltaVerdict {
            submission_id: submission_id.to_owned(),
            volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
            accepted: false,
            severe_attack: false,
            stage: VerificationLayer::InfraExpired,
            reason: format!("invalid signed lease geometry (neutral fail-closed): {e}"),
            lag: lag_now,
            effective_weight: 0.0,
            delta_l2_norm: 0.0,
            cosine_with_momentum: None,
            canary_loss_before: None,
            canary_loss_after: None,
            spot_audit_cosine: None,
        });
    }

    // 0d. Signed `inner_optim_profile` fail-closed registry & verifier engine compatibility check BEFORE scoring!
    let resolved_profile =
        match resolve_ticket_optim_profile(signed_ticket.ticket.inner_optim_profile.as_deref()) {
            Ok(p) => p,
            Err(e) => {
                return VerifySubmissionOutcome::Deferred {
                    submission_id: submission_id.to_owned(),
                    volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
                    reason: format!("unrecognized signed inner_optim_profile (fail-closed): {e}"),
                    audit_required: persisted_audit_required,
                };
            }
        };
    let active_engine_profile = engine.active_optim_profile_id();
    if active_engine_profile != resolved_profile.id {
        return VerifySubmissionOutcome::Deferred {
            submission_id: submission_id.to_owned(),
            volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
            reason: format!(
                "verifier inner_optim_profile mismatch (fail-closed): ticket requires '{}', verifier active '{}'",
                resolved_profile.id, active_engine_profile
            ),
            audit_required: persisted_audit_required,
        };
    }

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
        Err(verdict) => return VerifySubmissionOutcome::Verdict(verdict),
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
        Err(verdict) => return VerifySubmissionOutcome::Verdict(verdict),
    };

    // Layer 3: Probabilistic (or persisted/forced) Spot-Audit deterministic replay — strictly fail-closed!
    let mut spot_cos = None;
    let selected_audit = persisted_audit_required
        || should_spot_audit(
            submission_id,
            volunteer_trust,
            volunteer_accepted_rounds,
            cfg.force_spot_audit,
        );
    if selected_audit {
        let Some(base_w) = state.snapshot_for_step(signed_ticket.ticket.base_step) else {
            return VerifySubmissionOutcome::Deferred {
                submission_id: submission_id.to_owned(),
                volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
                reason: format!(
                    "selected Layer-3 spot audit missing base_step {} snapshot (deferred fail-closed)",
                    signed_ticket.ticket.base_step
                ),
                audit_required: true,
            };
        };
        let Some(shard) = audit_shard else {
            return VerifySubmissionOutcome::Deferred {
                submission_id: submission_id.to_owned(),
                volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
                reason: format!(
                    "selected Layer-3 spot audit missing/unreadable shard '{}' (deferred fail-closed)",
                    signed_ticket.ticket.shard_key
                ),
                audit_required: true,
            };
        };
        match layer3_spot_audit_checked(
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
            Layer3AuditOutcome::Passed(c) => spot_cos = Some(c),
            Layer3AuditOutcome::Rejected(verdict) => {
                return VerifySubmissionOutcome::Verdict(verdict);
            }
            Layer3AuditOutcome::Deferred(reason) => {
                return VerifySubmissionOutcome::Deferred {
                    submission_id: submission_id.to_owned(),
                    volunteer_id: signed_ticket.ticket.volunteer_id.clone(),
                    reason,
                    audit_required: true,
                };
            }
        }
    }

    debug_assert!(!selected_audit || spot_cos.is_some());
    VerifySubmissionOutcome::Verdict(DeltaVerdict {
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
    })
}

/// Complete 3-Layer verification orchestrator with fail-closed selected Layer-3 deferral
/// (Astra `idea_016`): convenience wrapper with `persisted_audit_required = false, prior_defer_count = 0`.
#[allow(clippy::too_many_arguments)]
pub fn verify_submission_3layer_checked(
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
) -> VerifySubmissionOutcome {
    verify_submission_3layer_with_policy(
        engine,
        submission_id,
        signed_ticket,
        decoded,
        ticket_verifier,
        state,
        canary_batches,
        canary_batch,
        canary_seq_len,
        audit_shard,
        volunteer_trust,
        volunteer_accepted_rounds,
        false,
        0,
        cfg,
    )
}

/// Complete 3-Layer verification orchestrator (fail-closed wrapper over [`verify_submission_3layer_checked`]).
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
    match verify_submission_3layer_checked(
        engine,
        submission_id,
        signed_ticket,
        decoded,
        ticket_verifier,
        state,
        canary_batches,
        canary_batch,
        canary_seq_len,
        audit_shard,
        volunteer_trust,
        volunteer_accepted_rounds,
        cfg,
    ) {
        VerifySubmissionOutcome::Verdict(v) => v,
        VerifySubmissionOutcome::Deferred {
            submission_id,
            volunteer_id,
            reason,
            ..
        } => DeltaVerdict {
            submission_id,
            volunteer_id,
            accepted: false,
            severe_attack: false,
            stage: VerificationLayer::Layer3SpotAudit,
            reason,
            lag: state
                .global_step
                .saturating_sub(signed_ticket.ticket.base_step),
            effective_weight: 0.0,
            delta_l2_norm: 0.0,
            cosine_with_momentum: None,
            canary_loss_before: None,
            canary_loss_after: None,
            spot_audit_cosine: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_nesterov_full_anchor_freeze_survives_two_merges_and_shares_arc_snapshots() {
        // Astra Preflight D & E:
        // 1. Frozen anchor tensors (incl. engram.table.weight) stay bitwise untouched across 2 merges
        //    even if an inactive expert had non-zero velocity or zero delta!
        // 2. Snapshot retention window shares Arc<Vec<f32>> for frozen & inactive tensors -> bounded RAM!
        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut init = BTreeMap::new();
        init.insert("embed_tokens.weight".into(), vec![0.123_f32; 4096]);
        init.insert("entry_blocks.0.q_proj.weight".into(), vec![-0.456_f32; 4096]);
        init.insert("engram.table.weight".into(), vec![0.0789_f32; 4096]);
        init.insert("core_blocks.0.moe.experts.0.down_proj.weight".into(), vec![0.0_f32; 256]);
        init.insert("core_blocks.0.moe.experts.1.down_proj.weight".into(), vec![0.5_f32; 256]);
        init.insert("core_blocks.0.moe.router.load_bias".into(), vec![0.25_f32; 4]);

        let mut state = OuterNesterovState::new_with_spec(0, &spec, init.clone(), 8);
        assert!(state.frozen_keys.contains("embed_tokens.weight"));
        assert!(state.frozen_keys.contains("entry_blocks.0.q_proj.weight"));
        assert!(state.frozen_keys.contains("engram.table.weight"));
        assert!(!state.frozen_keys.contains("core_blocks.0.moe.experts.0.down_proj.weight"));
        assert!(!state.velocity.contains_key("embed_tokens.weight"));
        assert!(!state.velocity.contains_key("engram.table.weight"));
        assert!(!state.velocity.contains_key("core_blocks.0.moe.router.load_bias"));

        // Inject nonzero velocity on expert 1 to prove zero-delta does NOT resurrect/drift it!
        state
            .velocity
            .get_mut("core_blocks.0.moe.experts.1.down_proj.weight")
            .unwrap()
            .fill(0.9_f32);

        let anchor_ptr_before = Arc::as_ptr(&state.master["embed_tokens.weight"]);
        let engram_ptr_before = Arc::as_ptr(&state.master["engram.table.weight"]);
        let e1_before = (*state.master["core_blocks.0.moe.experts.1.down_proj.weight"]).clone();
        let bytes_step0 = state.unique_snapshot_bytes();

        let cfg = VerifyConfig::default();
        // Run 6 merges touching ONLY expert 0 (crossing retention updates!)
        for step in 0..6u64 {
            let mut d = BTreeMap::new();
            for (k, v) in &init {
                d.insert(k.clone(), vec![0.0_f32; v.len()]);
            }
            d.get_mut("core_blocks.0.moe.experts.0.down_proj.weight")
                .unwrap()
                .fill(0.01_f32 * ((step + 1) as f32));
            let (_old, new_step) = state.apply_outer_nesterov(&[(&d, step, 1.0)], &cfg).unwrap();
            assert_eq!(new_step, step + 1);
        }

        // Frozen anchor & Engram MUST share exact same Arc pointer (ZERO RAM duplicated across 7 snapshots!)
        assert_eq!(Arc::as_ptr(&state.master["embed_tokens.weight"]), anchor_ptr_before);
        assert_eq!(Arc::as_ptr(&state.master["engram.table.weight"]), engram_ptr_before);
        assert_eq!(*state.master["engram.table.weight"], init["engram.table.weight"]);
        // Inactive expert 1 MUST stay bitwise identical despite nonzero velocity!
        assert_eq!(*state.master["core_blocks.0.moe.experts.1.down_proj.weight"], e1_before);
        // Selection-only load_bias MUST stay bitwise identical!
        assert_eq!(*state.master["core_blocks.0.moe.router.load_bias"], init["core_blocks.0.moe.router.load_bias"]);
        // Active expert 0 MUST have moved!
        assert_ne!(*state.master["core_blocks.0.moe.experts.0.down_proj.weight"], init["core_blocks.0.moe.experts.0.down_proj.weight"]);
        // Unique snapshot RAM growth MUST be strictly bounded to ONLY the 6 versions of expert 0 (6 * 256 * 4 = 6144 B)!
        assert_eq!(state.unique_snapshot_bytes() - bytes_step0, 6 * 256 * 4);
    }

    #[test]
    fn stale_zero_expert_packet_never_wakes_velocity_via_delay_comp_and_cancellation_stays_exact() {
        // Astra `idea_002` exact P0 falsifier:
        // 1. Step 0->1: Worker A submits E=+0.01 (base_step=0) -> v1=0.01, w1=-0.0133.
        // 2. Step 1->2: Stale Worker B (base_step=0, lag=1!) submits E=0.0, F=+0.01.
        //    Expert E MUST NOT move via `lambda * (base_w - cur_w)` AND keeps exact weights,
        //    velocity, and Arc pointer!
        // 3. Step 2->3: Two active workers submit exact opposing +d and -d on E -> exact zero drift!
        // 4. Step 3->4: Worker reactivates E (even with missing old base snapshot) -> updates cleanly!
        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut init = BTreeMap::new();
        let k_e = "core_blocks.0.moe.experts.0.down_proj.weight".to_owned();
        let k_f = "core_blocks.0.moe.experts.1.down_proj.weight".to_owned();
        init.insert(k_e.clone(), vec![0.0_f32; 64]);
        init.insert(k_f.clone(), vec![0.0_f32; 64]);
        init.insert("core_blocks.0.moe.router.load_bias".into(), vec![0.1_f32; 4]);

        let mut state = OuterNesterovState::new_with_spec(0, &spec, init.clone(), 3);
        let cfg = VerifyConfig::default(); // eta=0.7, beta=0.9, lambda=0.05

        // Step 0 -> 1: Worker A updates E=+0.01
        let mut d1 = BTreeMap::new();
        d1.insert(k_e.clone(), vec![0.01_f32; 64]);
        d1.insert(k_f.clone(), vec![0.0_f32; 64]);
        d1.insert("core_blocks.0.moe.router.load_bias".into(), vec![0.0_f32; 4]);
        state.apply_outer_nesterov(&[(&d1, 0, 1.0)], &cfg).unwrap();
        let w_e1 = (*state.master[&k_e]).clone();
        let v_e1 = state.velocity[&k_e].clone();
        let ptr_e1 = Arc::as_ptr(&state.master[&k_e]);
        assert!((w_e1[0] - (-0.0133)).abs() < 1e-6);

        // Step 1 -> 2: Stale Worker B (base_step=0, lag=1!) submits E=0.0, F=+0.01!
        let mut d2 = BTreeMap::new();
        d2.insert(k_e.clone(), vec![0.0_f32; 64]);
        d2.insert(k_f.clone(), vec![0.01_f32; 64]);
        d2.insert("core_blocks.0.moe.router.load_bias".into(), vec![0.0_f32; 4]);
        state.apply_outer_nesterov(&[(&d2, 0, 1.0)], &cfg).unwrap();
        assert_eq!(*state.master[&k_e], w_e1, "Stale zero packet moved inactive expert E via DC!");
        assert_eq!(state.velocity[&k_e], v_e1, "Stale zero packet mutated inactive expert E velocity!");
        assert_eq!(Arc::as_ptr(&state.master[&k_e]), ptr_e1, "Stale zero packet broke Arc sharing!");
        assert!((state.master[&k_f][0] - (-0.0133)).abs() < 1e-6);

        // Step 2 -> 3: Exact opposing cancellation +d and -d on E (fresh base_step=2) -> zero drift!
        let mut d3a = d2.clone();
        d3a.insert(k_e.clone(), vec![0.02_f32; 64]);
        d3a.insert(k_f.clone(), vec![0.0_f32; 64]);
        let mut d3b = d2.clone();
        d3b.insert(k_e.clone(), vec![-0.02_f32; 64]);
        d3b.insert(k_f.clone(), vec![0.01_f32; 64]);
        state
            .apply_outer_nesterov(&[(&d3a, 2, 1.0), (&d3b, 2, 1.0)], &cfg)
            .unwrap();
        assert_eq!(*state.master[&k_e], w_e1, "Exact opposing cancellation moved E!");
        assert_eq!(state.velocity[&k_e], v_e1, "Exact opposing cancellation mutated E velocity!");
        assert_eq!(Arc::as_ptr(&state.master[&k_e]), ptr_e1);

        // Step 3 -> 4: Reactivation on E with evicted/missing base_step=0 -> updates cleanly!
        assert!(state.snapshot_for_step(0).is_none());
        let mut d4 = d1.clone();
        d4.insert(k_e.clone(), vec![0.005_f32; 64]);
        state.apply_outer_nesterov(&[(&d4, 0, 1.0)], &cfg).unwrap();
        assert_ne!(*state.master[&k_e], w_e1, "Reactivated expert E failed to update!");
    }

    #[test]
    fn layer3_spot_audit_muon_normuon_parity_and_mismatch_falsifier() {
        // Real R9700 bug falsifier: if a volunteer trains with local Muon/NorMuon while the
        // verifier runs default AdamW, Layer-3 Spot-Audit rejects honest work (cos ~0.51 < 0.95).
        // When both worker and verifier share the same inner optimizer family, cos >= 0.9999!
        use cg_engine::{BackendChoice, HostOptimMode, PrecisionMode};
        use cg_proto::JobTicket;

        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut worker = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            42,
        )
        .unwrap();
        let base_weights = worker.export_master_weights();

        let mut verifier = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            99,
        )
        .unwrap();

        let shard = TokenShard::synthetic_structured(spec.vocab_size as u32, 1024, 137, "spot-muon").unwrap();
        let ticket = JobTicket {
            ticket_id: "t-muon-audit".into(),
            volunteer_id: "vol-muon".into(),
            base_step: 0,
            model_spec_sha256: spec.spec_sha256(),
            shard_key: "shards/t.cgs1".into(),
            shard_offset_tokens: 0,
            local_steps: 2,
            micro_batch: 2,
            seq_len: 16,
            tokens_per_step: 64,
            seed: 42,
            upload_key: "deltas/t-muon-audit.cgpt2".into(),
            issued_at_unix: 1,
            expires_at_unix: 999999,
            inner_optim_profile: None,
        };
        let cfg = VerifyConfig::default();

        for mode in [HostOptimMode::Muon, HostOptimMode::NorMuon] {
            worker.set_optimizer_mode(mode, None, None);
            worker.reload_weights(&base_weights).unwrap();
            let mut offset = ticket.shard_offset_tokens;
            for _ in 0..ticket.local_steps {
                worker.zero_grads();
                for _ in 0..2 {
                    let batch = shard.sample_microbatch(offset, 2, 16);
                    offset += 32;
                    worker.forward_backward_microbatch(&batch, 2, 16).unwrap();
                }
                worker.optimizer_step(0.5).unwrap();
            }
            let end_w = worker.export_master_weights();
            let delta = compute_pseudo_gradient(&base_weights, &end_w).unwrap();

            // Mismatched verifier (AdamW) MUST reject with low cosine!
            verifier.set_optimizer_mode(HostOptimMode::AdamW, None, None);
            let bad = layer3_spot_audit(
                &mut verifier,
                "sub-mismatch",
                &ticket,
                &delta,
                &base_weights,
                &shard,
                1.0,
                None,
                None,
                None,
                0,
                &cfg,
            )
            .expect_err("AdamW verifier must not match Muon/NorMuon delta");
            assert!(
                bad.spot_audit_cosine.unwrap_or(1.0) < 0.95,
                "expected low cosine on AdamW vs {mode:?}, got {:?}",
                bad.spot_audit_cosine
            );

            // Matched verifier (same Muon/NorMuon mode) MUST pass with cos >= 0.9999!
            verifier.set_optimizer_mode(mode, None, None);
            let cos = layer3_spot_audit(
                &mut verifier,
                "sub-match",
                &ticket,
                &delta,
                &base_weights,
                &shard,
                1.0,
                None,
                None,
                None,
                0,
                &cfg,
            )
            .expect("matched Muon/NorMuon verifier must pass Layer-3 Spot-Audit");
            assert!(cos >= 0.9999, "expected cos >= 0.9999 for {mode:?}, got {cos}");
        }
    }

    #[test]
    fn idea016_selected_audit_missing_inputs_defer_fail_closed_and_unselected_accepts() {
        use cg_codec::{Cgpt2EncodeConfig, decode_cgpt2, encode_cgpt2};
        use cg_engine::{BackendChoice, HostOptimMode, PrecisionMode};
        use cg_proto::{JobTicket, TicketSigner};

        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut worker = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            42,
        )
        .unwrap();
        worker.set_optimizer_mode(HostOptimMode::NorMuon, None, None);
        let base_weights = worker.export_master_weights();

        let mut verifier = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            99,
        )
        .unwrap();
        verifier.set_optimizer_mode(HostOptimMode::NorMuon, None, None);

        let shard = TokenShard::synthetic_structured(spec.vocab_size as u32, 1024, 137, "i16-train").unwrap();
        let canary = TokenShard::synthetic_structured(spec.vocab_size as u32, 256, 999, "i16-canary").unwrap();
        let canary_batches = vec![canary.sample_microbatch(0, 2, 16)];

        let signer = TicketSigner::generate();
        let ticket_verifier = signer.verifier();
        let ticket = JobTicket {
            ticket_id: "t-i16".into(),
            volunteer_id: "vol-i16".into(),
            base_step: 0,
            model_spec_sha256: spec.spec_sha256(),
            shard_key: "shards/i16.cgs1".into(),
            shard_offset_tokens: 0,
            local_steps: 2,
            micro_batch: 2,
            seq_len: 16,
            tokens_per_step: 64,
            seed: 42,
            upload_key: "deltas/t-i16.cgpt2".into(),
            issued_at_unix: 1,
            expires_at_unix: 9999999999,
            inner_optim_profile: Some(cg_proto::PROFILE_NORMUON_NS5_FRESH_V1.id.into()),
        };
        let signed = signer.sign(ticket.clone()).unwrap();

        worker.reload_weights(&base_weights).unwrap();
        let mut offset = 0u64;
        for _ in 0..ticket.local_steps {
            worker.zero_grads();
            for _ in 0..2 {
                let b = shard.sample_microbatch(offset, 2, 16);
                offset += 32;
                worker.forward_backward_microbatch(&b, 2, 16).unwrap();
            }
            worker.optimizer_step(0.5).unwrap();
        }
        let end_w = worker.export_master_weights();
        let delta = compute_pseudo_gradient(&base_weights, &end_w).unwrap();
        let blob = encode_cgpt2(
            &delta,
            0,
            0,
            &spec.spec_sha256(),
            Cgpt2EncodeConfig::default(),
        )
        .unwrap();
        let decoded = decode_cgpt2(&blob).unwrap();

        let state = OuterNesterovState::new_with_spec(0, &spec, base_weights.clone(), 4);
        let mut cfg = VerifyConfig::default();
        cfg.canary_max_loss_increase = 1.0;
        cfg.force_spot_audit = true;

        // 1. Forced audit + missing shard => MUST defer fail-closed (NEVER accept, NEVER severe!)
        match verify_submission_3layer_checked(
            &mut verifier,
            "sub-missing-shard",
            &signed,
            &decoded,
            &ticket_verifier,
            &state,
            &canary_batches,
            2,
            16,
            None,
            1.0,
            50,
            &cfg,
        ) {
            VerifySubmissionOutcome::Deferred { reason, .. } => {
                assert!(reason.contains("missing/unreadable shard"), "got {reason}");
            }
            VerifySubmissionOutcome::Verdict(v) => {
                panic!("selected audit without shard must defer fail-closed, got verdict: {v:?}");
            }
        }

        // 2. Forced audit + missing base_step snapshot => MUST defer fail-closed!
        let mut evicted_state = OuterNesterovState::new_with_spec(0, &spec, base_weights.clone(), 4);
        evicted_state.snapshots.clear();
        match verify_submission_3layer_checked(
            &mut verifier,
            "sub-missing-snap",
            &signed,
            &decoded,
            &ticket_verifier,
            &evicted_state,
            &canary_batches,
            2,
            16,
            Some(&shard),
            1.0,
            50,
            &cfg,
        ) {
            VerifySubmissionOutcome::Deferred { reason, .. } => {
                assert!(reason.contains("missing base_step"), "got {reason}");
            }
            VerifySubmissionOutcome::Verdict(v) => {
                panic!("selected audit without snapshot must defer fail-closed, got verdict: {v:?}");
            }
        }

        // 3. Recovery: provide shard + snapshot => MUST complete with finite passing cosine!
        match verify_submission_3layer_checked(
            &mut verifier,
            "sub-recovered",
            &signed,
            &decoded,
            &ticket_verifier,
            &state,
            &canary_batches,
            2,
            16,
            Some(&shard),
            1.0,
            50,
            &cfg,
        ) {
            VerifySubmissionOutcome::Verdict(v) => {
                assert!(v.accepted, "recovered audit must accept: {v:?}");
                let cos = v.spot_audit_cosine.expect("forced audit must record cosine");
                assert!(cos.is_finite() && cos >= cfg.spot_audit_min_cosine, "cos={cos}");
            }
            VerifySubmissionOutcome::Deferred { reason, .. } => {
                panic!("recovered valid audit unexpectedly deferred: {reason}");
            }
        }

        // 4. Unselected control (force=false, find an unselected submission_id) => accepts with None cosine!
        cfg.force_spot_audit = false;
        let unselected_id = (0..1000)
            .map(|i| format!("sub-unsel-{i}"))
            .find(|id| !should_spot_audit(id, 1.0, 50, false))
            .expect("must find unselected submission id");
        match verify_submission_3layer_checked(
            &mut verifier,
            &unselected_id,
            &signed,
            &decoded,
            &ticket_verifier,
            &state,
            &canary_batches,
            2,
            16,
            None,
            1.0,
            50,
            &cfg,
        ) {
            VerifySubmissionOutcome::Verdict(v) => {
                assert!(v.accepted, "unselected valid submission must accept");
                assert!(v.spot_audit_cosine.is_none(), "unselected submission must not audit");
            }
            VerifySubmissionOutcome::Deferred { reason, .. } => {
                panic!("unselected control unexpectedly deferred: {reason}");
            }
        }
    }

    #[test]
    fn idea016_spot_audit_defers_on_repeated_skipped_overflow_instead_of_partial_h() {
        use cg_engine::{BackendChoice, GradScaler, PrecisionMode};
        use cg_proto::JobTicket;

        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut verifier = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            77,
        )
        .unwrap();
        let base_weights = verifier.export_master_weights();
        // Force a non-finite weight in base_weights so every microbatch gradient overflows GradScaler!
        let mut bad_base = base_weights.clone();
        bad_base
            .get_mut("core_blocks.0.moe.experts.0.down_proj.weight")
            .unwrap()[0] = f32::NAN;
        verifier.set_grad_scaler(GradScaler::for_precision(PrecisionMode::F16));

        let shard = TokenShard::synthetic_structured(spec.vocab_size as u32, 512, 137, "i16-ovf").unwrap();
        let ticket = JobTicket {
            ticket_id: "t-ovf".into(),
            volunteer_id: "vol-ovf".into(),
            base_step: 0,
            model_spec_sha256: spec.spec_sha256(),
            shard_key: "shards/ovf.cgs1".into(),
            shard_offset_tokens: 0,
            local_steps: 2,
            micro_batch: 2,
            seq_len: 16,
            tokens_per_step: 64,
            seed: 42,
            upload_key: "deltas/t-ovf.cgpt2".into(),
            issued_at_unix: 1,
            expires_at_unix: 9999999999,
            inner_optim_profile: None,
        };
        let zero_delta: BTreeMap<String, Vec<f32>> = base_weights
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0_f32; v.len()]))
            .collect();
        let cfg = VerifyConfig::default();

        match layer3_spot_audit_checked(
            &mut verifier,
            "sub-ovf",
            &ticket,
            &zero_delta,
            &bad_base,
            &shard,
            1.0,
            None,
            None,
            None,
            0,
            &cfg,
        ) {
            Layer3AuditOutcome::Deferred(reason) => {
                assert!(
                    reason.contains("skipped optimizer update on overflow"),
                    "expected explicit overflow exhaustion deferral, got: {reason}"
                );
            }
            other => {
                panic!("repeated overflow in spot audit must Defer without punishing volunteer, got {other:?}");
            }
        }
    }

    #[test]
    fn idea017_single_transient_overflow_step2_of_h3_rewinds_exact_offsets_and_weights() {
        use cg_engine::{BackendChoice, GradScaler, HostOptimMode, PrecisionMode};
        use cg_proto::JobTicket;

        let spec = ModelSpec::tiny_v2_option_a_oracle();
        let mut clean = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            42,
        )
        .unwrap();
        clean.set_optimizer_mode(HostOptimMode::NorMuon, None, None);
        clean.set_grad_scaler(GradScaler::disabled());
        let base_weights = clean.export_master_weights();

        let shard =
            TokenShard::synthetic_structured(spec.vocab_size as u32, 2048, 137, "i17-rewind")
                .unwrap();
        let ticket = JobTicket {
            ticket_id: "t-i17-rewind".into(),
            volunteer_id: "vol-i17".into(),
            base_step: 0,
            model_spec_sha256: spec.spec_sha256(),
            shard_key: "shards/i17.cgs1".into(),
            shard_offset_tokens: 64,
            local_steps: 3,
            micro_batch: 2,
            seq_len: 16,
            tokens_per_step: 64, // grad_accum = 2 -> exact 3 * 64 = 192 tokens!
            seed: 42,
            upload_key: "deltas/t-i17-rewind.cgpt2".into(),
            issued_at_unix: 1,
            expires_at_unix: 9999999999,
            inner_optim_profile: Some(cg_proto::PROFILE_NORMUON_NS5_FRESH_V1.id.into()),
        };

        // 1. Clean no-skip control across H=3 steps (records exact committed offsets & weights)
        clean.reload_weights(&base_weights).unwrap();
        let mut clean_offset = ticket.shard_offset_tokens;
        let mut clean_committed_offsets = Vec::new();
        for _ in 0..ticket.local_steps {
            clean_committed_offsets.push(clean_offset);
            clean.zero_grads();
            for _ in 0..2 {
                let b = shard.sample_microbatch(clean_offset, 2, 16);
                clean_offset += 32;
                clean.forward_backward_microbatch(&b, 2, 16).unwrap();
            }
            let r = clean.optimizer_step(0.5).unwrap();
            assert!(!r.skipped_overflow);
        }
        assert_eq!(clean_committed_offsets, vec![64, 128, 192]);
        assert_eq!(clean_offset, 64 + ticket.total_tokens());
        let clean_end = clean.export_master_weights();
        let clean_delta = compute_pseudo_gradient(&base_weights, &clean_end).unwrap();

        // 2. Verifier replay WITH exact ONE transient `skipped_overflow` injected on step 2 of H=3!
        let mut verifier = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            4 * 1024 * 1024 * 1024,
            2,
            16,
            99,
        )
        .unwrap();
        verifier.set_optimizer_mode(HostOptimMode::NorMuon, None, None);
        verifier.set_grad_scaler(GradScaler::disabled());
        verifier.grad_scaler_mut().arm_test_overflow_once_at_call(2);

        let cfg = VerifyConfig::default();
        match layer3_spot_audit_checked(
            &mut verifier,
            "sub-i17-rewind",
            &ticket,
            &clean_delta,
            &base_weights,
            &shard,
            1.0,
            None,
            None,
            None,
            0,
            &cfg,
        ) {
            Layer3AuditOutcome::Passed(cos) => {
                assert!(cos >= 0.999999, "expected exact rewind parity, got cos={cos}");
            }
            other => panic!("single transient overflow on step 2 of H=3 must rewind cleanly and pass, got {other:?}"),
        }
        assert_eq!(verifier.grad_scaler().skipped_steps, 1, "expected exactly 1 skipped overflow retry");
        assert_eq!(verifier.grad_scaler().applied_steps, 3, "expected exactly 3 committed updates");

        // Compare exact final weights bit-for-bit against clean control!
        let rewound_end = verifier.export_master_weights();
        let mut max_abs_diff = 0.0_f32;
        for (k, cv) in &clean_end {
            let rv = &rewound_end[k];
            for (&a, &b) in cv.iter().zip(rv.iter()) {
                max_abs_diff = max_abs_diff.max((a - b).abs());
            }
        }
        assert!(
            max_abs_diff < 1e-6,
            "rewound weights after transient step-2 overflow diverged from clean control: max_abs_diff={max_abs_diff}"
        );
    }
}
