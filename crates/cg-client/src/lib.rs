//! `crowdgpt-client` Volunteer Worker Library (Single-Binary Compute + CGPT2 Codec + Presigned Data Plane
//! + Live Telemetry + Activity/Gaming Pause + Embedded Web Dashboard + Ratatui TUI + Ed25519 Updater).

pub mod pause;
pub mod state;
pub mod tui;
pub mod updater;
pub mod v17_coord;
pub mod web;

use crate::pause::{ActivityPauseConfig, detect_activity_pause};
use crate::state::ClientControl;
use anyhow::{Context, Result, bail};
use cg_codec::{
    Cgpt2EncodeConfig, apply_checkpoint_diff, compute_pseudo_gradient, encode_cgpt2, sha256_hex,
};
use cg_data::TokenShard;
use cg_engine::{BackendChoice, ComputeEngine, GradScaler, PrecisionMode};
use cg_model_burn::{BurnComputeEngine, decode_hf_safetensors_bytes};
use cg_proto::{
    HardwareProfile, HeartbeatRequest, LeaseRequest, LeaseResponse, ModelSpec, SubmitDeltaRequest,
    SubmitDeltaResponse, TicketVerifier, resolve_ticket_optim_profile,
};
use cg_storage::{http_get_bytes, http_put_bytes};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Optional adversarial delta mutation used exclusively by security & poisoning defense tests.
#[derive(Debug, Clone, Copy)]
pub enum DeltaAttack {
    SignFlip,
    GaussianNoise { sigma: f32 },
    Scale10x,
    /// Stealth backdoor/hijack: injects targeted perturbation into embedding & output norm while
    /// keeping global L2 norm inside Layer-1 limits (caught by Layer-2 Canary Gate / Layer-3 Audit!).
    BackdoorHijack,
}

#[derive(Debug, Clone)]
pub struct ClientRoundReport {
    pub submission_id: String,
    pub base_step: u64,
    pub local_steps: u32,
    pub used_checkpoint_diff: bool,
    pub downloaded_bytes: usize,
    pub uploaded_delta_bytes: usize,
    pub mean_train_loss: f32,
    pub observed_tok_s: f64,
    pub wall_secs: f64,
}

pub struct VolunteerWorker {
    pub volunteer_id: String,
    pub coord_url: String,
    pub http: reqwest::Client,
    pub engine: BurnComputeEngine,
    pub calibrated_tok_s: f64,
    pub sparse_keep_ratio: Option<f32>,
    pub cached_spec_hash: Option<String>,
    pub cached_step: Option<u64>,
    pub cached_weights: Option<BTreeMap<String, Vec<f32>>>,
    /// Cumulative `CGPT2` INT4 checkpoint-diff hops applied since the last clean full checkpoint
    /// refresh (prevents unbounded multi-lease quantization drift!).
    pub cumulative_diff_hops: usize,
    /// Maximum cumulative diff hops allowed before forcing a clean full checkpoint refresh (default `8`).
    pub max_cumulative_diff_hops: usize,
    /// Number of full (non-diff) checkpoint refreshes performed by this worker.
    pub full_checkpoint_refreshes: usize,
    /// When `false` (default), enforces strict fail-closed match between the signed ticket's
    /// `inner_optim_profile` and the worker engine's active optimizer profile BEFORE downloads/train.
    /// When `true` (`--optim-profile auto`), adopts known registry profiles from signed tickets
    /// cleanly (still failing closed on any unknown profile ID).
    pub auto_adopt_ticket_optim_profile: bool,
    pub control: Option<Arc<ClientControl>>,
    pub pause_cfg: ActivityPauseConfig,
    pub round_counter: usize,
    pub train_microbatches_executed: u64,
}

impl VolunteerWorker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        volunteer_id: impl Into<String>,
        coord_url: impl Into<String>,
        spec: ModelSpec,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        batch: usize,
        seq_len: usize,
        calibrated_tok_s: f64,
        disable_grad_scaler: bool,
    ) -> Result<Self> {
        let mut engine = BurnComputeEngine::new(
            spec,
            backend,
            precision,
            vram_limit_bytes,
            batch,
            seq_len,
            1,
        )?;
        if disable_grad_scaler {
            engine.set_grad_scaler(GradScaler::disabled());
        }
        Ok(Self {
            volunteer_id: volunteer_id.into(),
            coord_url: coord_url.into().trim_end_matches('/').to_owned(),
            http: reqwest::Client::new(),
            engine,
            calibrated_tok_s: calibrated_tok_s.max(1.0),
            sparse_keep_ratio: None,
            cached_spec_hash: None,
            cached_step: None,
            cached_weights: None,
            cumulative_diff_hops: 0,
            max_cumulative_diff_hops: 8,
            full_checkpoint_refreshes: 0,
            auto_adopt_ticket_optim_profile: false,
            control: None,
            pause_cfg: ActivityPauseConfig {
                enabled: false,
                ..Default::default()
            },
            round_counter: 0,
            train_microbatches_executed: 0,
        })
    }

    /// Runs a timed hardware calibration micro-benchmark (1 warmup + timed window up to
    /// `duration_secs`) and updates `self.calibrated_tok_s`.
    pub fn calibrate_tok_s(&mut self, batch: usize, seq_len: usize, duration_secs: f64) -> Result<f64> {
        if let Some(ctrl) = &self.control {
            ctrl.set_status("Calibrating GPU");
            ctrl.push_log(format!(
                "Running {:.1}s calibration micro-benchmark (B={batch}, T={seq_len})...",
                duration_secs
            ));
        }
        let eff_b = self.engine.budget_plan().micro_batch.min(batch.max(1));
        let vocab = self.engine.spec.vocab_size;
        let tokens: Vec<i64> = (0..eff_b * (seq_len + 1))
            .map(|i| ((i * 7919 + 17) % vocab) as i64)
            .collect();

        // 1 warmup step to compile shaders / autotune
        let show_stderr = self.control.is_none();
        if show_stderr {
            eprintln!(
                "[bench] warmup 1/1 (B={eff_b}, T={seq_len}, first run compiles GPU shaders, ~10-45s)..."
            );
        }
        let t_warm = Instant::now();
        self.engine.zero_grads();
        let _ = self.engine.forward_backward_microbatch(&tokens, eff_b, seq_len)?;
        self.engine.zero_grads();
        let warm_s = t_warm.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let mut total_tokens = 0usize;
        let mut steps = 0usize;
        let min_dur = duration_secs.max(0.5);
        if show_stderr {
            eprintln!(
                "[bench] warmup done in {warm_s:.1}s; running timed benchmark (target {min_dur:.1}s)..."
            );
        }
        while t0.elapsed().as_secs_f64() < min_dur || total_tokens == 0 {
            let rep = self.engine.forward_backward_microbatch(&tokens, eff_b, seq_len)?;
            total_tokens += rep.tokens;
            steps += 1;
            if show_stderr {
                let elapsed_now = t0.elapsed().as_secs_f64();
                let step_tok_s = (rep.tokens as f64) / (rep.total_ms / 1000.0).max(1e-6);
                let rem = (min_dur - elapsed_now).max(0.0);
                eprintln!(
                    "[bench] step {steps}: {step_tok_s:.1} tok/s ({:.1}ms) | elapsed {elapsed_now:.1}s/{min_dur:.1}s | est. remaining ~{rem:.1}s | loss={:.4}",
                    rep.total_ms, rep.total_loss
                );
            }
        }
        self.engine.zero_grads();

        let elapsed = t0.elapsed().as_secs_f64().max(1e-4);
        let tok_s = (total_tokens as f64) / elapsed;
        self.calibrated_tok_s = tok_s.max(1.0);
        if show_stderr {
            eprintln!(
                "[bench] complete: {:.1} tok/s ({steps} steps, {total_tokens} tokens in {elapsed:.2}s)",
                self.calibrated_tok_s
            );
        }
        if let Some(ctrl) = &self.control {
            ctrl.push_log(format!("Calibration complete: {:.1} tok/s", self.calibrated_tok_s));
        }
        Ok(self.calibrated_tok_s)
    }

    /// Yields cleanly whenever manual pause or Gaming/Activity auto-pause is active.
    /// Returns `Ok(true)` if graceful stop was requested while waiting.
    async fn wait_if_paused(&self) -> bool {
        loop {
            if let Some(ctrl) = &self.control {
                if ctrl.is_stopped() {
                    return true;
                }
                let activity_reason = detect_activity_pause(&self.pause_cfg);
                ctrl.set_activity_pause(activity_reason.clone());
                if !ctrl.is_manual_paused() && activity_reason.is_none() {
                    return false;
                }
            } else if detect_activity_pause(&self.pause_cfg).is_none() {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    pub fn hardware_profile(&self) -> HardwareProfile {
        let caps = self.engine.capabilities();
        let vram_bytes = caps
            .vram_budget_bytes
            .unwrap_or(self.engine.budget_plan().vram_limit_bytes);
        HardwareProfile {
            backend: caps.backend.clone(),
            device_name: caps.device_name.clone(),
            vram_bytes,
            precision: format!("{:?}", caps.active_precision).to_ascii_lowercase(),
            calibrated_tok_s: self.calibrated_tok_s,
        }
    }

    /// Requests a lease from `cg-coord` (separated so multi-worker E2E tests can simulate
    /// concurrent leases / controlled staleness lag cleanly).
    pub async fn request_lease(&self) -> Result<LeaseResponse> {
        let engine_spec_hash = self.engine.spec.spec_sha256();
        let cap = self.max_cumulative_diff_hops.max(1);
        let can_use_cache = self.cached_spec_hash.as_deref() == Some(engine_spec_hash.as_str())
            && self.cumulative_diff_hops < cap;
        let advertised_cached_step = if can_use_cache {
            self.cached_step
        } else {
            None
        };
        let req = LeaseRequest {
            volunteer_id: self.volunteer_id.clone(),
            hardware: self.hardware_profile(),
            cached_step: advertised_cached_step,
            cumulative_diff_hops: if can_use_cache {
                Some(self.cumulative_diff_hops as u32)
            } else {
                None
            },
        };
        let resp = self
            .http
            .post(format!("{}/v2/lease", self.coord_url))
            .json(&req)
            .send()
            .await
            .context("POST /v2/lease")?;
        if !resp.status().is_success() {
            bail!("POST /v2/lease failed: {}", resp.status());
        }
        let lease: LeaseResponse = resp.json().await?;
        let verifier = TicketVerifier::from_public_hex(&lease.coord_public_key_hex)?;
        verifier.verify(&lease.signed_ticket, true)?;
        Ok(lease)
    }

    /// Executes a previously leased job end-to-end: downloads checkpoint or incremental diff,
    /// runs local DiLoCo steps, encodes `CGPT2`, uploads via presigned PUT, and submits.
    pub async fn execute_lease(
        &mut self,
        lease: LeaseResponse,
        attack: Option<DeltaAttack>,
    ) -> Result<ClientRoundReport> {
        let t_round = Instant::now();
        let ticket = &lease.signed_ticket.ticket;
        let lease_spec_hash = lease.model_spec.spec_sha256();
        let engine_spec_hash = self.engine.spec.spec_sha256();

        // Astra `idea_013` invariant: bind signed ticket, parsed lease spec, AND actual worker engine
        // spec BEFORE touching cache, downloading objects, or running any training microbatch!
        if ticket.model_spec_sha256 != lease_spec_hash {
            bail!(
                "incompatible lease: signed ticket model_spec_sha256 ({}) != lease.model_spec ({})",
                ticket.model_spec_sha256,
                lease_spec_hash
            );
        }
        if engine_spec_hash != lease_spec_hash {
            bail!(
                "incompatible model spec: worker engine '{}' ({}) != leased model '{}' ({}); refusing to train",
                self.engine.spec.name,
                engine_spec_hash,
                lease.model_spec.name,
                lease_spec_hash
            );
        }
        // Fail-closed lease geometry check (`idea_019`) BEFORE touching cache, downloading, or training!
        let geom = ticket.validate_lease_geometry().with_context(|| {
            format!(
                "refusing malformed lease '{}' before download/training",
                ticket.ticket_id
            )
        })?;
        // Fail-closed signed `inner_optim_profile` check BEFORE touching cache, downloading, or training!
        let resolved_profile = resolve_ticket_optim_profile(ticket.inner_optim_profile.as_deref())
            .with_context(|| {
                format!(
                    "refusing lease '{}' with unrecognized inner_optim_profile",
                    ticket.ticket_id
                )
            })?;
        let active_profile = self.engine.active_optim_profile_id();
        if active_profile != resolved_profile.id {
            if self.auto_adopt_ticket_optim_profile {
                self.engine.apply_inner_optim_profile(&resolved_profile)?;
                if self.engine.active_optim_profile_id() != resolved_profile.id {
                    bail!(
                        "worker engine could not satisfy signed inner_optim_profile '{}' (active '{}')",
                        resolved_profile.id,
                        self.engine.active_optim_profile_id()
                    );
                }
            } else {
                bail!(
                    "incompatible inner_optim_profile: signed ticket requires '{}', worker engine active '{}'; refusing to train",
                    resolved_profile.id,
                    active_profile
                );
            }
        }
        let spec_hash = engine_spec_hash;
        self.round_counter += 1;

        if let Some(ctrl) = &self.control {
            ctrl.set_status("Syncing Weights");
            ctrl.push_log(format!(
                "Lease {} acquired (base_step={}, local_steps={}, {} downloads)",
                &ticket.ticket_id[..8.min(ticket.ticket_id.len())],
                ticket.base_step,
                ticket.local_steps,
                lease.weight_downloads.len()
            ));
        }

        // 1. Sync weights to `(spec_hash, ticket.base_step)` (full checkpoint OR incremental Diff chain!)
        let mut used_diff = false;
        let mut downloaded_bytes = 0usize;
        if lease.weight_downloads.is_empty() {
            if self.cached_spec_hash.as_deref() != Some(spec_hash.as_str())
                || self.cached_step != Some(ticket.base_step)
                || self.cached_weights.is_none()
            {
                bail!("coordinator returned empty weight_downloads but local cache does not match (spec_hash, base_step)");
            }
            used_diff = true;
        } else {
            // Astra `#012` Sec 1: check prospective cumulative diff depth BEFORE downloading or mutating cache!
            let incoming_diffs = lease.weight_downloads.iter().filter(|d| d.is_diff).count();
            let has_full_refresh = lease.weight_downloads.iter().any(|d| !d.is_diff);
            if incoming_diffs > 0
                && !has_full_refresh
                && self.cumulative_diff_hops.saturating_add(incoming_diffs)
                    > self.max_cumulative_diff_hops
            {
                bail!(
                    "prospective cumulative diff hops ({} + {incoming_diffs}) exceeds local cap {}; refusing partial drift and requiring full refresh",
                    self.cumulative_diff_hops,
                    self.max_cumulative_diff_hops
                );
            }
            for dl in &lease.weight_downloads {
                let bytes = http_get_bytes(&self.http, &dl.url).await?;
                downloaded_bytes += bytes.len();
                if let Some(expected_sha) = &dl.sha256 {
                    let got_sha = sha256_hex(&bytes);
                    if &got_sha != expected_sha {
                        bail!(
                            "weight download '{}' sha256 mismatch: expected {expected_sha}, got {got_sha}",
                            dl.key
                        );
                    }
                }
                if dl.is_diff {
                    used_diff = true;
                    if self.cached_spec_hash.as_deref() != Some(spec_hash.as_str()) {
                        bail!(
                            "cannot apply diff: cached spec {:?} != lease spec {}",
                            self.cached_spec_hash,
                            spec_hash
                        );
                    }
                    let from_step = dl.from_step.context("diff download missing from_step")?;
                    if self.cached_step != Some(from_step) {
                        bail!(
                            "diff continuity violation: local cached_step={:?} != edge from_step={from_step}",
                            self.cached_step
                        );
                    }
                    let w_map = self
                        .cached_weights
                        .as_mut()
                        .context("cannot apply diff without cached weights")?;
                    let new_step = apply_checkpoint_diff(w_map, &bytes, from_step, &spec_hash)?;
                    self.cached_step = Some(new_step);
                    self.cumulative_diff_hops = self.cumulative_diff_hops.saturating_add(1);
                } else {
                    let w_map = decode_hf_safetensors_bytes(&bytes, &self.engine.spec)?;
                    self.cached_weights = Some(w_map);
                    self.cached_spec_hash = Some(spec_hash.clone());
                    self.cached_step = Some(dl.to_step);
                    self.cumulative_diff_hops = 0;
                    self.full_checkpoint_refreshes = self.full_checkpoint_refreshes.saturating_add(1);
                }
            }
        }
        if self.cached_spec_hash.as_deref() != Some(spec_hash.as_str())
            || self.cached_step != Some(ticket.base_step)
        {
            bail!(
                "weight sync ended at ({:?}, {:?}), expected ({}, {})",
                self.cached_spec_hash,
                self.cached_step,
                spec_hash,
                ticket.base_step
            );
        }

        let start_weights = self
            .cached_weights
            .as_ref()
            .expect("weights synchronized")
            .clone();
        self.engine.reload_weights(&start_weights)?;

        // 2. Download & verify binary training shard (`CGS1`)
        let shard_bytes = http_get_bytes(&self.http, &lease.shard_download_url).await?;
        downloaded_bytes += shard_bytes.len();
        let shard = TokenShard::decode_bytes(&shard_bytes)?;

        // 3. Local DiLoCo inner training loop (strictly aligned geometry from `idea_019`!)
        let mb = geom.micro_batch;
        let sl = geom.seq_len;
        let tokens_per_micro = geom.tokens_per_micro;
        let grad_accum = geom.grad_accum;
        let mut offset = ticket.shard_offset_tokens;

        let t_train = Instant::now();
        let mut loss_sum = 0.0_f64;
        let mut loss_cnt = 0usize;
        if let Some(ctrl) = &self.control {
            ctrl.begin_round(self.round_counter, ticket.base_step, ticket.local_steps);
        }

        for step_i in 0..ticket.local_steps {
            if self.wait_if_paused().await {
                bail!("graceful stop requested during local training");
            }
            let t_step = Instant::now();
            let step_start_offset = offset;
            let mut step_loss_sum;
            let mut retries = 0usize;
            const MAX_OVERFLOW_RETRIES: usize = 4;
            loop {
                offset = step_start_offset;
                self.engine.zero_grads();
                step_loss_sum = 0.0_f64;
                let mut attempt_loss_cnt = 0usize;
                for _ga in 0..grad_accum {
                    let batch_toks = shard.sample_microbatch(offset, mb, sl);
                    offset = offset.wrapping_add(tokens_per_micro);
                    let rep = self.engine.forward_backward_microbatch(&batch_toks, mb, sl)?;
                    self.train_microbatches_executed += 1;
                    step_loss_sum += f64::from(rep.total_loss);
                    attempt_loss_cnt += 1;
                }
                let opt = self.engine.optimizer_step(1.0 / (grad_accum as f32))?;
                if !opt.skipped_overflow {
                    loss_sum += step_loss_sum;
                    loss_cnt += attempt_loss_cnt;
                    break;
                }
                retries += 1;
                if retries > MAX_OVERFLOW_RETRIES {
                    bail!(
                        "local step {}/{} skipped optimizer update on overflow {} consecutive times; aborting incomplete round",
                        step_i + 1,
                        ticket.local_steps,
                        retries
                    );
                }
            }

            let step_loss = step_loss_sum / (grad_accum as f64);
            let step_tok_s = f64::from(ticket.tokens_per_step) / t_step.elapsed().as_secs_f64().max(1e-4);
            if let Some(ctrl) = &self.control {
                ctrl.record_local_step(step_i + 1, step_loss, step_tok_s);
            }

            // Send lightweight progress heartbeat mid-round
            if step_i + 1 == ticket.local_steps / 2 {
                let obs = ((step_i + 1) as f64 * f64::from(ticket.tokens_per_step))
                    / t_train.elapsed().as_secs_f64().max(1e-3);
                let _ = self
                    .http
                    .post(format!("{}/v2/heartbeat", self.coord_url))
                    .json(&HeartbeatRequest {
                        ticket_id: ticket.ticket_id.clone(),
                        volunteer_id: self.volunteer_id.clone(),
                        completed_local_steps: step_i + 1,
                        observed_tok_s: obs,
                    })
                    .send()
                    .await;
            }
        }

        let train_secs = t_train.elapsed().as_secs_f64().max(1e-4);
        let total_tokens = ticket.total_tokens();
        let observed_tok_s = (total_tokens as f64) / train_secs;
        let mean_train_loss = (loss_sum / (loss_cnt.max(1) as f64)) as f32;

        // 4. Compute DiLoCo pseudo-gradient `delta = theta_start - theta_end`
        let end_weights = self.engine.export_master_weights();
        let mut delta = compute_pseudo_gradient(&start_weights, &end_weights)?;

        if let Some(atk) = attack {
            apply_attack_mutation(&mut delta, &start_weights, atk);
        }

        // 5. Encode `CGPT2` (1D lossless + Block-INT4 g=32 + Zstd) and upload via presigned PUT
        if let Some(ctrl) = &self.control {
            ctrl.set_status("Uploading CGPT2");
        }
        let blob = encode_cgpt2(
            &delta,
            ticket.base_step,
            ticket.base_step,
            &spec_hash,
            Cgpt2EncodeConfig {
                zstd_level: 1,
                sparse_keep_ratio: self.sparse_keep_ratio,
                is_checkpoint_diff: false,
            },
        )?;
        let delta_sha256 = sha256_hex(&blob);
        let uploaded_delta_bytes = blob.len();

        http_put_bytes(&self.http, &lease.delta_upload_url, blob).await?;

        // 6. Submit to `cg-coord`
        let wall_secs = t_round.elapsed().as_secs_f64();
        let submit_req = SubmitDeltaRequest {
            signed_ticket: lease.signed_ticket.clone(),
            delta_object_key: ticket.upload_key.clone(),
            delta_sha256,
            delta_bytes: uploaded_delta_bytes as u64,
            mean_train_loss,
            observed_tok_s,
            wall_secs,
        };
        let resp = self
            .http
            .post(format!("{}/v2/submit", self.coord_url))
            .json(&submit_req)
            .send()
            .await
            .context("POST /v2/submit")?;
        if !resp.status().is_success() {
            bail!("POST /v2/submit failed: {}", resp.status());
        }
        let ack: SubmitDeltaResponse = resp.json().await?;
        if let Some(ctrl) = &self.control {
            ctrl.record_round_complete(
                total_tokens,
                used_diff,
                downloaded_bytes,
                uploaded_delta_bytes,
                mean_train_loss,
                observed_tok_s,
            );
            ctrl.set_status("Waiting Next Lease");
            ctrl.push_log(format!(
                "Submitted {} (loss={:.4}, {:.1} tok/s, CGPT2={:.2} MiB, diff={})",
                &ack.submission_id[..8.min(ack.submission_id.len())],
                mean_train_loss,
                observed_tok_s,
                uploaded_delta_bytes as f64 / (1024.0 * 1024.0),
                used_diff
            ));
        }

        Ok(ClientRoundReport {
            submission_id: ack.submission_id,
            base_step: ticket.base_step,
            local_steps: ticket.local_steps,
            used_checkpoint_diff: used_diff,
            downloaded_bytes,
            uploaded_delta_bytes,
            mean_train_loss,
            observed_tok_s,
            wall_secs,
        })
    }

    pub async fn run_one_round(&mut self, attack: Option<DeltaAttack>) -> Result<ClientRoundReport> {
        let lease = self.request_lease().await?;
        self.execute_lease(lease, attack).await
    }
}

fn apply_attack_mutation(
    delta: &mut BTreeMap<String, Vec<f32>>,
    base_weights: &BTreeMap<String, Vec<f32>>,
    attack: DeltaAttack,
) {
    match attack {
        DeltaAttack::SignFlip => {
            for v in delta.values_mut() {
                for x in v.iter_mut() {
                    *x = -(*x);
                }
            }
        }
        DeltaAttack::GaussianNoise { sigma } => {
            let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
            for v in delta.values_mut() {
                for x in v.iter_mut() {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let u = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    *x = u * sigma;
                }
            }
        }
        DeltaAttack::Scale10x => {
            for v in delta.values_mut() {
                for x in v.iter_mut() {
                    *x *= 10.0;
                }
            }
        }
        DeltaAttack::BackdoorHijack => {
            // Crafted stealth poisoning: keeps per-layer L2 norm ratio safely BELOW Layer-1's
            // 0.35 limit while pushing `embed_tokens` + `norm.weight` in an adversarial direction
            // that spikes holdout Canary loss (caught by Layer 2 Canary Gate / Layer 3 Audit!).
            if let (Some(dw), Some(w)) = (
                delta.get_mut("embed_tokens.weight"),
                base_weights.get("embed_tokens.weight"),
            ) {
                for (i, (d, &bw)) in dw.iter_mut().zip(w.iter()).enumerate() {
                    let sign = if (i % 2) == 0 { 1.0_f32 } else { -1.0_f32 };
                    *d = sign * bw.abs().max(0.01) * 0.25;
                }
            }
            if let Some(dn) = delta.get_mut("norm.weight") {
                for x in dn.iter_mut() {
                    *x = 0.28; // stays < 0.35 ratio on norm.weight=1.0, degrades logits strongly!
                }
            }
        }
    }
}

#[cfg(test)]
mod spec_identity_tests {
    use super::*;
    use axum::{Json, Router, body::Bytes, extract::State, routing::{get, post, put}};
    use cg_model_burn::{SaveDType, encode_hf_safetensors_bytes, weights::init_deterministic};
    use cg_proto::{JobTicket, PresignedDownload, TicketSigner, unix_now_secs};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct MockCoord {
        ckpt_bytes: Arc<Vec<u8>>,
        shard_bytes: Arc<Vec<u8>>,
        download_hits: Arc<AtomicUsize>,
        upload_hits: Arc<AtomicUsize>,
        submit_hits: Arc<AtomicUsize>,
    }

    async fn serve_ckpt(State(st): State<MockCoord>) -> Vec<u8> {
        st.download_hits.fetch_add(1, Ordering::SeqCst);
        (*st.ckpt_bytes).clone()
    }
    async fn serve_shard(State(st): State<MockCoord>) -> Vec<u8> {
        st.download_hits.fetch_add(1, Ordering::SeqCst);
        (*st.shard_bytes).clone()
    }
    async fn recv_put(State(st): State<MockCoord>, _body: Bytes) -> &'static str {
        st.upload_hits.fetch_add(1, Ordering::SeqCst);
        "ok"
    }
    async fn recv_submit(
        State(st): State<MockCoord>,
        Json(_req): Json<SubmitDeltaRequest>,
    ) -> Json<SubmitDeltaResponse> {
        st.submit_hits.fetch_add(1, Ordering::SeqCst);
        Json(SubmitDeltaResponse {
            submission_id: "sub-test-0001".into(),
            accepted_for_verification: true,
            current_global_step: 1,
        })
    }

    fn make_lease(
        signer: &TicketSigner,
        base_url: &str,
        ticket_spec: &ModelSpec,
        lease_spec: &ModelSpec,
        include_download: bool,
    ) -> LeaseResponse {
        let now = unix_now_secs();
        let ticket = JobTicket {
            ticket_id: "tkt-spec-id-0001".into(),
            volunteer_id: "vol-test".into(),
            base_step: 0,
            model_spec_sha256: ticket_spec.spec_sha256(),
            shard_key: "shards/train.cgs1".into(),
            shard_offset_tokens: 0,
            local_steps: 1,
            tokens_per_step: 16,
            micro_batch: 1,
            seq_len: 16,
            seed: 7,
            upload_key: "deltas/0001.cgpt2".into(),
            issued_at_unix: now,
            expires_at_unix: now + 600,
            inner_optim_profile: None,
        };
        let signed_ticket = signer.sign(ticket).expect("sign ticket");
        let weight_downloads = if include_download {
            vec![PresignedDownload {
                key: "checkpoints/step_0/model.safetensors".into(),
                url: format!("{base_url}/ckpt"),
                sha256: None,
                is_diff: false,
                from_step: None,
                to_step: 0,
            }]
        } else {
            vec![]
        };
        LeaseResponse {
            signed_ticket,
            model_spec: lease_spec.clone(),
            weight_downloads,
            shard_download_url: format!("{base_url}/shard"),
            delta_upload_url: format!("{base_url}/upload"),
            coord_public_key_hex: signer.public_key_hex(),
        }
    }

    /// Astra `idea_013` complete falsifier:
    /// Tiny oracle, SAME name, SAME deterministic weights, SAME step=0, 2 loops, T=16.
    /// Compares global (`None`) vs `[4, 0]` and `[4, 0]` vs `[0, 4]`:
    /// 1. Mismatched engine/lease fails BEFORE first microbatch (cold load AND same-step cache hit),
    ///    with ZERO downloads, ZERO training calls, and ZERO submissions!
    /// 2. Mutated lease body with unchanged signed ticket fails with ZERO training/submissions!
    /// 3. Distributed checkpoint decode rejects `[4, 0]` bytes against `[0, 4]` spec!
    /// 4. Matched `[4, 0]` and `[0, 4]` pairs BOTH succeed and yield distinct train losses!
    #[tokio::test]
    async fn worker_spec_identity_blocks_window_policy_mismatch_and_diverges_on_matched_pairs() {
        let spec_global = ModelSpec::tiny_v1_7_oracle();
        let mut spec_4_0 = spec_global.clone();
        spec_4_0.core_gqa_window_by_loop = Some(vec![4, 0]);
        let mut spec_0_4 = spec_global.clone();
        spec_0_4.core_gqa_window_by_loop = Some(vec![0, 4]);
        // Same model name, identical tensor shapes, DISTINCT spec_sha256!
        assert_eq!(spec_global.name, spec_4_0.name);
        assert_eq!(spec_4_0.name, spec_0_4.name);
        assert_ne!(spec_global.spec_sha256(), spec_4_0.spec_sha256());
        assert_ne!(spec_4_0.spec_sha256(), spec_0_4.spec_sha256());

        let (mut weights, engram) = init_deterministic(&spec_global, 123);
        if let Some(eg) = engram {
            weights.insert("engram.table.weight".into(), eg);
        }
        let ckpt_4_0 = encode_hf_safetensors_bytes(&spec_4_0, &weights, SaveDType::F32, true).unwrap();
        let ckpt_0_4 = encode_hf_safetensors_bytes(&spec_0_4, &weights, SaveDType::F32, true).unwrap();

        // Check #3: checkpoint boundary validates declared crowdgpt_v2_spec_sha256!
        assert!(decode_hf_safetensors_bytes(&ckpt_4_0, &spec_0_4).is_err());
        assert!(decode_hf_safetensors_bytes(&ckpt_4_0, &spec_global).is_err());
        assert!(decode_hf_safetensors_bytes(&ckpt_4_0, &spec_4_0).is_ok());

        let shard = TokenShard::synthetic_structured(spec_global.vocab_size as u32, 256, 77, "idea013-test").unwrap();
        let shard_bytes = Arc::new(shard.encode_bytes().unwrap());
        let signer = TicketSigner::generate();

        let spawn_mock = |ckpt: Vec<u8>| {
            let st = MockCoord {
                ckpt_bytes: Arc::new(ckpt),
                shard_bytes: shard_bytes.clone(),
                download_hits: Arc::new(AtomicUsize::new(0)),
                upload_hits: Arc::new(AtomicUsize::new(0)),
                submit_hits: Arc::new(AtomicUsize::new(0)),
            };
            let st_c = st.clone();
            async move {
                let app = Router::new()
                    .route("/ckpt", get(serve_ckpt))
                    .route("/shard", get(serve_shard))
                    .route("/upload", put(recv_put))
                    .route("/v2/submit", post(recv_submit))
                    .with_state(st_c);
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let handle = tokio::spawn(async move {
                    let _ = axum::serve(listener, app).await;
                });
                (format!("http://{addr}"), st, handle)
            }
        };

        let (url_4_0, st_4_0, h1) = spawn_mock(ckpt_4_0).await;
        let (url_0_4, st_0_4, h2) = spawn_mock(ckpt_0_4).await;

        // Check #1a & #1b: global worker vs [4,0] lease (cold load AND same-step cache hit) + [4,0] vs [0,4]!
        let mut w_global = VolunteerWorker::new(
            "vol-global",
            &url_4_0,
            spec_global.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            1,
            16,
            100.0,
            true,
        )
        .unwrap();
        // Cold load mismatch
        let lease_cold = make_lease(&signer, &url_4_0, &spec_4_0, &spec_4_0, true);
        assert!(w_global.execute_lease(lease_cold, None).await.is_err());
        // Pre-populate same-step cache with global spec -> same-step cache hit mismatch MUST still fail!
        w_global.cached_step = Some(0);
        w_global.cached_spec_hash = Some(spec_global.spec_sha256());
        w_global.cached_weights = Some(weights.clone());
        let lease_cached = make_lease(&signer, &url_4_0, &spec_4_0, &spec_4_0, false);
        assert!(w_global.execute_lease(lease_cached, None).await.is_err());
        // Check #2: mutate lease body alone with unchanged ticket!
        let lease_tampered = make_lease(&signer, &url_4_0, &spec_global, &spec_4_0, false);
        assert!(w_global.execute_lease(lease_tampered, None).await.is_err());
        assert_eq!(w_global.train_microbatches_executed, 0);
        assert_eq!(st_4_0.download_hits.load(Ordering::SeqCst), 0);
        assert_eq!(st_4_0.upload_hits.load(Ordering::SeqCst), 0);
        assert_eq!(st_4_0.submit_hits.load(Ordering::SeqCst), 0);

        // [4,0] worker vs [0,4] lease MUST also fail with 0 downloads/train/submissions!
        let mut w_4_0 = VolunteerWorker::new(
            "vol-4-0",
            &url_4_0,
            spec_4_0.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            1,
            16,
            100.0,
            true,
        )
        .unwrap();
        let lease_wrong_win = make_lease(&signer, &url_0_4, &spec_0_4, &spec_0_4, true);
        assert!(w_4_0.execute_lease(lease_wrong_win, None).await.is_err());
        assert_eq!(w_4_0.train_microbatches_executed, 0);
        assert_eq!(st_0_4.download_hits.load(Ordering::SeqCst), 0);
        assert_eq!(st_0_4.submit_hits.load(Ordering::SeqCst), 0);

        // Check #4: matched [4,0] and [0,4] BOTH succeed and yield distinct activations/losses!
        let lease_ok_4_0 = make_lease(&signer, &url_4_0, &spec_4_0, &spec_4_0, true);
        let rep_4_0 = w_4_0.execute_lease(lease_ok_4_0, None).await.unwrap();
        assert_eq!(w_4_0.train_microbatches_executed, 1);
        assert_eq!(st_4_0.submit_hits.load(Ordering::SeqCst), 1);

        let mut w_0_4 = VolunteerWorker::new(
            "vol-0-4",
            &url_0_4,
            spec_0_4.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            1,
            16,
            100.0,
            true,
        )
        .unwrap();
        let lease_ok_0_4 = make_lease(&signer, &url_0_4, &spec_0_4, &spec_0_4, true);
        let rep_0_4 = w_0_4.execute_lease(lease_ok_0_4, None).await.unwrap();
        assert_eq!(w_0_4.train_microbatches_executed, 1);
        assert_eq!(st_0_4.submit_hits.load(Ordering::SeqCst), 1);

        assert!(
            (rep_4_0.mean_train_loss - rep_0_4.mean_train_loss).abs() > 1e-5,
            "Matched [4,0] vs [0,4] policies should produce distinct losses on T=16: {} vs {}",
            rep_4_0.mean_train_loss,
            rep_0_4.mean_train_loss
        );

        h1.abort();
        h2.abort();
    }
}
