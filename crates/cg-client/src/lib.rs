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
    SubmitDeltaResponse, TicketVerifier,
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
    pub cached_step: Option<u64>,
    pub cached_weights: Option<BTreeMap<String, Vec<f32>>>,
    pub control: Option<Arc<ClientControl>>,
    pub pause_cfg: ActivityPauseConfig,
    pub round_counter: usize,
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
            cached_step: None,
            cached_weights: None,
            control: None,
            pause_cfg: ActivityPauseConfig {
                enabled: false,
                ..Default::default()
            },
            round_counter: 0,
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
        let req = LeaseRequest {
            volunteer_id: self.volunteer_id.clone(),
            hardware: self.hardware_profile(),
            cached_step: self.cached_step,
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
        let spec_hash = lease.model_spec.spec_sha256();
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

        // 1. Sync weights to `ticket.base_step` (full checkpoint OR incremental CGPT2 Diff chain!)
        let mut used_diff = false;
        let mut downloaded_bytes = 0usize;
        if lease.weight_downloads.is_empty() {
            if self.cached_step != Some(ticket.base_step) || self.cached_weights.is_none() {
                bail!("coordinator returned empty weight_downloads but local cache does not match base_step");
            }
            used_diff = true;
        } else {
            for dl in &lease.weight_downloads {
                let bytes = http_get_bytes(&self.http, &dl.url).await?;
                downloaded_bytes += bytes.len();
                if dl.is_diff {
                    used_diff = true;
                    let from_step = dl.from_step.context("diff download missing from_step")?;
                    let w_map = self
                        .cached_weights
                        .as_mut()
                        .context("cannot apply diff without cached weights")?;
                    let new_step = apply_checkpoint_diff(w_map, &bytes, from_step, &spec_hash)?;
                    self.cached_step = Some(new_step);
                } else {
                    let w_map = decode_hf_safetensors_bytes(&bytes, &lease.model_spec)?;
                    self.cached_weights = Some(w_map);
                    self.cached_step = Some(dl.to_step);
                }
            }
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

        // 3. Local DiLoCo inner training loop
        let mb = ticket.micro_batch as usize;
        let sl = ticket.seq_len as usize;
        let tokens_per_micro = (mb * sl).max(1);
        let grad_accum = ((ticket.tokens_per_step as usize) / tokens_per_micro).max(1);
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
            self.engine.zero_grads();
            let mut step_loss_sum = 0.0_f64;
            for _ga in 0..grad_accum {
                let batch_toks = shard.sample_microbatch(offset, mb, sl);
                offset = offset.wrapping_add(tokens_per_micro as u64);
                let rep = self.engine.forward_backward_microbatch(&batch_toks, mb, sl)?;
                loss_sum += f64::from(rep.total_loss);
                step_loss_sum += f64::from(rep.total_loss);
                loss_cnt += 1;
            }
            let _opt = self.engine.optimizer_step(1.0 / (grad_accum as f32))?;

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
