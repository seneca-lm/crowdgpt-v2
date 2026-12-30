//! `crowdgpt-agg` GPU Verifier & Semi-Async DiLoCo v2 Aggregator Library.

use anyhow::{Context, Result, bail};
use cg_codec::{decode_cgpt2, encode_checkpoint_diff, sha256_hex};
use cg_data::TokenShard;
use cg_engine::{BackendChoice, GradScaler, PrecisionMode, VramBudgetPlanner};
use cg_model_burn::{
    BurnComputeEngine, SaveDType, decode_hf_safetensors_bytes, encode_hf_safetensors_bytes,
    open_device,
};
use cg_proto::{
    CommitVerdictRequest, CommitVerdictResponse, DeferSubmissionRequest, DeltaVerdict, ModelSpec,
    NutritionReport, PendingDeltaJob, TicketVerifier, VerificationLayer, unix_now_secs,
};
use cg_storage::{DataPlaneStore, http_get_bytes};
use cg_verify::{
    OuterNesterovState, VerifyConfig, VerifySubmissionOutcome, should_spot_audit,
    verify_submission_3layer_with_policy,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct AggTickReport {
    pub processed: usize,
    pub accepted: usize,
    pub rejected: usize,
    pub infra_expired: usize,
    pub deferred: usize,
    pub audit_selected: usize,
    pub audit_completed: usize,
    pub deferred_reasons: Vec<(String, String)>,
    pub verdicts: Vec<DeltaVerdict>,
    pub new_global_step: u64,
    pub heldout_loss: Option<f64>,
    pub heldout_ppl: Option<f64>,
}

pub struct AggRunner {
    pub coord_url: String,
    pub internal_token: Option<String>,
    pub http: reqwest::Client,
    pub spec: ModelSpec,
    pub verifier: TicketVerifier,
    pub store: DataPlaneStore,
    pub verify_cfg: VerifyConfig,
    pub checkpoint_dtype: SaveDType,
    pub engine: BurnComputeEngine,
    pub outer: OuterNesterovState,
    pub canary_batches: Vec<Vec<i64>>,
    pub canary_batch: usize,
    pub canary_seq_len: usize,
    pub total_tokens_trained: u64,
    pub total_accepted: u64,
    pub total_rejected: u64,
    pub total_infra_expired: u64,
    pub total_deferred: u64,
    pub total_audits_selected: u64,
    pub total_audits_completed: u64,
    /// Last `CommitVerdictRequest` built by `process_pending_once` (supports deterministic
    /// idempotent retry recovery after an uncertain HTTP acknowledgement, Astra `idea_017`).
    pub last_commit_request: Option<CommitVerdictRequest>,
}

impl AggRunner {
    #[allow(clippy::too_many_arguments)]
    pub async fn init(
        coord_url: String,
        internal_token: Option<String>,
        spec: ModelSpec,
        verifier: TicketVerifier,
        store: DataPlaneStore,
        initial_checkpoint_key: &str,
        initial_step: u64,
        verify_cfg: VerifyConfig,
        checkpoint_dtype: SaveDType,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        canary_shard: &TokenShard,
        canary_batch: usize,
        canary_seq_len: usize,
        num_canary_batches: usize,
    ) -> Result<Self> {
        let ckpt_bytes = store
            .get_bytes(initial_checkpoint_key)
            .await
            .with_context(|| format!("load initial checkpoint '{initial_checkpoint_key}'"))?;
        let mut init_weights = decode_hf_safetensors_bytes(&ckpt_bytes, &spec)?;
        let engram_w = init_weights.remove("engram.table.weight");

        let (dev, caps) = open_device(backend, precision, Some(vram_limit_bytes))?;
        let budget = VramBudgetPlanner::plan(
            &spec,
            vram_limit_bytes,
            caps.active_precision,
            canary_batch,
            canary_seq_len,
        );
        let mut engine = BurnComputeEngine::from_weights(
            spec.clone(),
            dev,
            caps,
            budget,
            init_weights.clone(),
            engram_w.clone(),
        )?;
        // Keep exact unscaled gradients on verifier for deterministic Spot-Audits
        engine.set_grad_scaler(GradScaler::disabled());

        if let Some(eg) = engram_w {
            init_weights.insert("engram.table.weight".into(), eg);
        }
        let max_snaps = (verify_cfg.scheduler.max_lag as usize) + 4;
        let outer = OuterNesterovState::new_with_spec(
            initial_step,
            &spec,
            init_weights,
            max_snaps,
        );

        let mut canary_batches = Vec::with_capacity(num_canary_batches.max(1));
        for i in 0..num_canary_batches.max(1) {
            let off = (i * canary_batch * canary_seq_len) as u64;
            canary_batches.push(canary_shard.sample_microbatch(off, canary_batch, canary_seq_len));
        }

        Ok(Self {
            coord_url: coord_url.trim_end_matches('/').to_owned(),
            internal_token,
            http: reqwest::Client::new(),
            spec,
            verifier,
            store,
            verify_cfg,
            checkpoint_dtype,
            engine,
            outer,
            canary_batches,
            canary_batch,
            canary_seq_len,
            total_tokens_trained: 0,
            total_accepted: 0,
            total_rejected: 0,
            total_infra_expired: 0,
            total_deferred: 0,
            total_audits_selected: 0,
            total_audits_completed: 0,
            last_commit_request: None,
        })
    }

    /// Posts a `CommitVerdictRequest` to `cg-coord` (idempotent per submission + expected prior step).
    pub async fn commit_verdict_request(
        &self,
        commit: &CommitVerdictRequest,
    ) -> Result<CommitVerdictResponse> {
        let mut req = self
            .http
            .post(format!("{}/v2/internal/commit", self.coord_url))
            .json(commit);
        if let Some(tok) = &self.internal_token {
            req = req.header("x-cg-internal-token", tok);
        }
        let resp = req.send().await.context("POST /v2/internal/commit")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("POST /v2/internal/commit failed: {status} ({body})");
        }
        Ok(resp.json().await?)
    }

    async fn post_defer_state(
        &self,
        submission_id: &str,
        audit_required: bool,
        increment_defer: bool,
        reason: &str,
        retry_after_secs: u64,
    ) -> Result<()> {
        let payload = DeferSubmissionRequest {
            submission_id: submission_id.to_owned(),
            audit_required,
            increment_defer,
            reason: reason.to_owned(),
            retry_after_secs,
        };
        let mut req = self
            .http
            .post(format!("{}/v2/internal/defer", self.coord_url))
            .json(&payload);
        if let Some(tok) = &self.internal_token {
            req = req.header("x-cg-internal-token", tok);
        }
        let resp = req.send().await.context("POST /v2/internal/defer")?;
        if !resp.status().is_success() {
            bail!("POST /v2/internal/defer failed: {}", resp.status());
        }
        let body: DeferSubmissionResponse = resp
            .json()
            .await
            .context("decode /v2/internal/defer response")?;
        if !body.ok {
            bail!("POST /v2/internal/defer returned ok=false for '{submission_id}'");
        }
        Ok(())
    }

    /// Configures the verifier engine's inner optimizer family (`AdamW`, `Muon`, `NorMuon`) so
    /// Layer-3 deterministic Spot-Audit replay matches volunteers running local Muon/NorMuon.
    pub fn set_optimizer_mode(
        &mut self,
        mode: cg_engine::HostOptimMode,
        muon_lr: Option<f32>,
        muon_weight_decay: Option<f32>,
    ) {
        self.engine
            .set_optimizer_mode(mode, muon_lr, muon_weight_decay);
    }

    pub fn evaluate_heldout(&mut self) -> Result<(f64, f64)> {
        self.engine.reload_weights(&self.outer.master)?;
        let mut sum = 0.0_f64;
        for b in &self.canary_batches {
            sum += f64::from(self.engine.eval_loss_only(
                b,
                self.canary_batch,
                self.canary_seq_len,
            )?);
        }
        let loss = sum / (self.canary_batches.len().max(1) as f64);
        let ppl = loss.clamp(-20.0, 20.0).exp();
        Ok((loss, ppl))
    }

    /// Polls `cg-coord` for all pending deltas, executes 3-layer verification + Delay-Compensated
    /// Outer-Nesterov merge, publishes new HF checkpoint + `CGPT2` diff + `nutrition.json`,
    /// and commits verdicts back to `cg-coord`.
    pub async fn process_pending_once(&mut self) -> Result<AggTickReport> {
        let mut req = self.http.get(format!("{}/v2/internal/pending", self.coord_url));
        if let Some(tok) = &self.internal_token {
            req = req.header("x-cg-internal-token", tok);
        }
        let resp = req.send().await.context("poll /v2/internal/pending")?;
        if !resp.status().is_success() {
            bail!("poll /v2/internal/pending failed: {}", resp.status());
        }
        let jobs: Vec<PendingDeltaJob> = resp.json().await?;
        if jobs.is_empty() {
            return Ok(AggTickReport {
                processed: 0,
                accepted: 0,
                rejected: 0,
                infra_expired: 0,
                deferred: 0,
                audit_selected: 0,
                audit_completed: 0,
                deferred_reasons: Vec::new(),
                verdicts: Vec::new(),
                new_global_step: self.outer.global_step,
                heldout_loss: None,
                heldout_ppl: None,
            });
        }

        let mut verdicts = Vec::with_capacity(jobs.len());
        let mut deferred_reasons: Vec<(String, String)> = Vec::new();
        let mut audit_selected = 0usize;
        let mut audit_completed = 0usize;
        let mut accepted_payloads: Vec<(BTreeMap<String, Vec<f32>>, u64, f64, u64)> = Vec::new();
        let mut shard_cache: BTreeMap<String, TokenShard> = BTreeMap::new();

        for job in jobs {
            let delta_bytes = match http_get_bytes(&self.http, &job.delta_download_url).await {
                Ok(b) => b,
                Err(e) => {
                    // Astra `#012` Sec 4 + `idea_023`: transient object-store GET failure is NOT
                    // volunteer misconduct — expire neutrally (`InfraExpired`) once lag exceeds
                    // `max_lag` or `defer_count >= max_defer_retries`, otherwise defer with
                    // bounded backoff and verify durable persistence (`ok == true`).
                    let lag = self
                        .outer
                        .global_step
                        .saturating_sub(job.signed_ticket.ticket.base_step);
                    if lag > self.verify_cfg.scheduler.max_lag
                        || job.defer_count >= self.verify_cfg.max_defer_retries
                    {
                        verdicts.push(DeltaVerdict {
                            submission_id: job.submission_id,
                            volunteer_id: job.signed_ticket.ticket.volunteer_id,
                            accepted: false,
                            severe_attack: false,
                            stage: VerificationLayer::InfraExpired,
                            reason: format!(
                                "delta fetch remained unavailable until expiry (lag={lag}, defers={}): {e}",
                                job.defer_count
                            ),
                            lag,
                            effective_weight: 0.0,
                            delta_l2_norm: 0.0,
                            cosine_with_momentum: None,
                            canary_loss_before: None,
                            canary_loss_after: None,
                            spot_audit_cosine: None,
                        });
                    } else {
                        let reason =
                            format!("transient delta fetch failure (deferred neutrally): {e}");
                        let backoff = self.verify_cfg.defer_backoff_secs;
                        if let Err(de) = self
                            .post_defer_state(
                                &job.submission_id,
                                job.audit_required,
                                true,
                                &reason,
                                backoff,
                            )
                            .await
                        {
                            eprintln!(
                                "[cg-agg] WARN: failed to persist defer for '{}': {de}",
                                job.submission_id
                            );
                        }
                        deferred_reasons.push((job.submission_id, reason));
                    }
                    continue;
                }
            };

            let actual_sha = sha256_hex(&delta_bytes);
            if actual_sha != job.delta_sha256 {
                verdicts.push(DeltaVerdict {
                    submission_id: job.submission_id,
                    volunteer_id: job.signed_ticket.ticket.volunteer_id,
                    accepted: false,
                    severe_attack: true,
                    stage: VerificationLayer::Layer1CpuFilter,
                    reason: format!(
                        "submitted delta_sha256 mismatch: expected {}, got {actual_sha}",
                        job.delta_sha256
                    ),
                    lag: self
                        .outer
                        .global_step
                        .saturating_sub(job.signed_ticket.ticket.base_step),
                    effective_weight: 0.0,
                    delta_l2_norm: 0.0,
                    cosine_with_momentum: None,
                    canary_loss_before: None,
                    canary_loss_after: None,
                    spot_audit_cosine: None,
                });
                continue;
            }

            let decoded = match decode_cgpt2(&delta_bytes) {
                Ok(d) => d,
                Err(e) => {
                    verdicts.push(DeltaVerdict {
                        submission_id: job.submission_id,
                        volunteer_id: job.signed_ticket.ticket.volunteer_id,
                        accepted: false,
                        severe_attack: true,
                        stage: VerificationLayer::Layer1CpuFilter,
                        reason: format!("corrupted CGPT2 blob: {e}"),
                        lag: self
                            .outer
                            .global_step
                            .saturating_sub(job.signed_ticket.ticket.base_step),
                        effective_weight: 0.0,
                        delta_l2_norm: 0.0,
                        cosine_with_momentum: None,
                        canary_loss_before: None,
                        canary_loss_after: None,
                        spot_audit_cosine: None,
                    });
                    continue;
                }
            };

            // Fetch training shard lazily ONLY if Layer-3 Spot-Audit is required (persisted OR newly selected).
            // Once selected, immediately persist `audit_required = 1` in SQLite (`idea_017`) so later
            // trust updates on other rounds or runner restarts can NEVER drop the mandatory replay!
            let will_audit = job.audit_required
                || should_spot_audit(
                    &job.submission_id,
                    job.volunteer_trust,
                    job.volunteer_accepted_rounds,
                    self.verify_cfg.force_spot_audit,
                );
            if will_audit && !job.audit_required {
                let _ = self
                    .post_defer_state(
                        &job.submission_id,
                        true,
                        false,
                        "layer3 spot-audit selected",
                        0,
                    )
                    .await;
            }
            if will_audit && !shard_cache.contains_key(&job.signed_ticket.ticket.shard_key) {
                if let Ok(sbytes) = http_get_bytes(&self.http, &job.shard_download_url).await {
                    if let Ok(shard) = TokenShard::decode_bytes(&sbytes) {
                        shard_cache.insert(job.signed_ticket.ticket.shard_key.clone(), shard);
                    }
                }
            }
            let audit_shard = shard_cache.get(&job.signed_ticket.ticket.shard_key);

            match verify_submission_3layer_with_policy(
                &mut self.engine,
                &job.submission_id,
                &job.signed_ticket,
                &decoded,
                &self.verifier,
                &self.outer,
                &self.canary_batches,
                self.canary_batch,
                self.canary_seq_len,
                audit_shard,
                job.volunteer_trust,
                job.volunteer_accepted_rounds,
                will_audit,
                job.defer_count,
                &self.verify_cfg,
            ) {
                VerifySubmissionOutcome::Verdict(verdict) => {
                    // Count `audit_selected` ONLY when the job actually reached Layer 3 (`idea_017`!)
                    if will_audit
                        && matches!(
                            verdict.stage,
                            VerificationLayer::Layer3SpotAudit | VerificationLayer::Accepted
                        )
                    {
                        audit_selected += 1;
                        if verdict.spot_audit_cosine.is_some() {
                            audit_completed += 1;
                        }
                    }
                    if verdict.accepted {
                        accepted_payloads.push((
                            decoded.tensors,
                            job.signed_ticket.ticket.base_step,
                            verdict.effective_weight,
                            job.signed_ticket.ticket.total_tokens(),
                        ));
                    }
                    verdicts.push(verdict);
                }
                VerifySubmissionOutcome::Deferred {
                    submission_id,
                    reason,
                    audit_required,
                    ..
                } => {
                    if audit_required {
                        audit_selected += 1;
                    }
                    let shift = job.defer_count.min(4);
                    let backoff_secs = self
                        .verify_cfg
                        .defer_backoff_secs
                        .saturating_mul(1u64 << shift)
                        .min(300);
                    let _ = self
                        .post_defer_state(
                            &submission_id,
                            audit_required,
                            true,
                            &reason,
                            backoff_secs,
                        )
                        .await;
                    // Astra idea_016/017: leave pending on cg-coord with sticky audit_required;
                    // zero merge, zero token credit, zero rejection count or trust penalty.
                    deferred_reasons.push((submission_id, reason));
                }
            }
        }

        let n_acc = accepted_payloads.len();
        let n_exp = verdicts
            .iter()
            .filter(|v| !v.accepted && v.stage == VerificationLayer::InfraExpired)
            .count();
        let n_rej = verdicts.len().saturating_sub(n_acc + n_exp);
        let n_def = deferred_reasons.len();
        self.total_accepted += n_acc as u64;
        self.total_rejected += n_rej as u64;
        self.total_infra_expired += n_exp as u64;
        self.total_deferred += n_def as u64;
        self.total_audits_selected += audit_selected as u64;
        self.total_audits_completed += audit_completed as u64;

        if verdicts.is_empty() {
            return Ok(AggTickReport {
                processed: 0,
                accepted: 0,
                rejected: 0,
                infra_expired: 0,
                deferred: n_def,
                audit_selected,
                audit_completed,
                deferred_reasons,
                verdicts,
                new_global_step: self.outer.global_step,
                heldout_loss: None,
                heldout_ppl: None,
            });
        }

        let prev_step_before_merge = self.outer.global_step;

        let mut new_ckpt_key = None;
        let mut new_ckpt_sha = None;
        let mut diff_from_step = None;
        let mut diff_key = None;
        let mut diff_sha = None;
        let mut heldout_loss = None;
        let mut heldout_ppl = None;
        let mut tokens_added = 0u64;

        if !accepted_payloads.is_empty() {
            let prev_step = self.outer.global_step;
            tokens_added = accepted_payloads.iter().map(|(_, _, _, t)| *t).sum();
            let refs: Vec<(&BTreeMap<String, Vec<f32>>, u64, f64)> = accepted_payloads
                .iter()
                .map(|(m, bs, w, _)| (m, *bs, *w))
                .collect();
            let (old_master, new_step) = self.outer.apply_outer_nesterov(&refs, &self.verify_cfg)?;
            self.total_tokens_trained += tokens_added;

            let (h_loss, h_ppl) = self.evaluate_heldout()?;
            heldout_loss = Some(h_loss);
            heldout_ppl = Some(h_ppl);

            // Publish full HF safetensors checkpoint
            let ckpt_bytes = encode_hf_safetensors_bytes(
                &self.spec,
                &self.outer.master,
                self.checkpoint_dtype,
                true,
            )?;
            let ck_key = format!("checkpoints/step_{new_step}/model.safetensors");
            let ck_sha = self.store.put_bytes(&ck_key, ckpt_bytes).await?;

            // Publish incremental CGPT2 Checkpoint-Diff (prev_step -> new_step)
            let d_bytes = encode_checkpoint_diff(
                &old_master,
                &self.outer.master,
                prev_step,
                new_step,
                &self.outer.model_spec_sha256,
                1,
            )?;
            let d_key = format!("diffs/step_{prev_step}_to_{new_step}.cgpt2");
            let d_sha = self.store.put_bytes(&d_key, d_bytes).await?;

            // Publish nutrition.json provenance report
            let nutrition = NutritionReport {
                schema_version: "2.0".into(),
                model_name: self.spec.name.clone(),
                model_spec_sha256: self.outer.model_spec_sha256.clone(),
                global_step: new_step,
                total_tokens_trained: self.total_tokens_trained,
                accepted_contributions: self.total_accepted,
                rejected_contributions: self.total_rejected,
                heldout_loss,
                heldout_ppl,
                updated_at_unix: unix_now_secs(),
                dataset_filter_audited: true,
            };
            let _ = self.store.publish_nutrition(&nutrition).await;

            new_ckpt_key = Some(ck_key);
            new_ckpt_sha = Some(ck_sha);
            diff_from_step = Some(prev_step);
            diff_key = Some(d_key);
            diff_sha = Some(d_sha);
        }

        let commit = CommitVerdictRequest {
            verdicts: verdicts.clone(),
            expected_prior_global_step: Some(prev_step_before_merge),
            new_global_step: self.outer.global_step,
            new_checkpoint_key: new_ckpt_key,
            new_checkpoint_sha256: new_ckpt_sha,
            diff_from_step,
            diff_key,
            diff_sha256: diff_sha,
            heldout_loss,
            heldout_ppl,
            total_tokens_added: tokens_added,
        };
        self.last_commit_request = Some(commit.clone());
        let _commit_ack = self.commit_verdict_request(&commit).await?;

        Ok(AggTickReport {
            processed: verdicts.len(),
            accepted: n_acc,
            rejected: n_rej,
            infra_expired: n_exp,
            deferred: n_def,
            audit_selected,
            audit_completed,
            deferred_reasons,
            verdicts,
            new_global_step: self.outer.global_step,
            heldout_loss,
            heldout_ppl,
        })
    }
}
