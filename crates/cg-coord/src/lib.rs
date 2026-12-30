//! `crowdgpt-coord` Control Plane Library (Axum HTTP/JSON + SQLite WAL + Equal-Wall-Clock Scheduler).

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use cg_proto::{
    ClusterStatusResponse, CommitVerdictRequest, CommitVerdictResponse, DeferSubmissionRequest,
    DeferSubmissionResponse, HeartbeatRequest, HeartbeatResponse, JobTicket, LeaseRequest,
    LeaseResponse, ModelSpec, PendingDeltaJob, PresignedDownload, SignedTicket,
    SubmitDeltaRequest, SubmitDeltaResponse, TicketSigner, TicketVerifier, VerificationLayer,
    WallClockSchedulerConfig, compute_calibrated_local_steps, resolve_ticket_optim_profile,
    unix_now_secs, update_trust_score, validate_lease_geometry,
};
use cg_storage::{DataPlaneStore, verify_local_url_token};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct CoordConfig {
    pub db_path: PathBuf,
    pub model_spec: ModelSpec,
    pub scheduler: WallClockSchedulerConfig,
    pub default_shard_key: String,
    pub initial_checkpoint_key: String,
    pub initial_checkpoint_sha256: Option<String>,
    pub default_micro_batch: u32,
    pub default_seq_len: u32,
    pub lease_ttl_secs: u64,
    pub max_diff_hops: usize,
    pub internal_token: Option<String>,
    /// Optional versioned inner optimizer profile signed into every issued `JobTicket`
    /// (e.g. `Some("normuon_ns5_fresh_v1")`). `None` emits legacy tickets (`adamw_v1`).
    pub inner_optim_profile: Option<String>,
}

pub struct CoordState {
    pub cfg: CoordConfig,
    pub spec_sha256: String,
    pub signer: TicketSigner,
    pub verifier: TicketVerifier,
    pub store: DataPlaneStore,
    pub db: Mutex<Connection>,
}

impl CoordState {
    pub fn open(cfg: CoordConfig, signer: TicketSigner, store: DataPlaneStore) -> Result<Arc<Self>> {
        // Fail-closed startup validation for signed optimizer profile & exact divisible lease geometry (`idea_019`).
        resolve_ticket_optim_profile(cfg.inner_optim_profile.as_deref())?;
        validate_lease_geometry(
            cfg.scheduler.h_min.max(1),
            cfg.scheduler.tokens_per_step,
            cfg.default_micro_batch,
            cfg.default_seq_len,
        )?;
        validate_lease_geometry(
            cfg.scheduler.h_max.max(cfg.scheduler.h_min.max(1)),
            cfg.scheduler.tokens_per_step,
            cfg.default_micro_batch,
            cfg.default_seq_len,
        )?;
        if cfg.scheduler.h_min == 0 || cfg.scheduler.h_max < cfg.scheduler.h_min {
            anyhow::bail!(
                "invalid scheduler local-step bounds: h_min={}, h_max={}",
                cfg.scheduler.h_min,
                cfg.scheduler.h_max
            );
        }
        if let Some(parent) = cfg.db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&cfg.db_path)
            .with_context(|| format!("open SQLite DB '{}'", cfg.db_path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS cluster_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                global_step INTEGER NOT NULL,
                total_tokens_trained INTEGER NOT NULL,
                accepted_submissions INTEGER NOT NULL,
                rejected_submissions INTEGER NOT NULL,
                latest_checkpoint_key TEXT NOT NULL,
                latest_checkpoint_sha256 TEXT,
                latest_heldout_loss REAL,
                latest_heldout_ppl REAL,
                next_shard_offset INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS checkpoint_diffs (
                from_step INTEGER NOT NULL,
                to_step INTEGER NOT NULL,
                object_key TEXT NOT NULL,
                sha256 TEXT,
                PRIMARY KEY (from_step, to_step)
            );

            CREATE TABLE IF NOT EXISTS volunteers (
                volunteer_id TEXT PRIMARY KEY,
                backend TEXT NOT NULL,
                device_name TEXT NOT NULL,
                vram_bytes INTEGER NOT NULL,
                precision TEXT NOT NULL,
                calibrated_tok_s REAL NOT NULL,
                trust_score REAL NOT NULL,
                accepted_rounds INTEGER NOT NULL,
                rejected_rounds INTEGER NOT NULL,
                last_seen_unix INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS leases (
                ticket_id TEXT PRIMARY KEY,
                volunteer_id TEXT NOT NULL,
                base_step INTEGER NOT NULL,
                signed_ticket_json TEXT NOT NULL,
                shard_key TEXT NOT NULL,
                shard_offset_tokens INTEGER NOT NULL,
                local_steps INTEGER NOT NULL,
                upload_key TEXT NOT NULL,
                status TEXT NOT NULL,
                issued_at_unix INTEGER NOT NULL,
                expires_at_unix INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                volunteer_id TEXT NOT NULL,
                base_step INTEGER NOT NULL,
                signed_ticket_json TEXT NOT NULL,
                delta_object_key TEXT NOT NULL,
                delta_sha256 TEXT NOT NULL,
                delta_bytes INTEGER NOT NULL,
                mean_train_loss REAL NOT NULL,
                observed_tok_s REAL NOT NULL,
                wall_secs REAL NOT NULL,
                status TEXT NOT NULL,
                verdict_json TEXT,
                created_at_unix INTEGER NOT NULL,
                audit_required INTEGER NOT NULL DEFAULT 0,
                defer_count INTEGER NOT NULL DEFAULT 0,
                last_defer_reason TEXT,
                next_retry_after_unix INTEGER NOT NULL DEFAULT 0
            );
            ",
        )?;

        // Idempotent schema migration for pre-existing coordinator SQLite databases (`idea_017`).
        let _ = conn.execute(
            "ALTER TABLE submissions ADD COLUMN audit_required INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = conn.execute(
            "ALTER TABLE submissions ADD COLUMN defer_count INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let _ = conn.execute(
            "ALTER TABLE submissions ADD COLUMN last_defer_reason TEXT",
            [],
        );
        let _ = conn.execute(
            "ALTER TABLE submissions ADD COLUMN next_retry_after_unix INTEGER NOT NULL DEFAULT 0",
            [],
        );

        conn.execute(
            "INSERT OR IGNORE INTO cluster_state
             (id, global_step, total_tokens_trained, accepted_submissions, rejected_submissions,
              latest_checkpoint_key, latest_checkpoint_sha256, latest_heldout_loss, latest_heldout_ppl, next_shard_offset)
             VALUES (1, 0, 0, 0, 0, ?1, ?2, NULL, NULL, 0)",
            params![cfg.initial_checkpoint_key, cfg.initial_checkpoint_sha256],
        )?;

        let spec_sha256 = cfg.model_spec.spec_sha256();
        let verifier = signer.verifier();
        Ok(Arc::new(Self {
            cfg,
            spec_sha256,
            signer,
            verifier,
            store,
            db: Mutex::new(conn),
        }))
    }
}

fn check_internal_auth(state: &CoordState, headers: &HeaderMap) -> Result<(), (StatusCode, String)> {
    if let Some(expected) = &state.cfg.internal_token {
        let provided = headers
            .get("x-cg-internal-token")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if provided != expected {
            return Err((StatusCode::UNAUTHORIZED, "missing or invalid internal token".into()));
        }
    }
    Ok(())
}

fn resolve_weight_downloads(
    conn: &Connection,
    state: &CoordState,
    cached_step: Option<u64>,
    cumulative_diff_hops: u32,
    global_step: u64,
    latest_ckpt_key: &str,
    latest_ckpt_sha: Option<String>,
) -> Result<Vec<PresignedDownload>> {
    // Already synced to current global_step (and still within cumulative diff depth cap) -> zero download!
    if cached_step == Some(global_step)
        && (cumulative_diff_hops as usize) < state.cfg.max_diff_hops.max(1)
    {
        return Ok(Vec::new());
    }

    // Try finding an incremental Checkpoint-Diff chain `cached_step -> ... -> global_step`
    // while bounding TOTAL cumulative INT4 diff hops since the volunteer's last clean full refresh!
    let prior_hops = cumulative_diff_hops as usize;
    if let Some(start) = cached_step {
        if start < global_step
            && prior_hops < state.cfg.max_diff_hops
            && (global_step - start) as usize <= state.cfg.max_diff_hops.saturating_sub(prior_hops)
        {
            let mut stmt = conn.prepare(
                "SELECT from_step, to_step, object_key, sha256 FROM checkpoint_diffs WHERE from_step >= ?1 AND to_step <= ?2",
            )?;
            let rows = stmt.query_map(params![start as i64, global_step as i64], |r| {
                Ok((
                    r.get::<_, i64>(0)? as u64,
                    r.get::<_, i64>(1)? as u64,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                ))
            })?;
            let mut edges: HashMap<u64, Vec<(u64, String, Option<String>)>> = HashMap::new();
            for row in rows {
                let (f, t, k, s) = row?;
                edges.entry(f).or_default().push((t, k, s));
            }
            // Greedy longest-jump chain from `start` to `global_step`
            let mut chain = Vec::new();
            let mut cur = start;
            while cur < global_step {
                let Some(nexts) = edges.get(&cur) else {
                    chain.clear();
                    break;
                };
                // Pick the jump with highest `to_step <= global_step`
                let best = nexts
                    .iter()
                    .filter(|(to, _, _)| *to <= global_step && *to > cur)
                    .max_by_key(|(to, _, _)| *to);
                let Some((to, key, sha)) = best else {
                    chain.clear();
                    break;
                };
                let url = state.store.presign_get(key, state.cfg.lease_ttl_secs)?;
                chain.push(PresignedDownload {
                    key: key.clone(),
                    url,
                    sha256: sha.clone(),
                    is_diff: true,
                    from_step: Some(cur),
                    to_step: *to,
                });
                cur = *to;
            }
            if cur == global_step
                && !chain.is_empty()
                && prior_hops.saturating_add(chain.len()) <= state.cfg.max_diff_hops
            {
                return Ok(chain);
            }
        }
    }

    // Fallback: full latest checkpoint
    let url = state
        .store
        .presign_get(latest_ckpt_key, state.cfg.lease_ttl_secs)?;
    Ok(vec![PresignedDownload {
        key: latest_ckpt_key.to_owned(),
        url,
        sha256: latest_ckpt_sha,
        is_diff: false,
        from_step: None,
        to_step: global_step,
    }])
}

async fn handle_health() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn handle_status(
    State(state): State<Arc<CoordState>>,
) -> Result<Json<ClusterStatusResponse>, (StatusCode, String)> {
    let conn = state.db.lock().unwrap();
    let now = unix_now_secs() as i64;
    let (global_step, total_tokens, accepted, rejected, h_loss, h_ppl): (
        i64,
        i64,
        i64,
        i64,
        Option<f64>,
        Option<f64>,
    ) = conn
        .query_row(
            "SELECT global_step, total_tokens_trained, accepted_submissions, rejected_submissions,
                    latest_heldout_loss, latest_heldout_ppl
             FROM cluster_state WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let active_leases: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM leases WHERE status = 'active' AND expires_at_unix >= ?1",
            params![now],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let pending_submissions: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM submissions WHERE status = 'pending'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let infra_expired_submissions: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM submissions WHERE status = 'infra_expired'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);

    Ok(Json(ClusterStatusResponse {
        model_name: state.cfg.model_spec.name.clone(),
        model_spec_sha256: state.spec_sha256.clone(),
        global_step: global_step as u64,
        total_tokens_trained: total_tokens as u64,
        active_leases: active_leases as usize,
        pending_submissions: pending_submissions as usize,
        accepted_submissions: accepted as u64,
        rejected_submissions: rejected as u64,
        infra_expired_submissions: infra_expired_submissions as u64,
        latest_heldout_loss: h_loss,
        latest_heldout_ppl: h_ppl,
        coord_public_key_hex: state.signer.public_key_hex(),
        scheduler: state.cfg.scheduler,
        inner_optim_profile: state.cfg.inner_optim_profile.clone(),
    }))
}

async fn handle_lease(
    State(state): State<Arc<CoordState>>,
    Json(req): Json<LeaseRequest>,
) -> Result<Json<LeaseResponse>, (StatusCode, String)> {
    let now = unix_now_secs();
    let conn = state.db.lock().unwrap();

    // Expire stale leases opportunistically
    let _ = conn.execute(
        "UPDATE leases SET status = 'expired' WHERE status = 'active' AND expires_at_unix < ?1",
        params![now as i64],
    );

    // Upsert volunteer profile (preserving existing trust & round history!)
    let existing_trust: Option<f64> = conn
        .query_row(
            "SELECT trust_score FROM volunteers WHERE volunteer_id = ?1",
            params![req.volunteer_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if existing_trust.is_none() {
        conn.execute(
            "INSERT INTO volunteers
             (volunteer_id, backend, device_name, vram_bytes, precision, calibrated_tok_s,
              trust_score, accepted_rounds, rejected_rounds, last_seen_unix)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0.25, 0, 0, ?7)",
            params![
                req.volunteer_id,
                req.hardware.backend,
                req.hardware.device_name,
                req.hardware.vram_bytes as i64,
                req.hardware.precision,
                req.hardware.calibrated_tok_s,
                now as i64,
            ],
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    } else {
        conn.execute(
            "UPDATE volunteers SET backend=?2, device_name=?3, vram_bytes=?4, precision=?5,
             calibrated_tok_s=?6, last_seen_unix=?7 WHERE volunteer_id=?1",
            params![
                req.volunteer_id,
                req.hardware.backend,
                req.hardware.device_name,
                req.hardware.vram_bytes as i64,
                req.hardware.precision,
                req.hardware.calibrated_tok_s,
                now as i64,
            ],
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }

    let (global_step, ckpt_key, ckpt_sha, shard_offset): (i64, String, Option<String>, i64) = conn
        .query_row(
            "SELECT global_step, latest_checkpoint_key, latest_checkpoint_sha256, next_shard_offset
             FROM cluster_state WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let local_steps =
        compute_calibrated_local_steps(req.hardware.calibrated_tok_s, &state.cfg.scheduler);
    let tokens_per_step = state.cfg.scheduler.tokens_per_step;
    // Astra `idea_019`: validate positive, overflow-checked, exact-divisible geometry BEFORE advancing cursor!
    let geom = validate_lease_geometry(
        local_steps,
        tokens_per_step,
        state.cfg.default_micro_batch,
        state.cfg.default_seq_len,
    )
    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let job_tokens = geom.total_tokens;

    // Advance global shard offset so parallel volunteers train on disjoint data slices!
    conn.execute(
        "UPDATE cluster_state SET next_shard_offset = next_shard_offset + ?1 WHERE id = 1",
        params![job_tokens as i64],
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let ticket_id = Uuid::new_v4().to_string();
    let upload_key = format!("deltas/step_{global_step}/{ticket_id}.cgpt2");
    let seed = (global_step as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(shard_offset as u64)
        .wrapping_add(17);

    let ticket = JobTicket {
        ticket_id: ticket_id.clone(),
        volunteer_id: req.volunteer_id.clone(),
        base_step: global_step as u64,
        model_spec_sha256: state.spec_sha256.clone(),
        shard_key: state.cfg.default_shard_key.clone(),
        shard_offset_tokens: shard_offset as u64,
        local_steps,
        tokens_per_step,
        micro_batch: state.cfg.default_micro_batch,
        seq_len: state.cfg.default_seq_len,
        seed,
        upload_key: upload_key.clone(),
        issued_at_unix: now,
        expires_at_unix: now + state.cfg.lease_ttl_secs,
        inner_optim_profile: state.cfg.inner_optim_profile.clone(),
    };
    let signed_ticket = state
        .signer
        .sign(ticket.clone())
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let signed_json = serde_json::to_string(&signed_ticket)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    conn.execute(
        "INSERT INTO leases
         (ticket_id, volunteer_id, base_step, signed_ticket_json, shard_key, shard_offset_tokens,
          local_steps, upload_key, status, issued_at_unix, expires_at_unix)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'active', ?9, ?10)",
        params![
            ticket_id,
            req.volunteer_id,
            global_step,
            signed_json,
            ticket.shard_key,
            shard_offset,
            local_steps as i64,
            upload_key,
            now as i64,
            (now + state.cfg.lease_ttl_secs) as i64,
        ],
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let weight_downloads = resolve_weight_downloads(
        &conn,
        &state,
        req.cached_step,
        req.cumulative_diff_hops.unwrap_or(0),
        global_step as u64,
        &ckpt_key,
        ckpt_sha,
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let shard_download_url = state
        .store
        .presign_get(&ticket.shard_key, state.cfg.lease_ttl_secs)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let delta_upload_url = state
        .store
        .presign_put(&upload_key, state.cfg.lease_ttl_secs)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(LeaseResponse {
        signed_ticket,
        model_spec: state.cfg.model_spec.clone(),
        weight_downloads,
        shard_download_url,
        delta_upload_url,
        coord_public_key_hex: state.signer.public_key_hex(),
    }))
}

async fn handle_heartbeat(
    State(state): State<Arc<CoordState>>,
    Json(req): Json<HeartbeatRequest>,
) -> Result<Json<HeartbeatResponse>, (StatusCode, String)> {
    let conn = state.db.lock().unwrap();
    let global_step: i64 = conn
        .query_row("SELECT global_step FROM cluster_state WHERE id = 1", [], |r| r.get(0))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let base_step: Option<i64> = conn
        .query_row(
            "SELECT base_step FROM leases WHERE ticket_id = ?1 AND volunteer_id = ?2",
            params![req.ticket_id, req.volunteer_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let lag = base_step
        .map(|b| (global_step as u64).saturating_sub(b as u64))
        .unwrap_or(0);
    let _ = conn.execute(
        "UPDATE volunteers SET last_seen_unix = ?2, calibrated_tok_s = 0.7 * calibrated_tok_s + 0.3 * ?3
         WHERE volunteer_id = ?1",
        params![req.volunteer_id, unix_now_secs() as i64, req.observed_tok_s.max(1.0)],
    );

    Ok(Json(HeartbeatResponse {
        ok: base_step.is_some(),
        current_global_step: global_step as u64,
        should_abort_stale: lag > state.cfg.scheduler.max_lag,
    }))
}

async fn handle_submit(
    State(state): State<Arc<CoordState>>,
    Json(req): Json<SubmitDeltaRequest>,
) -> Result<Json<SubmitDeltaResponse>, (StatusCode, String)> {
    state
        .verifier
        .verify(&req.signed_ticket, true)
        .map_err(|e| (StatusCode::UNAUTHORIZED, format!("invalid ticket: {e}")))?;

    if req.delta_object_key != req.signed_ticket.ticket.upload_key {
        return Err((
            StatusCode::BAD_REQUEST,
            "delta_object_key does not match signed ticket upload_key".into(),
        ));
    }

    let conn = state.db.lock().unwrap();
    let lease_status: Option<String> = conn
        .query_row(
            "SELECT status FROM leases WHERE ticket_id = ?1",
            params![req.signed_ticket.ticket.ticket_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if lease_status.as_deref() != Some("active") {
        return Err((
            StatusCode::CONFLICT,
            format!("lease '{}' is not active (status={lease_status:?})", req.signed_ticket.ticket.ticket_id),
        ));
    }

    let submission_id = Uuid::new_v4().to_string();
    let signed_json = serde_json::to_string(&req.signed_ticket)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let now = unix_now_secs() as i64;

    conn.execute(
        "UPDATE leases SET status = 'submitted' WHERE ticket_id = ?1",
        params![req.signed_ticket.ticket.ticket_id],
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    conn.execute(
        "INSERT INTO submissions
         (submission_id, ticket_id, volunteer_id, base_step, signed_ticket_json, delta_object_key,
          delta_sha256, delta_bytes, mean_train_loss, observed_tok_s, wall_secs, status, verdict_json, created_at_unix)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 'pending', NULL, ?12)",
        params![
            submission_id,
            req.signed_ticket.ticket.ticket_id,
            req.signed_ticket.ticket.volunteer_id,
            req.signed_ticket.ticket.base_step as i64,
            signed_json,
            req.delta_object_key,
            req.delta_sha256,
            req.delta_bytes as i64,
            f64::from(req.mean_train_loss),
            req.observed_tok_s,
            req.wall_secs,
            now,
        ],
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let global_step: i64 = conn
        .query_row("SELECT global_step FROM cluster_state WHERE id = 1", [], |r| r.get(0))
        .unwrap_or(0);

    Ok(Json(SubmitDeltaResponse {
        submission_id,
        accepted_for_verification: true,
        current_global_step: global_step as u64,
    }))
}

async fn handle_pending(
    State(state): State<Arc<CoordState>>,
    headers: HeaderMap,
) -> Result<Json<Vec<PendingDeltaJob>>, (StatusCode, String)> {
    check_internal_auth(&state, &headers)?;
    let now = unix_now_secs() as i64;
    let conn = state.db.lock().unwrap();
    let mut stmt = conn
        .prepare(
            "SELECT s.submission_id, s.signed_ticket_json, s.delta_object_key, s.delta_sha256,
                    s.delta_bytes, s.mean_train_loss,
                    COALESCE(v.trust_score, 0.25), COALESCE(v.accepted_rounds, 0),
                    COALESCE(s.audit_required, 0), COALESCE(s.defer_count, 0)
             FROM submissions s
             LEFT JOIN volunteers v ON s.volunteer_id = v.volunteer_id
             WHERE s.status = 'pending' AND COALESCE(s.next_retry_after_unix, 0) <= ?1
             ORDER BY s.created_at_unix ASC",
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let rows = stmt
        .query_map(params![now], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)? as u64,
                r.get::<_, f64>(5)? as f32,
                r.get::<_, f64>(6)?,
                r.get::<_, i64>(7)? as u64,
                r.get::<_, i64>(8)? != 0,
                r.get::<_, i64>(9)? as u32,
            ))
        })
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let mut out = Vec::new();
    for row in rows {
        let (sub_id, ticket_json, key, sha, bytes, loss, trust, acc_rounds, audit_req, def_cnt) =
            row.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let signed_ticket: SignedTicket = serde_json::from_str(&ticket_json)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let delta_download_url = state
            .store
            .presign_get(&key, 900)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let shard_download_url = state
            .store
            .presign_get(&signed_ticket.ticket.shard_key, 900)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        out.push(PendingDeltaJob {
            submission_id: sub_id,
            signed_ticket,
            delta_object_key: key,
            delta_sha256: sha,
            delta_bytes: bytes,
            delta_download_url,
            shard_download_url,
            volunteer_trust: trust,
            volunteer_accepted_rounds: acc_rounds,
            mean_train_loss: loss,
            audit_required: audit_req,
            defer_count: def_cnt,
        });
    }
    Ok(Json(out))
}

/// Persists monotonic `audit_required` selection and optional deferral backoff in SQLite (`idea_017`).
async fn handle_defer(
    State(state): State<Arc<CoordState>>,
    headers: HeaderMap,
    Json(req): Json<DeferSubmissionRequest>,
) -> Result<Json<DeferSubmissionResponse>, (StatusCode, String)> {
    check_internal_auth(&state, &headers)?;
    let now = unix_now_secs() as i64;
    let retry_at = if req.increment_defer {
        now.saturating_add(req.retry_after_secs as i64)
    } else {
        0
    };
    let inc = if req.increment_defer { 1i64 } else { 0i64 };
    let audit_flag = if req.audit_required { 1i64 } else { 0i64 };
    let conn = state.db.lock().unwrap();
    let updated = conn
        .execute(
            "UPDATE submissions
             SET audit_required = CASE WHEN ?2 != 0 THEN 1 ELSE audit_required END,
                 defer_count = defer_count + ?3,
                 last_defer_reason = CASE WHEN ?3 != 0 THEN ?4 ELSE last_defer_reason END,
                 next_retry_after_unix = CASE WHEN ?3 != 0 THEN ?5 ELSE next_retry_after_unix END
             WHERE submission_id = ?1 AND status = 'pending'",
            params![req.submission_id, audit_flag, inc, req.reason, retry_at],
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let (audit_required, defer_count): (bool, u32) = conn
        .query_row(
            "SELECT COALESCE(audit_required, 0), COALESCE(defer_count, 0) FROM submissions WHERE submission_id = ?1",
            params![req.submission_id],
            |r| Ok((r.get::<_, i64>(0)? != 0, r.get::<_, i64>(1)? as u32)),
        )
        .optional()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .unwrap_or((false, 0));

    Ok(Json(DeferSubmissionResponse {
        ok: updated > 0,
        audit_required,
        defer_count,
    }))
}

async fn handle_commit(
    State(state): State<Arc<CoordState>>,
    headers: HeaderMap,
    Json(req): Json<CommitVerdictRequest>,
) -> Result<Json<CommitVerdictResponse>, (StatusCode, String)> {
    check_internal_auth(&state, &headers)?;
    let mut conn = state.db.lock().unwrap();
    let tx = conn
        .transaction()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let (cur_global_step, cur_total_tokens, cur_latest_ckpt): (i64, i64, String) = tx
        .query_row(
            "SELECT global_step, total_tokens_trained, latest_checkpoint_key FROM cluster_state WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Astra `idea_022`: reject duplicate `submission_id` entries inside one commit batch
    // BEFORE any lookup or write so a repeated row can never inflate `total_tokens_added`!
    {
        let mut seen = std::collections::HashSet::with_capacity(req.verdicts.len());
        for v in &req.verdicts {
            if !seen.insert(v.submission_id.as_str()) {
                return Err((
                    StatusCode::CONFLICT,
                    format!(
                        "duplicate submission_id '{}' in commit batch rejected",
                        v.submission_id
                    ),
                ));
            }
        }
    }

    // Check ALL submissions in the batch BEFORE mutating anything (`idea_017` + Astra `#012` Sec 4!).
    let mut pending_indices: Vec<usize> = Vec::new();
    let mut terminal_count = 0usize;
    for (idx, v) in req.verdicts.iter().enumerate() {
        let cur_status: Option<String> = tx
            .query_row(
                "SELECT status FROM submissions WHERE submission_id = ?1",
                params![v.submission_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        match cur_status.as_deref() {
            Some("pending") => pending_indices.push(idx),
            Some(_) => terminal_count += 1,
            None => {
                return Err((
                    StatusCode::CONFLICT,
                    format!("unknown submission_id '{}' in commit batch", v.submission_id),
                ));
            }
        }
    }

    // Astra `#012` Sec 4: reject partial-overlap mixed `[already_terminal, pending]` batches
    // with CONFLICT and ZERO mutations (never silently install a full merged checkpoint or charge
    // full `total_tokens_added` for a partially stale batch!).
    if !pending_indices.is_empty() && terminal_count > 0 {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "partial-overlap commit batch rejected: {} pending and {} already terminal rows",
                pending_indices.len(),
                terminal_count
            ),
        ));
    }

    // Idempotent exact-retry path (e.g. lost HTTP ACK after SQLite already committed this batch!):
    // If ZERO verdicts remain pending AND checkpoint/step state matches the committed batch,
    // return `ok: true` with ZERO mutations to step, tokens, weights, or trust counters!
    if pending_indices.is_empty() && !req.verdicts.is_empty() {
        let ckpt_matches = match &req.new_checkpoint_key {
            Some(k) => (cur_global_step as u64) == req.new_global_step && &cur_latest_ckpt == k,
            None => true,
        };
        if ckpt_matches {
            tx.commit()
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            return Ok(Json(CommitVerdictResponse {
                ok: true,
                global_step: cur_global_step as u64,
                total_tokens_trained: cur_total_tokens as u64,
            }));
        }
        return Err((
            StatusCode::CONFLICT,
            format!(
                "all-terminal commit batch conflicts with current head step={cur_global_step} ckpt='{cur_latest_ckpt}'"
            ),
        ));
    }

    // Enforce expected prior global_step BEFORE mutating any pending row or cluster_state!
    if req.new_checkpoint_key.is_some() {
        if let Some(expected_prev) = req.expected_prior_global_step {
            if cur_global_step as u64 != expected_prev {
                return Err((
                    StatusCode::CONFLICT,
                    format!(
                        "commit global_step conflict: expected prior global_step={expected_prev}, actual={cur_global_step}"
                    ),
                ));
            }
        }
    }

    let mut n_acc = 0i64;
    let mut n_rej = 0i64;

    for idx in pending_indices {
        let v = &req.verdicts[idx];
        let is_infra_expired = v.stage == VerificationLayer::InfraExpired && !v.accepted;
        let status = if v.accepted {
            "accepted"
        } else if is_infra_expired {
            "infra_expired"
        } else {
            "rejected"
        };
        let v_json = serde_json::to_string(v)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let changed = tx
            .execute(
                "UPDATE submissions SET status = ?2, verdict_json = ?3 WHERE submission_id = ?1 AND status = 'pending'",
                params![v.submission_id, status, v_json],
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        if changed == 0 {
            continue;
        }

        // Neutral `infra_expired` leaves volunteer trust, accepted_rounds, rejected_rounds,
        // and cluster accepted/rejected counters strictly untouched (`idea_017`)!
        if is_infra_expired {
            continue;
        }

        if v.accepted {
            n_acc += 1;
        } else {
            n_rej += 1;
        }

        // Update volunteer trust score & counters
        let cur_trust: Option<f64> = tx
            .query_row(
                "SELECT trust_score FROM volunteers WHERE volunteer_id = ?1",
                params![v.volunteer_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        if let Some(t) = cur_trust {
            let new_t = update_trust_score(t, v.accepted, v.severe_attack);
            if v.accepted {
                tx.execute(
                    "UPDATE volunteers SET trust_score = ?2, accepted_rounds = accepted_rounds + 1 WHERE volunteer_id = ?1",
                    params![v.volunteer_id, new_t],
                )
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            } else {
                tx.execute(
                    "UPDATE volunteers SET trust_score = ?2, rejected_rounds = rejected_rounds + 1 WHERE volunteer_id = ?1",
                    params![v.volunteer_id, new_t],
                )
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            }
        }
    }

    // Record optional incremental Checkpoint-Diff edge (only when new accepted verdicts transitioned!)
    if n_acc > 0 {
        if let (Some(from_step), Some(diff_key)) = (req.diff_from_step, &req.diff_key) {
            tx.execute(
                "INSERT OR REPLACE INTO checkpoint_diffs (from_step, to_step, object_key, sha256)
                 VALUES (?1, ?2, ?3, ?4)",
                params![from_step as i64, req.new_global_step as i64, diff_key, req.diff_sha256],
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        }
    }

    // Advance cluster state only for newly transitioned verdicts
    if n_acc > 0 {
        if let Some(ckpt_key) = &req.new_checkpoint_key {
            tx.execute(
                "UPDATE cluster_state
                 SET global_step = ?1,
                     total_tokens_trained = total_tokens_trained + ?2,
                     accepted_submissions = accepted_submissions + ?3,
                     rejected_submissions = rejected_submissions + ?4,
                     latest_checkpoint_key = ?5,
                     latest_checkpoint_sha256 = ?6,
                     latest_heldout_loss = COALESCE(?7, latest_heldout_loss),
                     latest_heldout_ppl = COALESCE(?8, latest_heldout_ppl)
                 WHERE id = 1",
                params![
                    req.new_global_step as i64,
                    req.total_tokens_added as i64,
                    n_acc,
                    n_rej,
                    ckpt_key,
                    req.new_checkpoint_sha256,
                    req.heldout_loss,
                    req.heldout_ppl,
                ],
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        }
    } else if n_rej > 0 {
        tx.execute(
            "UPDATE cluster_state
             SET accepted_submissions = accepted_submissions + ?1,
                 rejected_submissions = rejected_submissions + ?2
             WHERE id = 1",
            params![n_acc, n_rej],
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }

    let (global_step, total_tokens): (i64, i64) = tx
        .query_row(
            "SELECT global_step, total_tokens_trained FROM cluster_state WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    tx.commit()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(CommitVerdictResponse {
        ok: true,
        global_step: global_step as u64,
        total_tokens_trained: total_tokens as u64,
    }))
}

#[derive(Deserialize)]
struct PresignQuery {
    op: String,
    exp: u64,
    sig: String,
}

async fn handle_local_object_get(
    State(state): State<Arc<CoordState>>,
    AxumPath(key): AxumPath<String>,
    Query(q): Query<PresignQuery>,
) -> Result<Bytes, (StatusCode, String)> {
    let DataPlaneStore::Local(local) = &state.store else {
        return Err((StatusCode::NOT_FOUND, "local object plane disabled".into()));
    };
    if q.op != "get" {
        return Err((StatusCode::FORBIDDEN, "presigned URL is not authorized for GET".into()));
    }
    verify_local_url_token(&local.signing_secret, "get", &key, q.exp, &q.sig)
        .map_err(|e| (StatusCode::FORBIDDEN, e.to_string()))?;
    let bytes = local
        .get_bytes_sync(&key)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    Ok(Bytes::from(bytes))
}

async fn handle_local_object_put(
    State(state): State<Arc<CoordState>>,
    AxumPath(key): AxumPath<String>,
    Query(q): Query<PresignQuery>,
    body: Bytes,
) -> Result<StatusCode, (StatusCode, String)> {
    let DataPlaneStore::Local(local) = &state.store else {
        return Err((StatusCode::NOT_FOUND, "local object plane disabled".into()));
    };
    if q.op != "put" {
        return Err((StatusCode::FORBIDDEN, "presigned URL is not authorized for PUT".into()));
    }
    verify_local_url_token(&local.signing_secret, "put", &key, q.exp, &q.sig)
        .map_err(|e| (StatusCode::FORBIDDEN, e.to_string()))?;
    local
        .put_bytes_sync(&key, &body)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(StatusCode::OK)
}

/// Builds the Axum router for `crowdgpt-coord`.
pub fn build_router(state: Arc<CoordState>) -> Router {
    Router::new()
        .route("/v2/health", get(handle_health))
        .route("/v2/status", get(handle_status))
        .route("/v2/lease", post(handle_lease))
        .route("/v2/heartbeat", post(handle_heartbeat))
        .route("/v2/submit", post(handle_submit))
        .route("/v2/internal/pending", get(handle_pending))
        .route("/v2/internal/defer", post(handle_defer))
        .route("/v2/internal/commit", post(handle_commit))
        .route(
            "/v2/objects/{*key}",
            get(handle_local_object_get)
                .put(handle_local_object_put)
                .layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .with_state(state)
}

/// Binds a live TCP listener (`127.0.0.1:0` supported!) and spawns `crowdgpt-coord` on Tokio.
pub async fn spawn_coord_server(
    bind_addr: &str,
    state: Arc<CoordState>,
) -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("bind coord listener '{bind_addr}'"))?;
    let local_addr = listener.local_addr()?;
    let url = format!("http://{local_addr}");
    let app = build_router(state);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok((url, handle))
}
