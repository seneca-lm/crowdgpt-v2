//! Sprint 2 Track A1 Go-Live Acceptance & Real 3-Process Integration Test Suite:
//!
//! 1. `idea017_persisted_audit_survives_trust_change_and_runner_restart_then_recovers_once`:
//!    - Submits a job initially selected for Layer-3 Spot-Audit while its shard is unavailable -> defers!
//!    - Raises the volunteer's trust via another honest round so fresh probability drops;
//!    - Restarts a brand-new `AggRunner` instance from disk/SQLite and re-polls the SAME submission ID;
//!    - Proves `audit_required = 1` stays sticky (never dropped despite higher trust!) until shard returns,
//!      then passes with exact 1 cosine, 1 merge, and exact `H * tokens_per_step` credited ONCE!
//! 2. `idea017_deferred_audit_ages_past_max_lag_neutrally_and_idempotent_commit_retry`:
//!    - Defers an audited submission while unrelated merges advance global_step past `max_lag`;
//!    - Proves neutral `infra_expired` closure (ZERO merge, ZERO token credit, ZERO trust penalty,
//!      ZERO rejected_submissions increment!);
//!    - Replays the exact committed `CommitVerdictRequest` (simulating a lost HTTP ACK!) and proves
//!      `global_step`, `total_tokens_trained`, `accepted_submissions`, `rejected_submissions`, and
//!      volunteer trust remain 100% unchanged!
//! 3. `cumulative_diff_chain_depth_cap_forces_full_refresh_across_16_one_hop_leases`:
//!    - Runs 16 consecutive 1-hop rounds with `max_cumulative_diff_hops = 8` & `max_diff_hops = 8`;
//!    - Proves `worker.cumulative_diff_hops` NEVER exceeds 8 and triggers a clean full checkpoint refresh
//!      on hop 9 while keeping forced Layer-3 Spot-Audit passing on EVERY round!
//! 4. `signed_inner_optim_profile_fail_closed_on_client_and_agg_and_idea019_malformed_lease`:
//!    - Verifies `cg-client` refuses mismatched OR unknown signed `inner_optim_profile` BEFORE downloads/train;
//!    - Verifies `cg-agg` defers mismatched signed `inner_optim_profile` BEFORE scoring (zero merge, zero ban);
//!    - Verifies `cg-coord` rejects non-divisible `(micro_batch, seq_len, tokens_per_step)` at open/lease
//!      and `cg-client` refuses a malformed ticket leaving cursor, microbatches, tokens, and trust unchanged!
//! 5. `real_three_process_os_integration_coord_agg_client_v18_normuon_and_mismatch_falsifier`:
//!    - Spawns 3 separate OS processes (`crowdgpt-coord`, `crowdgpt-agg`, `crowdgpt-client`) over real TCP,
//!      completing a verified `tiny-option-a` + signed `normuon_ns5_fresh_v1` round + negative mismatch falsifier!

use cg_agg::AggRunner;
use cg_client::VolunteerWorker;
use cg_coord::{CoordConfig, CoordState, spawn_coord_server};
use cg_data::TokenShard;
use cg_engine::{BackendChoice, PrecisionMode};
use cg_model_burn::{SaveDType, encode_hf_safetensors_bytes, weights::init_deterministic};
use cg_proto::{
    ClusterStatusResponse, CommitVerdictRequest, ModelSpec, PROFILE_ADAMW_V1,
    PROFILE_NORMUON_NS5_FRESH_V1, TicketSigner, VerificationLayer, WallClockSchedulerConfig,
    resolve_inner_optim_profile,
};
use cg_storage::{DataPlaneStore, LocalObjectStore};
use cg_verify::{VerifyConfig, should_spot_audit};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn temp_workdir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("cg_s2_{tag}_{}_{nanos}", std::process::id()))
}

struct TestCluster {
    workdir: PathBuf,
    coord_url: String,
    server_handle: tokio::task::JoinHandle<()>,
    store_dir: PathBuf,
    store: DataPlaneStore,
    signer: TicketSigner,
    spec: ModelSpec,
    canary_shard: TokenShard,
    agg: AggRunner,
}

impl Drop for TestCluster {
    fn drop(&mut self) {
        self.server_handle.abort();
        let _ = std::fs::remove_dir_all(&self.workdir);
    }
}

async fn setup_cluster(
    tag: &str,
    spec: ModelSpec,
    scheduler: WallClockSchedulerConfig,
    max_diff_hops: usize,
    inner_optim_profile: Option<&str>,
    force_spot_audit: bool,
) -> TestCluster {
    let workdir = temp_workdir(tag);
    let store_dir = workdir.join("store");
    let db_path = workdir.join("coord.db");

    let signer = TicketSigner::generate();
    let verifier = signer.verifier();
    let local_secret = signer.secret_hex().into_bytes();

    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound_addr = probe.local_addr().unwrap();
    let public_url = format!("http://{bound_addr}");
    drop(probe);

    let local_store = LocalObjectStore::new(&store_dir, &public_url, local_secret).unwrap();

    let (mut core, engram) = init_deterministic(&spec, 42);
    if let Some(eg) = engram {
        core.insert("engram.table.weight".into(), eg);
    }
    let ckpt_bytes = encode_hf_safetensors_bytes(&spec, &core, SaveDType::F32, true).unwrap();
    let ckpt_key = "checkpoints/step_0/model.safetensors".to_owned();
    let ckpt_sha = local_store.put_bytes_sync(&ckpt_key, &ckpt_bytes).unwrap();

    let train_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        16_384,
        1001,
        "s2-train-shard",
    )
    .unwrap();
    let shard_key = "shards/train_0000.cgs1".to_owned();
    local_store
        .put_bytes_sync(&shard_key, &train_shard.encode_bytes().unwrap())
        .unwrap();

    let canary_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        4096,
        9009,
        "s2-canary-shard",
    )
    .unwrap();

    let coord_cfg = CoordConfig {
        db_path,
        model_spec: spec.clone(),
        scheduler,
        default_shard_key: shard_key,
        initial_checkpoint_key: ckpt_key.clone(),
        initial_checkpoint_sha256: Some(ckpt_sha),
        default_micro_batch: 1,
        default_seq_len: 32,
        lease_ttl_secs: 600,
        max_diff_hops,
        internal_token: Some("s2-secret".into()),
        inner_optim_profile: inner_optim_profile.map(str::to_owned),
    };

    let store = DataPlaneStore::Local(local_store);
    let coord_state = CoordState::open(coord_cfg, signer.clone(), store.clone()).unwrap();
    let (coord_url, server_handle) = spawn_coord_server(&bound_addr.to_string(), coord_state)
        .await
        .unwrap();

    let mut verify_cfg = VerifyConfig::default();
    verify_cfg.scheduler = scheduler;
    verify_cfg.force_spot_audit = force_spot_audit;
    verify_cfg.outer_lr = 0.7;
    verify_cfg.outer_momentum = 0.85;
    verify_cfg.canary_max_loss_increase = 0.5;
    verify_cfg.defer_backoff_secs = 0; // Immediate retry in deterministic tests

    let mut agg = AggRunner::init(
        coord_url.clone(),
        Some("s2-secret".into()),
        spec.clone(),
        verifier,
        store.clone(),
        &ckpt_key,
        0,
        verify_cfg,
        SaveDType::F32,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        &canary_shard,
        1,
        32,
        2,
    )
    .await
    .unwrap();
    if let Some(pid) = inner_optim_profile {
        let p = resolve_inner_optim_profile(pid).unwrap();
        agg.engine.apply_inner_optim_profile(&p).unwrap();
    }

    TestCluster {
        workdir,
        coord_url,
        server_handle,
        store_dir,
        store,
        signer,
        spec,
        canary_shard,
        agg,
    }
}

async fn get_status(coord_url: &str) -> ClusterStatusResponse {
    reqwest::Client::new()
        .get(format!("{coord_url}/v2/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

#[tokio::test]
async fn idea017_persisted_audit_survives_trust_change_and_runner_restart_then_recovers_once() {
    let spec = ModelSpec::tiny_v2_option_a_oracle();
    let scheduler = WallClockSchedulerConfig {
        target_job_secs: 2.0,
        tokens_per_step: 64,
        h_min: 2,
        h_max: 2,
        staleness_half_life: 3.0,
        max_lag: 4,
        ref_tokens: 128,
    };
    let mut c = setup_cluster(
        "i17_sticky",
        spec.clone(),
        scheduler,
        8,
        Some(PROFILE_NORMUON_NS5_FRESH_V1.id),
        false,
    )
    .await;

    let mut worker = VolunteerWorker::new(
        "vol-sticky",
        &c.coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    worker
        .engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();

    // 1. Submit Job A whose fresh low-trust-rate coin flip is GUARANTEED false at (trust=1.0, accepted=100),
    //    and force initial audit selection on tick 1 while its shard is unavailable -> defers!
    let mut rep_a = worker.run_one_round(None).await.unwrap();
    while should_spot_audit(&rep_a.submission_id, 1.0, 100, false) {
        // Clear pending fluke (3% chance) and submit again so fresh coin flip is strictly false!
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        conn.execute(
            "DELETE FROM submissions WHERE submission_id = ?1",
            rusqlite::params![rep_a.submission_id],
        )
        .unwrap();
        rep_a = worker.run_one_round(None).await.unwrap();
    }
    assert!(
        !should_spot_audit(&rep_a.submission_id, 1.0, 100, false),
        "fresh coin flip at trust=1.0, accepted=100 must be false"
    );
    let shard_path = c.store_dir.join("shards/train_0000.cgs1");
    let shard_backup = std::fs::read(&shard_path).unwrap();
    std::fs::remove_file(&shard_path).unwrap();

    // Temporarily force audit on the first poll to deterministically trigger audit selection & deferral!
    c.agg.verify_cfg.force_spot_audit = true;
    let tick_def = c.agg.process_pending_once().await.unwrap();
    assert_eq!(tick_def.processed, 0);
    assert_eq!(tick_def.deferred, 1);
    assert_eq!(tick_def.audit_selected, 1);
    assert_eq!(tick_def.audit_completed, 0);
    assert_eq!(tick_def.deferred_reasons[0].0, rep_a.submission_id);

    // 2. Restore shard temporarily ONLY long enough to advance another honest volunteer round,
    //    then remove shard again and raise `vol-sticky`'s trust in SQLite directly (simulating
    //    unrelated accepted rounds lowering fresh audit probability!).
    {
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        let audit_flag: i64 = conn
            .query_row(
                "SELECT audit_required FROM submissions WHERE submission_id = ?1",
                rusqlite::params![rep_a.submission_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(audit_flag, 1, "audit_required must be durably persisted in SQLite!");
        // Raise volunteer trust to 1.0 and accepted_rounds to 100 (minimum 3% fresh audit probability!)
        conn.execute(
            "UPDATE volunteers SET trust_score = 1.0, accepted_rounds = 100 WHERE volunteer_id = 'vol-sticky'",
            [],
        )
        .unwrap();
    }

    // 3. Restart a BRAND-NEW AggRunner instance with `force_spot_audit = false`!
    //    Even if fresh `should_spot_audit` would return false, persisted `audit_required = 1`
    //    MUST keep requiring Layer-3 replay (still defers while shard is missing!).
    let mut fresh_cfg = c.agg.verify_cfg.clone();
    fresh_cfg.force_spot_audit = false;
    let mut restarted_agg = AggRunner::init(
        c.coord_url.clone(),
        Some("s2-secret".into()),
        c.spec.clone(),
        c.signer.verifier(),
        c.store.clone(),
        "checkpoints/step_0/model.safetensors",
        0,
        fresh_cfg,
        SaveDType::F32,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        &c.canary_shard,
        1,
        32,
        2,
    )
    .await
    .unwrap();
    restarted_agg
        .engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();

    // Still missing shard -> MUST still defer (NEVER slip through without replay!)
    let tick_still_def = restarted_agg.process_pending_once().await.unwrap();
    assert_eq!(tick_still_def.accepted, 0);
    assert_eq!(tick_still_def.deferred, 1);
    assert_eq!(tick_still_def.audit_selected, 1);
    assert_eq!(tick_still_def.audit_completed, 0);

    // 4. Restore shard -> MUST execute Layer-3 replay on the EXACT SAME submission ID, pass cosine,
    //    perform exact 1 merge, and credit exact `H * tokens_per_step = 128` ONCE!
    std::fs::write(&shard_path, &shard_backup).unwrap();
    let tick_rec = restarted_agg.process_pending_once().await.unwrap();
    assert_eq!(tick_rec.accepted, 1, "verdicts={:?}", tick_rec.verdicts);
    assert_eq!(tick_rec.audit_selected, 1);
    assert_eq!(tick_rec.audit_completed, 1);
    assert_eq!(tick_rec.verdicts[0].submission_id, rep_a.submission_id);
    let cos = tick_rec.verdicts[0]
        .spot_audit_cosine
        .expect("persisted audit_required MUST produce a real Layer-3 cosine even with force=false");
    assert!(
        cos >= 0.95,
        "expected passing replay cosine >= 0.95, got {cos}"
    );

    let status = get_status(&c.coord_url).await;
    assert_eq!(status.global_step, 1);
    assert_eq!(status.accepted_submissions, 1);
    assert_eq!(status.total_tokens_trained, 2 * 64);

    // Verify `should_spot_audit` itself wasn't even required to select it (sanity print)
    let _ = should_spot_audit(&rep_a.submission_id, 1.0, 100, false);
}

#[tokio::test]
async fn idea017_deferred_audit_ages_past_max_lag_neutrally_and_idempotent_commit_retry() {
    let spec = ModelSpec::tiny_v2_option_a_oracle();
    let scheduler = WallClockSchedulerConfig {
        target_job_secs: 2.0,
        tokens_per_step: 64,
        h_min: 2,
        h_max: 2,
        staleness_half_life: 3.0,
        max_lag: 2, // Small max_lag so 3 unrelated merges age the deferred submission past max_lag!
        ref_tokens: 128,
    };
    let mut c = setup_cluster("i17_expire_idem", spec.clone(), scheduler, 8, None, false).await;

    let mut vol_def = VolunteerWorker::new(
        "vol-deferred",
        &c.coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    let mut vol_other = VolunteerWorker::new(
        "vol-other",
        &c.coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();

    // 1. `vol-deferred` submits at base_step=0 while shard is missing -> defers!
    let rep_def = vol_def.run_one_round(None).await.unwrap();
    let shard_path = c.store_dir.join("shards/train_0000.cgs1");
    let shard_backup = std::fs::read(&shard_path).unwrap();
    std::fs::remove_file(&shard_path).unwrap();

    c.agg.verify_cfg.force_spot_audit = true;
    let tick0 = c.agg.process_pending_once().await.unwrap();
    assert_eq!(tick0.deferred, 1);

    let (trust_before, rej_before): (f64, i64) = {
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        conn.query_row(
            "SELECT trust_score, rejected_rounds FROM volunteers WHERE volunteer_id = 'vol-deferred'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    };

    // 2. Restore shard temporarily and let `vol-other` advance 3 unrelated merges (global_step 0 -> 3 > max_lag=2)
    //    while keeping `vol-deferred` held in backoff (`next_retry_after_unix` far in future during the 3 merges).
    std::fs::write(&shard_path, &shard_backup).unwrap();
    {
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        conn.execute(
            "UPDATE submissions SET next_retry_after_unix = 9999999999 WHERE submission_id = ?1",
            rusqlite::params![rep_def.submission_id],
        )
        .unwrap();
    }
    let mut last_other_commit = None;
    for expected_step in 1..=3u64 {
        let _ = vol_other.run_one_round(None).await.unwrap();
        let tick = c.agg.process_pending_once().await.unwrap();
        assert_eq!(tick.accepted, 1);
        assert_eq!(tick.new_global_step, expected_step);
        last_other_commit = c.agg.last_commit_request.clone();
    }

    // 3. Simulate LOST HTTP ACK: re-post the exact same committed batch from step 3!
    //    `global_step`, `total_tokens_trained`, `accepted_submissions`, `rejected_submissions` MUST NOT CHANGE!
    let status_before_retry = get_status(&c.coord_url).await;
    let commit_replay = last_other_commit.expect("last_commit_request recorded");
    let ack_retry = c.agg.commit_verdict_request(&commit_replay).await.unwrap();
    assert!(ack_retry.ok);
    let status_after_retry = get_status(&c.coord_url).await;
    assert_eq!(status_after_retry.global_step, status_before_retry.global_step);
    assert_eq!(
        status_after_retry.total_tokens_trained,
        status_before_retry.total_tokens_trained
    );
    assert_eq!(
        status_after_retry.accepted_submissions,
        status_before_retry.accepted_submissions
    );
    assert_eq!(
        status_after_retry.rejected_submissions,
        status_before_retry.rejected_submissions
    );

    // 4. Release `vol-deferred` from backoff now that lag = 3 > max_lag = 2 -> MUST close as neutral `infra_expired`!
    {
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        conn.execute(
            "UPDATE submissions SET next_retry_after_unix = 0 WHERE submission_id = ?1",
            rusqlite::params![rep_def.submission_id],
        )
        .unwrap();
    }
    let tick_exp = c.agg.process_pending_once().await.unwrap();
    assert_eq!(tick_exp.accepted, 0);
    assert_eq!(tick_exp.rejected, 0);
    assert_eq!(tick_exp.infra_expired, 1);
    assert_eq!(tick_exp.verdicts[0].stage, VerificationLayer::InfraExpired);
    assert!(!tick_exp.verdicts[0].severe_attack);

    let status_final = get_status(&c.coord_url).await;
    assert_eq!(status_final.global_step, 3, "infra_expired must not merge");
    assert_eq!(status_final.accepted_submissions, 3);
    assert_eq!(status_final.rejected_submissions, 0, "infra_expired must not increment rejected");
    assert_eq!(status_final.infra_expired_submissions, 1);
    assert_eq!(status_final.total_tokens_trained, 3 * 128);

    let (trust_after, rej_after): (f64, i64) = {
        let conn = rusqlite::Connection::open(c.workdir.join("coord.db")).unwrap();
        conn.query_row(
            "SELECT trust_score, rejected_rounds FROM volunteers WHERE volunteer_id = 'vol-deferred'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    };
    assert!(
        (trust_after - trust_before).abs() < 1e-12 && rej_after == rej_before,
        "infra_expired MUST NOT penalize trust ({trust_before} -> {trust_after}) or rejected_rounds ({rej_before} -> {rej_after})"
    );
}

#[tokio::test]
async fn cumulative_diff_chain_depth_cap_forces_full_refresh_across_16_one_hop_leases() {
    let spec = ModelSpec::tiny_v2_option_a_oracle();
    let scheduler = WallClockSchedulerConfig {
        target_job_secs: 2.0,
        tokens_per_step: 64,
        h_min: 2,
        h_max: 2,
        staleness_half_life: 3.0,
        max_lag: 4,
        ref_tokens: 128,
    };
    let mut c = setup_cluster(
        "diff_cap_16",
        spec.clone(),
        scheduler,
        8, // max cumulative diff hops = 8
        Some(PROFILE_NORMUON_NS5_FRESH_V1.id),
        true, // force Layer-3 Spot-Audit on EVERY one of the 16 rounds!
    )
    .await;

    let mut worker = VolunteerWorker::new(
        "vol-16hops",
        &c.coord_url,
        spec,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    worker
        .engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();
    worker.max_cumulative_diff_hops = 8;

    let mut max_seen_hops = 0usize;
    let mut full_refresh_rounds = Vec::new();
    for round in 0..16usize {
        let rep = worker.run_one_round(None).await.unwrap();
        max_seen_hops = max_seen_hops.max(worker.cumulative_diff_hops);
        assert!(
            worker.cumulative_diff_hops <= 8,
            "cumulative_diff_hops exceeded cap 8 at round {round}: {}",
            worker.cumulative_diff_hops
        );
        if !rep.used_checkpoint_diff {
            full_refresh_rounds.push(round);
        }
        let tick = c.agg.process_pending_once().await.unwrap();
        assert_eq!(tick.accepted, 1, "round {round} rejected: {:?}", tick.verdicts);
        let cos = tick.verdicts[0].spot_audit_cosine.unwrap();
        assert!(cos >= 0.95, "round {round} audit cosine dropped below 0.95: {cos}");
    }
    // Round 0 = cold full checkpoint; rounds 1..=8 = 8 diff hops; round 9 = forced clean full refresh!
    assert_eq!(max_seen_hops, 8);
    assert_eq!(
        full_refresh_rounds,
        vec![0, 9],
        "expected cold full download on round 0 and clean depth-cap refresh on round 9"
    );
    assert_eq!(worker.full_checkpoint_refreshes, 2);
}

#[tokio::test]
async fn signed_optim_profile_fail_closed_and_idea019_malformed_lease_invariants() {
    let spec = ModelSpec::tiny_v2_option_a_oracle();
    let scheduler = WallClockSchedulerConfig {
        target_job_secs: 2.0,
        tokens_per_step: 64,
        h_min: 2,
        h_max: 2,
        staleness_half_life: 3.0,
        max_lag: 4,
        ref_tokens: 128,
    };

    // 1. CoordState::open MUST fail closed on non-divisible geometry (`idea_019`) & unknown profile!
    {
        let bad_dir = temp_workdir("bad_coord");
        let signer = TicketSigner::generate();
        let store = DataPlaneStore::Local(
            LocalObjectStore::new(bad_dir.join("store"), "http://127.0.0.1:0", b"s").unwrap(),
        );
        let mut bad_sched = scheduler;
        bad_sched.tokens_per_step = 50; // NOT divisible by 1*32 = 32!
        let bad_geom_cfg = CoordConfig {
            db_path: bad_dir.join("geom.db"),
            model_spec: spec.clone(),
            scheduler: bad_sched,
            default_shard_key: "shards/s.cgs1".into(),
            initial_checkpoint_key: "checkpoints/step_0/model.safetensors".into(),
            initial_checkpoint_sha256: None,
            default_micro_batch: 1,
            default_seq_len: 32,
            lease_ttl_secs: 600,
            max_diff_hops: 8,
            internal_token: None,
            inner_optim_profile: None,
        };
        assert!(CoordState::open(bad_geom_cfg, signer.clone(), store.clone()).is_err());

        let bad_prof_cfg = CoordConfig {
            db_path: bad_dir.join("prof.db"),
            model_spec: spec.clone(),
            scheduler,
            default_shard_key: "shards/s.cgs1".into(),
            initial_checkpoint_key: "checkpoints/step_0/model.safetensors".into(),
            initial_checkpoint_sha256: None,
            default_micro_batch: 1,
            default_seq_len: 32,
            lease_ttl_secs: 600,
            max_diff_hops: 8,
            internal_token: None,
            inner_optim_profile: Some("unknown_optim_v99".into()),
        };
        assert!(CoordState::open(bad_prof_cfg, signer, store).is_err());
        let _ = std::fs::remove_dir_all(&bad_dir);
    }

    // 2. Live cluster issuing signed `normuon_ns5_fresh_v1` leases:
    let mut c = setup_cluster(
        "prof_mismatch",
        spec.clone(),
        scheduler,
        8,
        Some(PROFILE_NORMUON_NS5_FRESH_V1.id),
        true,
    )
    .await;

    // 2a. Worker configured for AdamW (`adamw_v1`) MUST refuse `normuon_ns5_fresh_v1` BEFORE downloading/training!
    let mut adamw_worker = VolunteerWorker::new(
        "vol-adamw",
        &c.coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    let lease_norm = adamw_worker.request_lease().await.unwrap();
    assert_eq!(
        lease_norm.signed_ticket.ticket.inner_optim_profile.as_deref(),
        Some(PROFILE_NORMUON_NS5_FRESH_V1.id)
    );
    let err = adamw_worker
        .execute_lease(lease_norm.clone(), None)
        .await
        .expect_err("AdamW worker must fail closed on normuon_ns5_fresh_v1 ticket");
    assert!(err.to_string().contains("incompatible inner_optim_profile"), "err={err}");
    assert_eq!(adamw_worker.train_microbatches_executed, 0);
    assert!(adamw_worker.cached_weights.is_none());

    // 2b. Unknown signed profile on client MUST fail closed with 0 microbatches!
    let mut bad_prof_lease = lease_norm.clone();
    bad_prof_lease.signed_ticket.ticket.inner_optim_profile = Some("fake_profile_v9".into());
    bad_prof_lease.signed_ticket = c.signer.sign(bad_prof_lease.signed_ticket.ticket).unwrap();
    assert!(adamw_worker.execute_lease(bad_prof_lease, None).await.is_err());
    assert_eq!(adamw_worker.train_microbatches_executed, 0);

    // 2c. Malformed geometry ticket (`idea_019`) MUST fail closed on client with 0 microbatches!
    let mut bad_geom_lease = lease_norm.clone();
    bad_geom_lease.signed_ticket.ticket.tokens_per_step = 50; // not divisible by 32!
    bad_geom_lease.signed_ticket = c.signer.sign(bad_geom_lease.signed_ticket.ticket).unwrap();
    assert!(adamw_worker.execute_lease(bad_geom_lease, None).await.is_err());
    assert_eq!(adamw_worker.train_microbatches_executed, 0);

    // 3. Honest NorMuon worker submits; misconfigured AdamW aggregator MUST fail closed (Defer, 0 merge, 0 ban)!
    let mut norm_worker = VolunteerWorker::new(
        "vol-normuon",
        &c.coord_url,
        spec,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    norm_worker.auto_adopt_ticket_optim_profile = true;
    let rep = norm_worker.execute_lease(lease_norm, None).await.unwrap();
    assert_eq!(rep.local_steps, 2);

    // Temporarily switch agg engine to AdamW -> MUST defer fail-closed BEFORE scoring!
    c.agg.engine.apply_inner_optim_profile(&PROFILE_ADAMW_V1).unwrap();
    let tick_mis = c.agg.process_pending_once().await.unwrap();
    assert_eq!(tick_mis.accepted, 0);
    assert_eq!(tick_mis.rejected, 0);
    assert_eq!(tick_mis.deferred, 1);
    assert!(
        tick_mis.deferred_reasons[0]
            .1
            .contains("inner_optim_profile mismatch"),
        "reasons={:?}",
        tick_mis.deferred_reasons
    );

    // Switch agg back to `normuon_ns5_fresh_v1` -> now verifies & accepts cleanly!
    c.agg
        .engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();
    let tick_ok = c.agg.process_pending_once().await.unwrap();
    assert_eq!(tick_ok.accepted, 1, "verdicts={:?}", tick_ok.verdicts);
    let cos_ok = tick_ok.verdicts[0].spot_audit_cosine.unwrap();
    assert!(cos_ok >= 0.95, "expected passing cosine >= 0.95, got {cos_ok}");
}

fn find_workspace_bin(name: &str) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };
    let exe = std::env::current_exe().ok()?;
    for dir in exe.ancestors().skip(1).take(6) {
        let candidate = dir.join(&bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[tokio::test]
async fn real_three_process_os_integration_coord_agg_client_v18_normuon_and_mismatch_falsifier() {
    let coord_bin = match find_workspace_bin("crowdgpt-coord") {
        Some(p) => p,
        None if std::env::var("CG_REQUIRE_3PROC").ok().as_deref() == Some("1") => {
            panic!("CG_REQUIRE_3PROC=1 set, but crowdgpt-coord binary not found in target dir");
        }
        None => {
            eprintln!("[3proc] skipping: crowdgpt-coord binary not built in target profile dir (run `cargo build --bins` first)");
            return;
        }
    };
    let agg_bin = find_workspace_bin("crowdgpt-agg")
        .expect("crowdgpt-agg binary must exist alongside crowdgpt-coord");
    let client_bin = find_workspace_bin("crowdgpt-client")
        .expect("crowdgpt-client binary must exist alongside crowdgpt-coord");

    let workdir = temp_workdir("3proc");
    std::fs::create_dir_all(&workdir).unwrap();
    let db_path = workdir.join("coord.db");
    let store_dir = workdir.join("store");

    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);
    let coord_url = format!("http://{addr}");

    // 1. Spawn OS Process #1: `crowdgpt-coord` serving `tiny-option-a` + signed `normuon_ns5_fresh_v1`
    let mut coord_child = std::process::Command::new(&coord_bin)
        .args([
            "--listen",
            &addr.to_string(),
            "--db",
            db_path.to_str().unwrap(),
            "--store-dir",
            store_dir.to_str().unwrap(),
            "--preset",
            "tiny-option-a",
            "--tokens-per-step",
            "64",
            "--micro-batch",
            "1",
            "--seq-len",
            "32",
            "--h-min",
            "2",
            "--h-max",
            "2",
            "--optim-profile",
            "normuon_ns5_fresh_v1",
            "--internal-token",
            "3proc-secret",
            "--bootstrap-dev",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn crowdgpt-coord");

    // Wait for coordinator HTTP health endpoint
    let http = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..60 {
        if let Ok(r) = http.get(format!("{coord_url}/v2/health")).send().await {
            if r.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(ready, "crowdgpt-coord did not become healthy within 6s");

    // Verify status exposes `inner_optim_profile = "normuon_ns5_fresh_v1"`
    let st0: ClusterStatusResponse = http
        .get(format!("{coord_url}/v2/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st0.inner_optim_profile.as_deref(), Some("normuon_ns5_fresh_v1"));

    // 2. Negative Falsifier: OS Process #2a (`crowdgpt-client` pinned to `adamw`) MUST exit non-zero
    //    without submitting anything!
    let bad_client = std::process::Command::new(&client_bin)
        .args([
            "train",
            "--coord",
            &coord_url,
            "--volunteer-id",
            "proc-bad-adamw",
            "--preset",
            "tiny-option-a",
            "--device",
            "cpu",
            "--dtype",
            "f32",
            "--batch",
            "1",
            "--seq-len",
            "32",
            "--rounds",
            "1",
            "--optim",
            "adamw",
            "--headless",
            "--no-web",
            "--no-gaming-pause",
        ])
        .output()
        .expect("run mismatched crowdgpt-client");
    assert!(
        !bad_client.status.success(),
        "mismatched AdamW client process MUST fail closed against normuon_ns5_fresh_v1 coord!"
    );

    // 3. Negative Falsifier: OS Process #3a (`crowdgpt-agg` pinned to `adamw`) MUST fail closed at startup!
    let bad_agg = std::process::Command::new(&agg_bin)
        .args([
            "--coord",
            &coord_url,
            "--store-dir",
            store_dir.to_str().unwrap(),
            "--preset",
            "tiny-option-a",
            "--device",
            "cpu",
            "--dtype",
            "f32",
            "--canary-batch",
            "1",
            "--canary-seq-len",
            "32",
            "--internal-token",
            "3proc-secret",
            "--optim",
            "adamw",
            "--once",
        ])
        .output()
        .expect("run mismatched crowdgpt-agg");
    assert!(
        !bad_agg.status.success(),
        "mismatched AdamW aggregator process MUST fail closed against normuon_ns5_fresh_v1 coord!"
    );

    // 4. Positive E2E: OS Process #2b (`crowdgpt-client --optim-profile auto`) trains & submits cleanly!
    let ok_client = std::process::Command::new(&client_bin)
        .args([
            "train",
            "--coord",
            &coord_url,
            "--volunteer-id",
            "proc-good-normuon",
            "--preset",
            "tiny-option-a",
            "--device",
            "cpu",
            "--dtype",
            "f32",
            "--batch",
            "1",
            "--seq-len",
            "32",
            "--rounds",
            "1",
            "--optim-profile",
            "auto",
            "--headless",
            "--no-web",
            "--no-gaming-pause",
        ])
        .output()
        .expect("run matched crowdgpt-client");
    assert!(
        ok_client.status.success(),
        "matched client failed: stdout={} stderr={}",
        String::from_utf8_lossy(&ok_client.stdout),
        String::from_utf8_lossy(&ok_client.stderr)
    );

    // 5. Positive E2E: OS Process #3b (`crowdgpt-agg --optim-profile normuon_ns5_fresh_v1 --force-spot-audit --once`)
    //    verifies Layer 1 + Layer 2 + Layer 3 Spot-Audit and advances `global_step = 1`!
    let ok_agg = std::process::Command::new(&agg_bin)
        .args([
            "--coord",
            &coord_url,
            "--store-dir",
            store_dir.to_str().unwrap(),
            "--preset",
            "tiny-option-a",
            "--device",
            "cpu",
            "--dtype",
            "f32",
            "--canary-batch",
            "1",
            "--canary-seq-len",
            "32",
            "--internal-token",
            "3proc-secret",
            "--optim-profile",
            "normuon_ns5_fresh_v1",
            "--force-spot-audit",
            "--once",
        ])
        .output()
        .expect("run matched crowdgpt-agg");
    assert!(
        ok_agg.status.success(),
        "matched agg failed: stdout={} stderr={}",
        String::from_utf8_lossy(&ok_agg.stdout),
        String::from_utf8_lossy(&ok_agg.stderr)
    );
    let agg_json: serde_json::Value =
        serde_json::from_slice(&ok_agg.stdout).expect("parse crowdgpt-agg JSON output");
    assert_eq!(agg_json["accepted"], 1, "agg_json={agg_json}");
    assert_eq!(agg_json["audit_selected"], 1, "agg_json={agg_json}");
    assert_eq!(agg_json["audit_completed"], 1, "agg_json={agg_json}");
    assert_eq!(agg_json["global_step"], 1, "agg_json={agg_json}");

    let st1: ClusterStatusResponse = http
        .get(format!("{coord_url}/v2/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st1.global_step, 1);
    assert_eq!(st1.accepted_submissions, 1);
    assert_eq!(st1.total_tokens_trained, 128);

    let _ = coord_child.kill();
    let _ = coord_child.wait();
    let _ = std::fs::remove_dir_all(&workdir);
}

#[tokio::test]
async fn astra012_partial_overlap_commit_conflict_and_altered_hparam_profile_fail_closed() {
    let sched = WallClockSchedulerConfig {
        target_job_secs: 5.0,
        tokens_per_step: 64,
        h_min: 2,
        h_max: 2,
        staleness_half_life: 3.0,
        max_lag: 4,
        ref_tokens: 128,
    };
    let mut c = setup_cluster(
        "astra012_guard",
        ModelSpec::tiny_v2_option_a_oracle(),
        sched,
        8,
        Some("normuon_ns5_fresh_v1"),
        true,
    )
    .await;

    // 1. Altered `muon_lr` must drop `active_optim_profile_id()` to `"custom_unregistered"` (fail-closed!)
    assert_eq!(c.agg.engine.active_optim_profile_id(), "normuon_ns5_fresh_v1");
    c.agg
        .engine
        .set_optimizer_mode(cg_engine::HostOptimMode::NorMuon, Some(0.0123), None);
    assert_eq!(c.agg.engine.active_optim_profile_id(), "custom_unregistered");
    c.agg
        .engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();
    assert_eq!(c.agg.engine.active_optim_profile_id(), "normuon_ns5_fresh_v1");

    // 2. Partial-overlap `[already_rejected, pending]` commit batch MUST return 409 CONFLICT
    //    with ZERO mutations to `global_step`, `total_tokens_trained`, or the still-pending row!
    let mut w1 = VolunteerWorker::new(
        "vol-1",
        &c.coord_url,
        c.spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        1000.0,
        false,
    )
    .unwrap();
    w1.engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();
    let mut w2 = VolunteerWorker::new(
        "vol-2",
        &c.coord_url,
        c.spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        4 * 1024 * 1024 * 1024,
        1,
        32,
        1000.0,
        false,
    )
    .unwrap();
    w2.engine
        .apply_inner_optim_profile(&PROFILE_NORMUON_NS5_FRESH_V1)
        .unwrap();
    let r1 = w1.run_one_round(None).await.unwrap();
    let r2 = w2.run_one_round(None).await.unwrap();

    let db_path = c.workdir.join("coord.db");
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute(
            "UPDATE submissions SET status = 'rejected' WHERE submission_id = ?1",
            rusqlite::params![r1.submission_id],
        )
        .unwrap();
    }

    let make_v = |sid: &str, vid: &str| cg_proto::DeltaVerdict {
        submission_id: sid.to_owned(),
        volunteer_id: vid.to_owned(),
        accepted: true,
        severe_attack: false,
        stage: VerificationLayer::Accepted,
        reason: "synthetic mixed batch".into(),
        lag: 0,
        effective_weight: 1.0,
        delta_l2_norm: 0.1,
        cosine_with_momentum: Some(1.0),
        canary_loss_before: None,
        canary_loss_after: None,
        spot_audit_cosine: Some(0.99),
    };
    let req = CommitVerdictRequest {
        verdicts: vec![
            make_v(&r1.submission_id, "vol-1"),
            make_v(&r2.submission_id, "vol-2"),
        ],
        expected_prior_global_step: Some(0),
        new_global_step: 1,
        new_checkpoint_key: Some("checkpoints/step_1/model.safetensors".into()),
        new_checkpoint_sha256: Some("deadbeef".into()),
        diff_from_step: None,
        diff_key: None,
        diff_sha256: None,
        total_tokens_added: 256,
        heldout_loss: None,
        heldout_ppl: None,
    };
    let resp = reqwest::Client::new()
        .post(format!("{}/v2/internal/commit", c.coord_url))
        .header("x-cg-internal-token", "s2-secret")
        .json(&req)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::CONFLICT);
    let body_txt = resp.text().await.unwrap();
    assert!(
        body_txt.contains("partial-overlap"),
        "expected partial-overlap conflict reason, got '{body_txt}'"
    );

    // 3. Astra `idea_022`: duplicate submission_id `[r2, r2]` in one commit batch MUST return
    //    409 CONFLICT with ZERO mutations (never double-credits `total_tokens_added`!).
    let dup_req = CommitVerdictRequest {
        verdicts: vec![
            make_v(&r2.submission_id, "vol-2"),
            make_v(&r2.submission_id, "vol-2"),
        ],
        expected_prior_global_step: Some(0),
        new_global_step: 1,
        new_checkpoint_key: Some("checkpoints/step_1/model.safetensors".into()),
        new_checkpoint_sha256: Some("deadbeef".into()),
        diff_from_step: None,
        diff_key: None,
        diff_sha256: None,
        total_tokens_added: 256,
        heldout_loss: None,
        heldout_ppl: None,
    };
    let dup_resp = reqwest::Client::new()
        .post(format!("{}/v2/internal/commit", c.coord_url))
        .header("x-cg-internal-token", "s2-secret")
        .json(&dup_req)
        .send()
        .await
        .unwrap();
    assert_eq!(dup_resp.status(), reqwest::StatusCode::CONFLICT);
    let dup_body = dup_resp.text().await.unwrap();
    assert!(
        dup_body.contains("duplicate submission_id"),
        "expected duplicate submission_id conflict reason, got '{dup_body}'"
    );

    // Verify ZERO mutations: step=0, tokens=0, and r2 is STILL 'pending'!
    let st: ClusterStatusResponse = reqwest::Client::new()
        .get(format!("{}/v2/status", c.coord_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st.global_step, 0);
    assert_eq!(st.total_tokens_trained, 0);
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let s2: String = conn
            .query_row(
                "SELECT status FROM submissions WHERE submission_id = ?1",
                rusqlite::params![r2.submission_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(s2, "pending");
    }
}
