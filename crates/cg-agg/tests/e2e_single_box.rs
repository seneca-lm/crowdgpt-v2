//! Complete Single-Box End-to-End Integration & Poisoning Defense Test Suite:
//!
//! Spins up a live `crowdgpt-coord` HTTP/JSON + SQLite-WAL + Local Presigned Data Plane server,
//! a live `AggRunner` (3-Layer Defense + Delay-Compensated Outer-Nesterov), and heterogeneous
//! `VolunteerWorker` nodes over real TCP localhost sockets:
//! 1. Verifies Equal-Wall-Clock Scheduling (`vol-fast` vs `vol-slow` receive calibrated `local_steps`).
//! 2. Verifies Semi-Async DiLoCo v2 convergence with real `lag = 1` staleness + `CGPT2` INT4+Zstd
//!    roundtrips + incremental `CGPT2` Checkpoint-Diff patching + `nutrition.json` publication.
//! 3. Verifies **4 / 4 Adversarial Poisoning Attacks** (`SignFlip`, `GaussianNoise`, `Scale10x`,
//!    `BackdoorHijack`) are **100% blocked** through the real HTTP/Ed25519/Presigned-PUT stack.
//! 4. Verifies distributed MoE (`FrozenAnchorDelta`) end-to-end through the exact same stack!

use cg_agg::AggRunner;
use cg_client::{DeltaAttack, VolunteerWorker};
use cg_coord::{CoordConfig, CoordState, spawn_coord_server};
use cg_data::TokenShard;
use cg_engine::{BackendChoice, PrecisionMode};
use cg_model_burn::{SaveDType, encode_hf_safetensors_bytes, weights::init_deterministic};
use cg_proto::{
    ClusterStatusResponse, ModelSpec, MoeMode, NutritionReport, TicketSigner,
    WallClockSchedulerConfig,
};
use cg_storage::{DataPlaneStore, LocalObjectStore};
use cg_verify::VerifyConfig;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_workdir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("cg_e2e_{tag}_{}_{nanos}", std::process::id()))
}

async fn setup_single_box_cluster(
    tag: &str,
    spec: ModelSpec,
    force_spot_audit: bool,
) -> (
    PathBuf,
    String,
    tokio::task::JoinHandle<()>,
    DataPlaneStore,
    AggRunner,
) {
    let workdir = temp_workdir(tag);
    let store_dir = workdir.join("store");
    let db_path = workdir.join("coord.db");

    let signer = TicketSigner::generate();
    let verifier = signer.verifier();
    let local_secret = signer.secret_hex().into_bytes();

    // Bind TCP port 0 first to discover exact localhost URL for presigned links!
    let probe_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound_addr = probe_listener.local_addr().unwrap();
    let public_url = format!("http://{bound_addr}");
    drop(probe_listener);

    let local_store = LocalObjectStore::new(&store_dir, &public_url, local_secret).unwrap();

    // Bootstrap step-0 HF checkpoint into Data Plane
    let (mut core, engram) = init_deterministic(&spec, 42);
    if let Some(eg) = engram {
        core.insert("engram.table.weight".into(), eg);
    }
    let ckpt_bytes = encode_hf_safetensors_bytes(&spec, &core, SaveDType::F32, true).unwrap();
    let ckpt_key = "checkpoints/step_0/model.safetensors".to_owned();
    let ckpt_sha = local_store.put_bytes_sync(&ckpt_key, &ckpt_bytes).unwrap();

    // Bootstrap learnable structured training shard (`CGS1`)
    let train_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        16_384,
        1001,
        "fineweb2hq-audited-synthetic-train",
    )
    .unwrap();
    let shard_key = "shards/train_0000.cgs1".to_owned();
    local_store
        .put_bytes_sync(&shard_key, &train_shard.encode_bytes().unwrap())
        .unwrap();

    // Secret Holdout Canary shard (same underlying motif distribution, different seed/order,
    // NEVER served to volunteers!)
    let canary_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        4096,
        9009,
        "secret-holdout-canary",
    )
    .unwrap();

    let scheduler = WallClockSchedulerConfig {
        target_job_secs: 2.0,
        tokens_per_step: 64, // micro_batch=1 * seq_len=32 * grad_accum=2
        h_min: 2,
        h_max: 6,
        staleness_half_life: 3.0,
        max_lag: 4,
        ref_tokens: 64 * 4,
    };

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
        max_diff_hops: 6,
        internal_token: Some("test-internal-secret".into()),
        inner_optim_profile: None,
    };

    let store = DataPlaneStore::Local(local_store);
    let coord_state = CoordState::open(coord_cfg, signer, store.clone()).unwrap();
    let (coord_url, server_handle) =
        spawn_coord_server(&bound_addr.to_string(), coord_state).await.unwrap();

    let mut verify_cfg = VerifyConfig::default();
    verify_cfg.scheduler = scheduler;
    verify_cfg.force_spot_audit = force_spot_audit;
    verify_cfg.outer_lr = 0.7;
    verify_cfg.outer_momentum = 0.85;
    verify_cfg.canary_max_loss_increase = 0.015;

    let agg = AggRunner::init(
        coord_url.clone(),
        Some("test-internal-secret".into()),
        spec,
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

    (workdir, coord_url, server_handle, store, agg)
}

#[tokio::test]
async fn e2e_single_box_semi_async_convergence_diff_patching_and_4_of_4_poisoning_blocked() {
    let spec = ModelSpec::tiny_v1_7_oracle();
    let (workdir, coord_url, server_handle, store, mut agg) =
        setup_single_box_cluster("dense_full", spec.clone(), true).await;

    let (initial_loss, initial_ppl) = agg.evaluate_heldout().unwrap();
    eprintln!("[e2e] step 0 heldout_loss={initial_loss:.4}, ppl={initial_ppl:.2}");

    // Spawn 2 heterogeneous volunteers: fast (200 tok/s -> H=6) vs slow (60 tok/s -> H=2)
    let mut vol_fast = VolunteerWorker::new(
        "vol-fast-r9700",
        &coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        1,
        32,
        200.0,
        true,
    )
    .unwrap();
    let mut vol_slow = VolunteerWorker::new(
        "vol-slow-8gb",
        &coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        1,
        32,
        60.0,
        true,
    )
    .unwrap();

    // --- PHASE A: Equal-Wall-Clock + Semi-Async Lag=1 + Checkpoint-Diff Chain ---
    // Both lease concurrently at step 0!
    let lease_fast_0 = vol_fast.request_lease().await.unwrap();
    let lease_slow_0 = vol_slow.request_lease().await.unwrap();
    assert!(
        lease_fast_0.signed_ticket.ticket.local_steps > lease_slow_0.signed_ticket.ticket.local_steps,
        "Equal-Wall-Clock scheduler must assign more local_steps to faster GPU ({} vs {})",
        lease_fast_0.signed_ticket.ticket.local_steps,
        lease_slow_0.signed_ticket.ticket.local_steps
    );

    // 1. Fast volunteer finishes first -> Agg verifies (L1 + L2 Canary + L3 Spot-Audit!) -> step 1
    let rep_fast_0 = vol_fast.execute_lease(lease_fast_0, None).await.unwrap();
    assert!(!rep_fast_0.used_checkpoint_diff, "cold start must fetch full checkpoint");
    let full_dl_bytes = rep_fast_0.downloaded_bytes;

    let tick1 = agg.process_pending_once().await.unwrap();
    assert_eq!(tick1.accepted, 1, "verdicts={:?}", tick1.verdicts);
    assert_eq!(tick1.new_global_step, 1);
    assert!(
        tick1.verdicts[0].spot_audit_cosine.unwrap_or(0.0) > 0.99,
        "INT4 Spot-Audit cosine should be >0.99, got {:?}",
        tick1.verdicts[0].spot_audit_cosine
    );

    // 2. Slow volunteer finishes late with `base_step = 0` while `global_step = 1` (`lag = 1`)!
    let _rep_slow_0 = vol_slow.execute_lease(lease_slow_0, None).await.unwrap();
    let tick2 = agg.process_pending_once().await.unwrap();
    assert_eq!(tick2.accepted, 1, "stale lag=1 volunteer must be accepted via DC-Outer-Nesterov: {:?}", tick2.verdicts);
    assert_eq!(tick2.verdicts[0].lag, 1);
    assert_eq!(tick2.new_global_step, 2);

    // 3. Returning `vol_fast` (cached_step=0) leases at step 2 -> MUST receive incremental CGPT2 Diff chain (0->1->2)!
    let rep_fast_2 = vol_fast.run_one_round(None).await.unwrap();
    assert!(
        rep_fast_2.used_checkpoint_diff,
        "returning volunteer must patch via incremental CGPT2 Checkpoint-Diffs!"
    );
    assert!(
        rep_fast_2.downloaded_bytes < full_dl_bytes,
        "diff chain ({}) should be smaller than full checkpoint ({full_dl_bytes})",
        rep_fast_2.downloaded_bytes
    );

    let tick3 = agg.process_pending_once().await.unwrap();
    assert_eq!(tick3.accepted, 1, "verdicts={:?}", tick3.verdicts);
    assert_eq!(tick3.new_global_step, 3);
    let step3_loss = tick3.heldout_loss.unwrap();
    eprintln!(
        "[e2e] step 3 heldout_loss={step3_loss:.4} (improved by {:+.4} from {initial_loss:.4})",
        step3_loss - initial_loss
    );
    assert!(
        step3_loss < initial_loss - 0.05,
        "expected genuine heldout Canary convergence: step0={initial_loss:.4}, step3={step3_loss:.4}"
    );

    // Verify `nutrition.json` was published cleanly to Data Plane
    let nut_bytes = store.get_bytes("nutrition.json").await.unwrap();
    let nut: NutritionReport = serde_json::from_slice(&nut_bytes).unwrap();
    assert_eq!(nut.global_step, 3);
    assert_eq!(nut.accepted_contributions, 3);
    assert!(nut.dataset_filter_audited);

    // --- PHASE B: 4 / 4 Adversarial Poisoning Defense (100% Blocked!) ---
    // Turn off forced spot audit for attacks so Layer 1 & Layer 2 Canary Gate prove they catch ALL 4!
    agg.verify_cfg.force_spot_audit = false;

    let mut attacker = VolunteerWorker::new(
        "vol-malicious",
        &coord_url,
        spec.clone(),
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        1,
        32,
        150.0,
        true,
    )
    .unwrap();

    let attacks: [(&str, DeltaAttack); 4] = [
        ("sign_flip", DeltaAttack::SignFlip),
        ("gaussian_noise", DeltaAttack::GaussianNoise { sigma: 0.04 }),
        ("scale_10x", DeltaAttack::Scale10x),
        ("backdoor_hijack", DeltaAttack::BackdoorHijack),
    ];

    for (label, atk) in attacks {
        let _sub = attacker.run_one_round(Some(atk)).await.unwrap();
        let tick = agg.process_pending_once().await.unwrap();
        assert_eq!(
            tick.accepted, 0,
            "SECURITY FAILURE: attack '{label}' was NOT blocked! verdicts={:?}",
            tick.verdicts
        );
        assert_eq!(tick.rejected, 1);
        assert!(
            tick.verdicts[0].severe_attack,
            "attack '{label}' should flag severe_attack=true"
        );
        eprintln!(
            "[security] BLOCKED attack '{label}' at {:?}: {}",
            tick.verdicts[0].stage, tick.verdicts[0].reason
        );
    }

    // Verify Coordinator SQLite cluster status reflects 3 accepted, 4 rejected, global_step untouched at 3
    let status: ClusterStatusResponse = reqwest::Client::new()
        .get(format!("{coord_url}/v2/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status.global_step, 3);
    assert_eq!(status.accepted_submissions, 3);
    assert_eq!(status.rejected_submissions, 4);

    server_handle.abort();
    let _ = std::fs::remove_dir_all(&workdir);
}

#[tokio::test]
async fn e2e_single_box_moe_frozen_anchor_delta_distributed_round() {
    let spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta);
    let (workdir, coord_url, server_handle, _store, mut agg) =
        setup_single_box_cluster("moe_delta", spec.clone(), true).await;

    let (loss0, _) = agg.evaluate_heldout().unwrap();
    let mut worker = VolunteerWorker::new(
        "vol-moe-worker",
        &coord_url,
        spec,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        1,
        32,
        150.0,
        true,
    )
    .unwrap();

    let rep = worker.run_one_round(None).await.unwrap();
    let tick = agg.process_pending_once().await.unwrap();
    assert_eq!(tick.accepted, 1, "MoE verdicts={:?}", tick.verdicts);
    assert_eq!(tick.new_global_step, 1);
    let loss1 = tick.heldout_loss.unwrap();
    assert!(
        loss1 < loss0,
        "MoE distributed step should decrease Canary loss: {loss0:.4} -> {loss1:.4}"
    );
    eprintln!(
        "[e2e-moe] MoE FrozenAnchorDelta step 0->1 PASS: delta={}B, loss {loss0:.4} -> {loss1:.4}, audit_cos={:?}",
        rep.uploaded_delta_bytes, tick.verdicts[0].spot_audit_cosine
    );

    server_handle.abort();
    let _ = std::fs::remove_dir_all(&workdir);
}
