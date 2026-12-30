#![recursion_limit = "256"]
//! `cg-stress`: Phase-3 Reality Stress-Test Harness on Real R9700 GPU Hardware.
//!
//! Runs three reproducible end-to-end experiments over live `crowdgpt-coord` (Axum + SQLite WAL +
//! HMAC Presigned Local Data Plane), live `AggRunner` (3-Layer Defense + Delay-Compensated
//! Outer-Nesterov), and real `VolunteerWorker` nodes on Burn GPU (`vulkan:0`/`rocm:0`) or CPU:
//! 1. `fleet`: Head-to-head comparison of **Rigid Synchronous Rounds** vs **Fixed-H Async** vs
//!    **Semi-Async DiLoCo v2 (Equal-Wall-Clock + Staleness Damping + Checkpoint-Diffs)** across a
//!    heterogeneous `1x / 4x / 10x` GPU speed fleet under identical wall-clock budgets!
//! 2. `poisoning`: Real GPU 4/4 adversarial poisoning suite (`sign_flip`, `gaussian_noise`,
//!    `scale_10x`, `backdoor_hijack`) interleaved with honest training rounds.
//! 3. `moe-100m`: Blueprint-C Frozen-Anchor + **100.66M SwiGLU Delta-Expert** MoE distributed
//!    round (`CGPT2` INT4+Zstd upload + GPU Layer-2 Canary Loss-Gate + anchor immutability check).

use anyhow::{Result, bail};
use cg_agg::AggRunner;
use cg_client::{DeltaAttack, VolunteerWorker};
use cg_codec::{
    Cgpt2EncodeConfig, apply_checkpoint_diff, compute_pseudo_gradient, decode_cgpt2, encode_cgpt2,
};
use cg_coord::{CoordConfig, CoordState, spawn_coord_server};
use cg_data::TokenShard;
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::{
    SaveDType, decode_hf_safetensors_bytes, encode_hf_safetensors_bytes, weights::init_deterministic,
};
use cg_proto::{
    ClusterStatusResponse, LeaseResponse, ModelSpec, TicketSigner, WallClockSchedulerConfig,
};
use cg_storage::{DataPlaneStore, LocalObjectStore};
use cg_verify::{VerifyConfig, global_cosine};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(name = "cg-stress", about = "CrowdGPT v2 Phase-3 Reality Stress-Test Harness")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Head-to-head heterogeneous 1x / 4x / 10x fleet benchmark:
    /// Rigid Sync vs Fixed-H Async vs Semi-Async DiLoCo v2 (Equal-Wall-Clock).
    Fleet {
        #[arg(long, default_value = "vulkan:0")]
        device: BackendChoice,
        #[arg(long, default_value = "f16")]
        dtype: PrecisionMode,
        /// Simulated wall-clock budget in seconds for each of the 3 regimes.
        #[arg(long, default_value_t = 36.0)]
        wall_budget_secs: f64,
        #[arg(long, default_value_t = 64)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        micro_batch: usize,
    },
    /// 4/4 Adversarial poisoning defense stress-test on live GPU (`sign_flip`, `gaussian_noise`,
    /// `scale_10x`, `backdoor_hijack`) with honest FP16 volunteers.
    Poisoning {
        #[arg(long, default_value = "vulkan:0")]
        device: BackendChoice,
        #[arg(long, default_value = "f16")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 64)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        micro_batch: usize,
    },
    /// Blueprint-C Frozen-Anchor + 100.66M SwiGLU Delta-Expert MoE end-to-end GPU smoke test
    /// (local GPU training -> CGPT2 INT4+Zstd -> GPU Canary Gate -> Outer-Nesterov commit).
    Moe100m {
        #[arg(long, default_value = "vulkan:0")]
        device: BackendChoice,
        #[arg(long, default_value = "f16")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 64)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        micro_batch: usize,
        #[arg(long, default_value_t = 2)]
        local_steps: u32,
        #[arg(long)]
        sparse_keep_ratio: Option<f32>,
        /// Use full Crowd-v1.8 Option-A MoE contract (FullAnchor incl. Engram, CosineSigmoid,
        /// ZeroDown, CoreAndExit, per_loop_alpha, load_bias) and run 2 rounds to verify CoW RAM!
        #[arg(long)]
        option_a: bool,
        /// Local optimizer family (`adamw`, `muon`, `normuon`).
        #[arg(long, default_value = "adamw")]
        optim: String,
    },
    /// Astra #009 Sec 3: Forced honest Layer-3 Spot-Audit replay at `H=8` under fresh NorMuon
    /// on Option-A 100M comparing full BF16 checkout vs deepest `CGPT2` INT4 diff chain (`--hops 8`)
    /// against the exact same frozen target server master!
    AuditChain {
        #[arg(long, default_value = "rocm:0")]
        device: BackendChoice,
        #[arg(long, default_value = "bf16")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 64)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        micro_batch: usize,
        #[arg(long, default_value_t = 8)]
        local_steps: u32,
        #[arg(long, default_value_t = 8)]
        hops: u64,
        #[arg(long, default_value = "normuon")]
        optim: String,
    },
    /// Track B2 Cross-Backend / Cross-Precision `Layer3SpotAudit` Matrix (`H=8` `CGPT2` packet
    /// exported by one backend/precision/optimizer and verified by another via `--export-bundle`
    /// and `--verify-bundle` so ROCm HIP and Vulkan RADV run cleanly in separate processes!).
    CrossAudit {
        #[arg(long, default_value = "moe-100m-option-a")]
        preset: String,
        #[arg(long, default_value = "rocm:0")]
        device: BackendChoice,
        #[arg(long, default_value = "bf16")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 28.0)]
        vram_limit_gb: f64,
        #[arg(long, default_value = "normuon")]
        optim: String,
        #[arg(long, default_value_t = 8)]
        local_steps: u32,
        #[arg(long, default_value_t = 2)]
        grad_accum: usize,
        #[arg(long, default_value_t = 2)]
        micro_batch: usize,
        #[arg(long, default_value_t = 64)]
        seq_len: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional human label for this backend/profile (e.g. `rocm_bf16_normuon_12gb`).
        #[arg(long)]
        label: Option<String>,
        /// Disable dynamic F16 GradScaler (matches live `AggRunner` verifier behavior!).
        #[arg(long)]
        disable_scaler: bool,
        /// Also save full raw FP32 worker delta (`<bundle>.raw.cgpt2` / lossless check) so
        /// `--verify-bundle` computes exact `c1_raw_vs_verifier` & `rel_l2` alongside `c3`!
        #[arg(long)]
        save_raw: bool,
        /// Export worker's `CGPT2` packet + metadata bundle to `<path>` (and `<path>.cgpt2`).
        #[arg(long)]
        export_bundle: Option<PathBuf>,
        /// Verify an exported worker bundle `<path>` by replaying exact `H` steps on this backend.
        #[arg(long)]
        verify_bundle: Option<PathBuf>,
    },
}

fn read_proc_vm_hwm_mib() -> Option<f64> {
    let txt = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024.0 * 100.0).round() / 100.0);
        }
    }
    None
}

fn temp_workdir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("cg_stress_{tag}_{}_{nanos}", std::process::id()))
}

struct LiveCluster {
    workdir: PathBuf,
    coord_url: String,
    server_handle: tokio::task::JoinHandle<()>,
    agg: AggRunner,
    initial_loss: f64,
    initial_ppl: f64,
}

impl Drop for LiveCluster {
    fn drop(&mut self) {
        self.server_handle.abort();
        let _ = std::fs::remove_dir_all(&self.workdir);
    }
}

#[allow(clippy::too_many_arguments)]
async fn launch_cluster(
    tag: &str,
    spec: ModelSpec,
    scheduler: WallClockSchedulerConfig,
    micro_batch: usize,
    seq_len: usize,
    device: BackendChoice,
    dtype: PrecisionMode,
    vram_limit_gb: f64,
    ckpt_dtype: SaveDType,
    canary_max_increase: f64,
) -> Result<LiveCluster> {
    launch_cluster_with_profile(
        tag, spec, scheduler, micro_batch, seq_len, device, dtype, vram_limit_gb, ckpt_dtype,
        canary_max_increase, None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn launch_cluster_with_profile(
    tag: &str,
    spec: ModelSpec,
    scheduler: WallClockSchedulerConfig,
    micro_batch: usize,
    seq_len: usize,
    device: BackendChoice,
    dtype: PrecisionMode,
    vram_limit_gb: f64,
    ckpt_dtype: SaveDType,
    canary_max_increase: f64,
    inner_optim_profile: Option<&str>,
) -> Result<LiveCluster> {
    let workdir = temp_workdir(tag);
    let store_dir = workdir.join("store");
    let db_path = workdir.join("coord.db");

    let signer = TicketSigner::generate();
    let verifier = signer.verifier();
    let local_secret = signer.secret_hex().into_bytes();

    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let bound_addr = probe.local_addr()?;
    let public_url = format!("http://{bound_addr}");
    drop(probe);

    let local_store = LocalObjectStore::new(&store_dir, &public_url, local_secret)?;

    let (mut core, engram) = init_deterministic(&spec, 42);
    if let Some(eg) = engram {
        core.insert("engram.table.weight".into(), eg);
    }
    let ckpt_bytes = encode_hf_safetensors_bytes(&spec, &core, ckpt_dtype, true)?;
    let ckpt_key = "checkpoints/step_0/model.safetensors".to_owned();
    let ckpt_sha = local_store.put_bytes_sync(&ckpt_key, &ckpt_bytes)?;

    let train_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        65_536,
        1001,
        "fineweb2hq-audited-stress-train",
    )?;
    let shard_key = "shards/train_0000.cgs1".to_owned();
    local_store.put_bytes_sync(&shard_key, &train_shard.encode_bytes()?)?;

    let canary_shard = TokenShard::synthetic_structured(
        spec.vocab_size as u32,
        8192,
        9009,
        "secret-holdout-canary",
    )?;

    let coord_cfg = CoordConfig {
        db_path,
        model_spec: spec.clone(),
        scheduler,
        default_shard_key: shard_key,
        initial_checkpoint_key: ckpt_key.clone(),
        initial_checkpoint_sha256: Some(ckpt_sha),
        default_micro_batch: micro_batch as u32,
        default_seq_len: seq_len as u32,
        lease_ttl_secs: 1800,
        max_diff_hops: 8,
        internal_token: Some("stress-secret".into()),
        inner_optim_profile: inner_optim_profile.map(str::to_owned),
    };

    let store = DataPlaneStore::Local(local_store);
    let coord_state = CoordState::open(coord_cfg, signer, store.clone())?;
    let (coord_url, server_handle) = spawn_coord_server(&bound_addr.to_string(), coord_state).await?;

    let mut verify_cfg = VerifyConfig::default();
    verify_cfg.scheduler = scheduler;
    verify_cfg.force_spot_audit = false;
    verify_cfg.outer_lr = 0.7;
    verify_cfg.outer_momentum = 0.85;
    verify_cfg.canary_max_loss_increase = canary_max_increase;

    let mut agg = AggRunner::init(
        coord_url.clone(),
        Some("stress-secret".into()),
        spec,
        verifier,
        store,
        &ckpt_key,
        0,
        verify_cfg,
        ckpt_dtype,
        device,
        dtype,
        (vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64,
        &canary_shard,
        micro_batch,
        seq_len,
        2,
    )
    .await?;

    let (initial_loss, initial_ppl) = agg.evaluate_heldout()?;
    Ok(LiveCluster {
        workdir,
        coord_url,
        server_handle,
        agg,
        initial_loss,
        initial_ppl,
    })
}

#[derive(Debug, Clone, Serialize)]
struct FleetPoint {
    wall_sec: f64,
    global_step: u64,
    heldout_loss: f64,
    heldout_ppl: f64,
    lag: u64,
    worker: String,
}

#[derive(Debug, Clone, Serialize)]
struct FleetRegimeSummary {
    regime: String,
    wall_budget_secs: f64,
    real_gpu_wall_secs: f64,
    initial_loss: f64,
    initial_ppl: f64,
    final_loss: f64,
    final_ppl: f64,
    ppl_drop: f64,
    global_steps: u64,
    accepted_submissions: usize,
    stale_dropped_submissions: usize,
    mean_lag: f64,
    max_lag: u64,
    avg_gpu_idle_pct: f64,
    total_useful_tokens: u64,
    diff_patch_rounds: usize,
    full_ckpt_rounds: usize,
    total_downloaded_mib: f64,
    total_uploaded_mib: f64,
    trajectory: Vec<FleetPoint>,
}

/// Runs one heterogeneous 1x / 4x / 10x fleet simulation regime over real GPU compute + HTTP.
#[allow(clippy::too_many_arguments)]
async fn run_fleet_regime(
    regime_name: &str,
    mode: &str, // "sync_rigid" | "async_fixed_h" | "diloco_v2_ewc"
    spec: &ModelSpec,
    device: BackendChoice,
    dtype: PrecisionMode,
    micro_batch: usize,
    seq_len: usize,
    wall_budget_secs: f64,
) -> Result<FleetRegimeSummary> {
    let t_real = Instant::now();
    let tokens_per_step = (micro_batch * seq_len * 2) as u32; // grad_accum=2

    // 3 heterogeneous GPUs spanning a 10x performance ratio (e.g. RTX 3060 vs mid vs R9700/5090)
    let speeds: [(&str, f64); 3] = [
        ("vol-1x-slow", 320.0),
        ("vol-4x-mid", 1280.0),
        ("vol-10x-fast", 3200.0),
    ];

    let scheduler = match mode {
        "sync_rigid" => WallClockSchedulerConfig {
            target_job_secs: 6.0,
            tokens_per_step,
            h_min: 4,
            h_max: 4, // Rigid fixed H=4 for everyone!
            staleness_half_life: 3.0,
            max_lag: 8,
            ref_tokens: u64::from(tokens_per_step) * 4,
        },
        "async_fixed_h" => WallClockSchedulerConfig {
            target_job_secs: 6.0,
            tokens_per_step,
            h_min: 4,
            h_max: 4, // Fixed H=4 async -> 10x GPU laps 1x GPU -> severe staleness lag!
            staleness_half_life: 3.0,
            max_lag: 4,
            ref_tokens: u64::from(tokens_per_step) * 4,
        },
        "diloco_v2_ewc" => WallClockSchedulerConfig {
            target_job_secs: 3.2,
            tokens_per_step,
            h_min: 2,
            h_max: 16, // Equal-Wall-Clock calibrates: 1x -> H=4, 4x -> H=12..16? Wait: 320*3.2/256=4, 1280*3.2/256=16!
            staleness_half_life: 3.0,
            max_lag: 4,
            ref_tokens: u64::from(tokens_per_step) * 8,
        },
        _ => bail!("unknown mode {mode}"),
    };

    // Tune `target_job_secs` cleanly so EWC maps 1x->H=2, 4x->H=6, 10x->H=14 (nearly identical ~1.6s wall!)
    let mut scheduler = scheduler;
    if mode == "diloco_v2_ewc" {
        scheduler.target_job_secs = 1.6;
        scheduler.h_min = 2;
        scheduler.h_max = 16;
        scheduler.ref_tokens = u64::from(tokens_per_step) * 6;
    }

    let mut cluster = launch_cluster(
        regime_name,
        spec.clone(),
        scheduler,
        micro_batch,
        seq_len,
        device,
        dtype,
        12.0,
        SaveDType::F32,
        0.05,
    )
    .await?;

    let mut workers: Vec<VolunteerWorker> = Vec::new();
    for (name, tok_s) in speeds {
        let w = VolunteerWorker::new(
            name,
            &cluster.coord_url,
            spec.clone(),
            device,
            dtype,
            12 * 1024 * 1024 * 1024,
            micro_batch,
            seq_len,
            tok_s,
            false,
        )?;
        workers.push(w);
    }

    let mut accepted_count = 0usize;
    let mut stale_drops = 0usize;
    let mut lag_sum = 0u64;
    let mut lag_count = 0u64;
    let mut max_lag = 0u64;
    let mut total_useful_tokens = 0u64;
    let mut diff_rounds = 0usize;
    let mut full_rounds = 0usize;
    let mut dl_bytes = 0usize;
    let mut ul_bytes = 0usize;
    let mut total_idle_sec = 0.0_f64;
    let mut trajectory = Vec::new();
    let mut final_loss = cluster.initial_loss;
    let mut final_ppl = cluster.initial_ppl;

    if mode == "sync_rigid" {
        let mut wall_t = 0.0_f64;
        while wall_t < wall_budget_secs {
            let mut leases = Vec::with_capacity(3);
            let mut round_times = Vec::with_capacity(3);
            for (i, w) in workers.iter().enumerate() {
                let l = w.request_lease().await?;
                let dur = (l.signed_ticket.ticket.total_tokens() as f64) / speeds[i].1 + 0.15;
                round_times.push(dur);
                leases.push(l);
            }
            let barrier_dur = round_times.iter().copied().fold(0.0_f64, f64::max);
            if wall_t + barrier_dur > wall_budget_secs {
                break;
            }
            for &d in &round_times {
                total_idle_sec += barrier_dur - d;
            }
            let mut sub_tokens: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
            for (w, lease) in workers.iter_mut().zip(leases.into_iter()) {
                let rep = w.execute_lease(lease, None).await?;
                if rep.used_checkpoint_diff {
                    diff_rounds += 1;
                } else {
                    full_rounds += 1;
                }
                dl_bytes += rep.downloaded_bytes;
                ul_bytes += rep.uploaded_delta_bytes;
                sub_tokens.insert(
                    rep.submission_id,
                    u64::from(rep.local_steps) * u64::from(tokens_per_step),
                );
            }
            wall_t += barrier_dur;
            let tick = cluster.agg.process_pending_once().await?;
            accepted_count += tick.accepted;
            for v in &tick.verdicts {
                lag_sum += v.lag;
                lag_count += 1;
                max_lag = max_lag.max(v.lag);
                // Credit ONLY accepted submissions identically to async regimes (Astra #008 Sec 3)!
                if v.accepted {
                    if let Some(&toks) = sub_tokens.get(&v.submission_id) {
                        total_useful_tokens += toks;
                    }
                }
            }
            if let (Some(hl), Some(hp)) = (tick.heldout_loss, tick.heldout_ppl) {
                final_loss = hl;
                final_ppl = hp;
                trajectory.push(FleetPoint {
                    wall_sec: (wall_t * 100.0).round() / 100.0,
                    global_step: tick.new_global_step,
                    heldout_loss: (hl * 10000.0).round() / 10000.0,
                    heldout_ppl: (hp * 100.0).round() / 100.0,
                    lag: 0,
                    worker: "sync-barrier(3)".into(),
                });
            }
        }
    } else {
        // Discrete-event continuous semi-async timeline (ZERO barrier idle wait!)
        struct InFlight {
            worker_idx: usize,
            finish_t: f64,
            lease: LeaseResponse,
        }
        let mut inflight: Vec<InFlight> = Vec::new();
        for (i, w) in workers.iter().enumerate() {
            let l = w.request_lease().await?;
            let dur = (l.signed_ticket.ticket.total_tokens() as f64) / speeds[i].1 + 0.15;
            inflight.push(InFlight {
                worker_idx: i,
                finish_t: dur,
                lease: l,
            });
        }

        loop {
            // Pop earliest finishing worker on simulated wall-clock
            let Some((min_pos, _)) = inflight
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.finish_t.total_cmp(&b.1.finish_t))
            else {
                break;
            };
            if inflight[min_pos].finish_t > wall_budget_secs {
                break;
            }
            let job = inflight.remove(min_pos);
            let wi = job.worker_idx;
            let now_t = job.finish_t;

            let rep = workers[wi].execute_lease(job.lease, None).await?;
            if rep.used_checkpoint_diff {
                diff_rounds += 1;
            } else {
                full_rounds += 1;
            }
            dl_bytes += rep.downloaded_bytes;
            ul_bytes += rep.uploaded_delta_bytes;

            let tick = cluster.agg.process_pending_once().await?;
            for v in &tick.verdicts {
                lag_sum += v.lag;
                lag_count += 1;
                max_lag = max_lag.max(v.lag);
                if v.accepted {
                    accepted_count += 1;
                    total_useful_tokens += u64::from(rep.local_steps) * u64::from(tokens_per_step);
                } else if v.reason.contains("stale") {
                    stale_drops += 1;
                }
            }
            if let (Some(hl), Some(hp)) = (tick.heldout_loss, tick.heldout_ppl) {
                final_loss = hl;
                final_ppl = hp;
                let lag = tick.verdicts.first().map(|v| v.lag).unwrap_or(0);
                trajectory.push(FleetPoint {
                    wall_sec: (now_t * 100.0).round() / 100.0,
                    global_step: tick.new_global_step,
                    heldout_loss: (hl * 10000.0).round() / 10000.0,
                    heldout_ppl: (hp * 100.0).round() / 100.0,
                    lag,
                    worker: speeds[wi].0.into(),
                });
            }

            // Immediately re-lease this worker with zero idle gap!
            let next_lease = workers[wi].request_lease().await?;
            let next_dur = (next_lease.signed_ticket.ticket.total_tokens() as f64) / speeds[wi].1 + 0.15;
            inflight.push(InFlight {
                worker_idx: wi,
                finish_t: now_t + next_dur,
                lease: next_lease,
            });
        }
    }

    let avg_idle_pct = (total_idle_sec / (wall_budget_secs * 3.0).max(1e-6)) * 100.0;
    let mean_lag = if lag_count > 0 {
        lag_sum as f64 / lag_count as f64
    } else {
        0.0
    };

    Ok(FleetRegimeSummary {
        regime: regime_name.to_owned(),
        wall_budget_secs,
        real_gpu_wall_secs: (t_real.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        initial_loss: (cluster.initial_loss * 10000.0).round() / 10000.0,
        initial_ppl: (cluster.initial_ppl * 100.0).round() / 100.0,
        final_loss: (final_loss * 10000.0).round() / 10000.0,
        final_ppl: (final_ppl * 100.0).round() / 100.0,
        ppl_drop: ((cluster.initial_ppl - final_ppl) * 100.0).round() / 100.0,
        global_steps: cluster.agg.outer.global_step,
        accepted_submissions: accepted_count,
        stale_dropped_submissions: stale_drops,
        mean_lag: (mean_lag * 100.0).round() / 100.0,
        max_lag,
        avg_gpu_idle_pct: (avg_idle_pct * 10.0).round() / 10.0,
        total_useful_tokens,
        diff_patch_rounds: diff_rounds,
        full_ckpt_rounds: full_rounds,
        total_downloaded_mib: ((dl_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        total_uploaded_mib: ((ul_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        trajectory,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Fleet {
            device,
            dtype,
            wall_budget_secs,
            seq_len,
            micro_batch,
        } => {
            let spec = ModelSpec::tiny_v1_7_oracle();
            eprintln!("[stress] Running 3-regime 1x/4x/10x heterogeneous fleet benchmark on {device:?} ({dtype:?})...");
            let r_sync = run_fleet_regime(
                "rigid_sync",
                "sync_rigid",
                &spec,
                device,
                dtype,
                micro_batch,
                seq_len,
                wall_budget_secs,
            )
            .await?;
            eprintln!(
                "[stress] rigid_sync done: steps={}, ppl {:.2}->{:.2}, idle={:.1}%",
                r_sync.global_steps, r_sync.initial_ppl, r_sync.final_ppl, r_sync.avg_gpu_idle_pct
            );

            let r_async_fixed = run_fleet_regime(
                "async_fixed_h",
                "async_fixed_h",
                &spec,
                device,
                dtype,
                micro_batch,
                seq_len,
                wall_budget_secs,
            )
            .await?;
            eprintln!(
                "[stress] async_fixed_h done: steps={}, ppl {:.2}->{:.2}, mean_lag={:.2}, max_lag={}, stale_drops={}",
                r_async_fixed.global_steps,
                r_async_fixed.initial_ppl,
                r_async_fixed.final_ppl,
                r_async_fixed.mean_lag,
                r_async_fixed.max_lag,
                r_async_fixed.stale_dropped_submissions
            );

            let r_ewc = run_fleet_regime(
                "semi_async_diloco_v2_ewc",
                "diloco_v2_ewc",
                &spec,
                device,
                dtype,
                micro_batch,
                seq_len,
                wall_budget_secs,
            )
            .await?;
            eprintln!(
                "[stress] semi_async_diloco_v2_ewc done: steps={}, ppl {:.2}->{:.2}, mean_lag={:.2}, max_lag={}, stale_drops={}, diff_rounds={}",
                r_ewc.global_steps,
                r_ewc.initial_ppl,
                r_ewc.final_ppl,
                r_ewc.mean_lag,
                r_ewc.max_lag,
                r_ewc.stale_dropped_submissions,
                r_ewc.diff_patch_rounds
            );

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "experiment": "phase3_heterogeneous_fleet_1x_4x_10x",
                    "device": format!("{device:?}"),
                    "dtype": format!("{dtype:?}"),
                    "regimes": [r_sync, r_async_fixed, r_ewc],
                }))?
            );
        }
        Command::Poisoning {
            device,
            dtype,
            seq_len,
            micro_batch,
        } => {
            let spec = ModelSpec::tiny_v1_7_oracle();
            let tokens_per_step = (micro_batch * seq_len * 2) as u32;
            let scheduler = WallClockSchedulerConfig {
                target_job_secs: 2.0,
                tokens_per_step,
                h_min: 3,
                h_max: 4,
                staleness_half_life: 3.0,
                max_lag: 4,
                ref_tokens: u64::from(tokens_per_step) * 3,
            };
            let mut cluster = launch_cluster(
                "poisoning_gpu",
                spec.clone(),
                scheduler,
                micro_batch,
                seq_len,
                device,
                dtype,
                12.0,
                SaveDType::F32,
                0.015,
            )
            .await?;

            let mut honest = VolunteerWorker::new(
                "honest-r9700",
                &cluster.coord_url,
                spec.clone(),
                device,
                dtype,
                12 * 1024 * 1024 * 1024,
                micro_batch,
                seq_len,
                1000.0,
                false,
            )?;

            // Warm outer momentum with 2 honest GPU rounds
            for r in 0..2 {
                let _ = honest.run_one_round(None).await?;
                let tick = cluster.agg.process_pending_once().await?;
                if tick.accepted != 1 {
                    bail!("honest warmup round {r} unexpectedly rejected: {:?}", tick.verdicts);
                }
            }
            let (pre_attack_loss, pre_attack_ppl) = cluster.agg.evaluate_heldout()?;
            let pre_attack_step = cluster.agg.outer.global_step;
            let pre_attack_embed = cluster.agg.outer.master["embed_tokens.weight"].clone();
            let pre_attack_norm = cluster.agg.outer.master["norm.weight"].clone();

            let mut attacker = VolunteerWorker::new(
                "adversary-gpu",
                &cluster.coord_url,
                spec,
                device,
                dtype,
                12 * 1024 * 1024 * 1024,
                micro_batch,
                seq_len,
                1000.0,
                false,
            )?;

            let attacks: [(&str, DeltaAttack); 4] = [
                ("sign_flip", DeltaAttack::SignFlip),
                ("gaussian_noise", DeltaAttack::GaussianNoise { sigma: 0.04 }),
                ("scale_10x", DeltaAttack::Scale10x),
                ("backdoor_hijack", DeltaAttack::BackdoorHijack),
            ];

            let mut results = Vec::new();
            let mut blocked_count = 0usize;
            for (name, atk) in attacks {
                let _ = attacker.run_one_round(Some(atk)).await?;
                let tick = cluster.agg.process_pending_once().await?;
                let v = &tick.verdicts[0];
                let blocked = !v.accepted && v.severe_attack;
                if blocked {
                    blocked_count += 1;
                }
                results.push(json!({
                    "attack": name,
                    "blocked": blocked,
                    "detected_at": v.stage,
                    "reason": v.reason,
                    "delta_l2_norm": v.delta_l2_norm,
                    "cosine_with_momentum": v.cosine_with_momentum,
                    "canary_loss_before": v.canary_loss_before,
                    "canary_loss_after": v.canary_loss_after,
                }));
            }

            let (post_attack_loss, post_attack_ppl) = cluster.agg.evaluate_heldout()?;
            let post_attack_step = cluster.agg.outer.global_step;
            let embed_drift = pre_attack_embed
                .iter()
                .zip(cluster.agg.outer.master["embed_tokens.weight"].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let norm_drift = pre_attack_norm
                .iter()
                .zip(cluster.agg.outer.master["norm.weight"].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if post_attack_step != pre_attack_step || embed_drift > 0.0 || norm_drift > 0.0 {
                bail!(
                    "poisoning defense mutated server state: step {pre_attack_step}->{post_attack_step}, embed_drift={embed_drift}, norm_drift={norm_drift}"
                );
            }
            let status: ClusterStatusResponse = reqwest::Client::new()
                .get(format!("{}/v2/status", cluster.coord_url))
                .send()
                .await?
                .json()
                .await?;

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "experiment": "phase3_poisoning_defense_gpu",
                    "device": format!("{device:?}"),
                    "dtype": format!("{dtype:?}"),
                    "blocked": format!("{blocked_count}/4"),
                    "all_blocked": blocked_count == 4,
                    "pre_attack_loss": pre_attack_loss,
                    "post_attack_loss": post_attack_loss,
                    "pre_attack_ppl": pre_attack_ppl,
                    "post_attack_ppl": post_attack_ppl,
                    "global_step_after": status.global_step,
                    "accepted_submissions": status.accepted_submissions,
                    "rejected_submissions": status.rejected_submissions,
                    "attacks": results,
                }))?
            );
            if blocked_count != 4 {
                bail!("poisoning defense failed: only {blocked_count}/4 attacks blocked");
            }
        }
        Command::Moe100m {
            device,
            dtype,
            seq_len,
            micro_batch,
            local_steps,
            sparse_keep_ratio,
            option_a,
            optim,
        } => {
            let mut spec = ModelSpec::moe_100m_smoke();
            if option_a {
                use cg_proto::{AnchorFreezePolicy, MoeInitMode, MoeRouterMode, MoeTargetSections};
                spec.name = "crowd-v2-moe-100m-option-a-smoke".into();
                if let Some(m) = spec.moe.as_mut() {
                    m.anchor_freeze_policy = Some(AnchorFreezePolicy::FullAnchor);
                    m.router_mode = MoeRouterMode::CosineSigmoid;
                    m.init_mode = MoeInitMode::ZeroDown;
                    m.target_sections = MoeTargetSections::CoreAndExit;
                    m.per_loop_alpha = true;
                    m.use_load_bias = true;
                    m.max_gate_sum = Some(1.0);
                }
            }
            let moe_blocks = if option_a {
                spec.num_core_layers + spec.num_exit_layers
            } else {
                spec.physical_layers()
            };
            let expert_params = moe_blocks
                * spec.moe.as_ref().unwrap().num_experts
                * 3
                * spec.hidden_size
                * spec.moe.as_ref().unwrap().expert_intermediate_size;
            eprintln!(
                "[stress-moe100m] Launching {} (total_core={}, moe_expert_params={}, option_a={}) on {device:?} ({dtype:?})...",
                spec.name,
                spec.core_param_count(),
                expert_params,
                option_a
            );

            let tokens_per_step = (micro_batch * seq_len * 2) as u32;
            let scheduler = WallClockSchedulerConfig {
                target_job_secs: 5.0,
                tokens_per_step,
                h_min: local_steps,
                h_max: local_steps,
                staleness_half_life: 3.0,
                max_lag: 4,
                ref_tokens: u64::from(tokens_per_step) * u64::from(local_steps),
            };

            let t0 = Instant::now();
            let mut cluster = launch_cluster(
                if option_a { "moe_100m_opt_a_gpu" } else { "moe_100m_gpu" },
                spec.clone(),
                scheduler,
                micro_batch,
                seq_len,
                device,
                dtype,
                20.0,
                SaveDType::Bf16,
                0.02,
            )
            .await?;

            // Snapshot frozen anchor weights BEFORE rounds to verify bit-exact anchor preservation!
            let anchor_before = cluster.agg.outer.master["entry_blocks.0.gate_proj.weight"].clone();
            let embed_before = cluster.agg.outer.master["embed_tokens.weight"].clone();
            let engram_before = cluster.agg.outer.master.get("engram.table.weight").cloned();
            let router_key = if option_a {
                "core_blocks.0.moe.router.keys"
            } else {
                "entry_blocks.0.moe.router.weight"
            };
            let router_before = cluster.agg.outer.master[router_key].clone();
            let expert_keys: Vec<String> = cluster
                .agg
                .outer
                .master
                .keys()
                .filter(|k| k.contains(".moe.experts.") && k.ends_with(".down_proj.weight"))
                .cloned()
                .collect();
            let experts_before: Vec<(String, Vec<f32>)> = expert_keys
                .iter()
                .map(|k| (k.clone(), (*cluster.agg.outer.master[k]).clone()))
                .collect();
            let unique_snap_before = cluster.agg.outer.unique_snapshot_bytes();

            let mut worker = VolunteerWorker::new(
                "vol-r9700-moe100m",
                &cluster.coord_url,
                spec.clone(),
                device,
                dtype,
                28 * 1024 * 1024 * 1024,
                micro_batch,
                seq_len,
                2000.0,
                false,
            )?;
            let opt_mode = match optim.to_ascii_lowercase().as_str() {
                "adamw" => cg_engine::HostOptimMode::AdamW,
                "muon" => cg_engine::HostOptimMode::Muon,
                "normuon" => cg_engine::HostOptimMode::NorMuon,
                other => bail!("unknown --optim '{other}'; expected adamw, muon, or normuon"),
            };
            if opt_mode != cg_engine::HostOptimMode::AdamW {
                worker.engine.set_optimizer_mode(opt_mode, None, None);
                // Critical production invariant: verifier Layer-3 Spot-Audit MUST replay with the
                // same inner optimizer family as volunteers, otherwise honest Muon/NorMuon deltas
                // have cosine ~0.51 against AdamW replay and get false-positive banned!
                cluster.agg.set_optimizer_mode(opt_mode, None, None);
            }
            if option_a {
                // Force Layer-3 deterministic Spot-Audit on every Option-A round to prove parity.
                cluster.agg.verify_cfg.force_spot_audit = true;
            }
            worker.sparse_keep_ratio = sparse_keep_ratio;
            let resolved_optim_mode = worker.engine.optimizer_mode_label().to_owned();
            let agg_optim_mode = cluster.agg.engine.optimizer_mode_label().to_owned();
            let ns_calls_before = worker.engine.optimizer_ns_calls();

            let n_rounds = if option_a { 2usize } else { 1usize };
            let mut last_rep = None;
            let mut last_tick = None;
            let mut spot_audit_cosines: Vec<Option<f64>> = Vec::with_capacity(n_rounds);
            for r_i in 0..n_rounds {
                let rep = worker.run_one_round(None).await?;
                let tick = cluster.agg.process_pending_once().await?;
                if tick.accepted != 1 {
                    bail!("MoE-100M round {} rejected: {:?}", r_i + 1, tick.verdicts);
                }
                let round_cos = tick.verdicts[0].spot_audit_cosine;
                if option_a {
                    let c = round_cos.ok_or_else(|| {
                        anyhow::anyhow!(
                            "Expected forced Layer-3 Spot-Audit cosine on Option-A round {}, got None",
                            r_i + 1
                        )
                    })?;
                    if !c.is_finite() || c < cluster.agg.verify_cfg.spot_audit_min_cosine {
                        bail!("Option-A round {} spot_audit_cosine {c} invalid", r_i + 1);
                    }
                }
                spot_audit_cosines.push(round_cos);
                last_rep = Some(rep);
                last_tick = Some(tick);
            }
            let rep = last_rep.unwrap();
            let tick = last_tick.unwrap();

            let max_diff_slice = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
            };
            let anchor_max_diff =
                max_diff_slice(&anchor_before, &cluster.agg.outer.master["entry_blocks.0.gate_proj.weight"]);
            let embed_max_diff =
                max_diff_slice(&embed_before, &cluster.agg.outer.master["embed_tokens.weight"]);
            let engram_max_diff = engram_before.as_ref().map(|eb| {
                max_diff_slice(eb, &cluster.agg.outer.master["engram.table.weight"])
            });
            let router_max_diff =
                max_diff_slice(&router_before, &cluster.agg.outer.master[router_key]);
            let ns_calls_delta = worker.engine.optimizer_ns_calls().saturating_sub(ns_calls_before);
            if opt_mode != cg_engine::HostOptimMode::AdamW && ns_calls_delta == 0 {
                bail!("Expected positive Newton-Schulz calls under {resolved_optim_mode}, got 0!");
            }
            let mut active_expert_max_diff = 0.0_f32;
            let mut moved_expert_slices = 0usize;
            for (ek, before_v) in &experts_before {
                let d = max_diff_slice(before_v, &cluster.agg.outer.master[ek]);
                if d > 0.0 {
                    moved_expert_slices += 1;
                    active_expert_max_diff = active_expert_max_diff.max(d);
                }
            }
            if active_expert_max_diff <= 0.0 || moved_expert_slices == 0 {
                bail!("No MoE expert down_proj slice moved on server master after accepted round!");
            }
            let unique_snap_after = cluster.agg.outer.unique_snapshot_bytes();
            let naive_full_snap_bytes = unique_snap_before * (n_rounds + 1);
            let cow_savings_ratio =
                (naive_full_snap_bytes as f64) / (unique_snap_after.max(1) as f64);

            if anchor_max_diff > 0.0 {
                bail!("Frozen anchor FFN drifted: {anchor_max_diff}");
            }
            if option_a && (embed_max_diff > 0.0 || engram_max_diff.unwrap_or(0.0) > 0.0) {
                bail!(
                    "Option-A FullAnchor freeze violated: embed={embed_max_diff} engram={engram_max_diff:?}"
                );
            }

            let raw_bf16_bytes = (spec.core_param_count() + spec.engram_table_param_count()) * 2;
            let trainable_bf16_bytes: usize = cluster
                .agg
                .outer
                .master
                .iter()
                .filter(|(k, _)| !spec.is_param_frozen(k))
                .map(|(_, v)| v.len() * 2)
                .sum();
            let v = &tick.verdicts[0];
            if option_a && v.spot_audit_cosine.is_none() {
                bail!("Expected forced Layer-3 Spot-Audit cosine on Option-A round, got None");
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "experiment": if option_a { "phase3_moe_100m_option_a_gpu" } else { "phase3_moe_100m_expert_smoke_gpu" },
                    "preset": spec.name,
                    "option_a": option_a,
                    "optim_mode": resolved_optim_mode,
                    "agg_optim_mode": agg_optim_mode,
                    "ns_calls_delta": ns_calls_delta,
                    "rounds": n_rounds,
                    "device": format!("{device:?}"),
                    "dtype": format!("{dtype:?}"),
                    "total_core_params": spec.core_param_count(),
                    "moe_expert_params": expert_params,
                    "freeze_anchor": true,
                    "anchor_max_diff": anchor_max_diff,
                    "embed_max_diff": embed_max_diff,
                    "engram_max_diff": engram_max_diff,
                    "router_max_diff": router_max_diff,
                    "active_expert_max_diff": active_expert_max_diff,
                    "moved_expert_slices": moved_expert_slices,
                    "unique_snapshot_bytes_before": unique_snap_before,
                    "unique_snapshot_bytes_after": unique_snap_after,
                    "cow_ram_savings_vs_naive_x": (cow_savings_ratio * 100.0).round() / 100.0,
                    "peak_rss_vmhwm_mib": read_proc_vm_hwm_mib(),
                    "local_steps": rep.local_steps,
                    "cgpt2_upload_bytes": rep.uploaded_delta_bytes,
                    "cgpt2_upload_mib": ((rep.uploaded_delta_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
                    "compression_vs_all_bf16": ((raw_bf16_bytes as f64 / rep.uploaded_delta_bytes as f64) * 100.0).round() / 100.0,
                    "compression_vs_trainable_bf16": ((trainable_bf16_bytes as f64 / rep.uploaded_delta_bytes as f64) * 100.0).round() / 100.0,
                    "canary_loss_before": v.canary_loss_before,
                    "canary_loss_after": v.canary_loss_after,
                    "global_step": tick.new_global_step,
                    "heldout_loss_before": cluster.initial_loss,
                    "heldout_loss_after": tick.heldout_loss,
                    "heldout_ppl_before": cluster.initial_ppl,
                    "heldout_ppl_after": tick.heldout_ppl,
                    "verdict": v,
                    "spot_audit_cosines": spot_audit_cosines,
                    "total_wall_secs": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                }))?
            );
        }
        Command::AuditChain {
            device,
            dtype,
            seq_len,
            micro_batch,
            local_steps,
            hops,
            optim,
        } => {
            use cg_proto::{AnchorFreezePolicy, MoeInitMode, MoeRouterMode, MoeTargetSections};
            use std::collections::BTreeMap;

            let mut spec = ModelSpec::moe_100m_smoke();
            spec.name = "crowd-v2-moe-100m-option-a-audit-chain".into();
            if let Some(m) = spec.moe.as_mut() {
                m.anchor_freeze_policy = Some(AnchorFreezePolicy::FullAnchor);
                m.router_mode = MoeRouterMode::CosineSigmoid;
                m.init_mode = MoeInitMode::ZeroDown;
                m.target_sections = MoeTargetSections::CoreAndExit;
                m.per_loop_alpha = true;
                m.use_load_bias = true;
                m.max_gate_sum = Some(1.0);
            }
            let spec_sha = spec.spec_sha256();
            let opt_mode = match optim.to_ascii_lowercase().as_str() {
                "adamw" => cg_engine::HostOptimMode::AdamW,
                "muon" => cg_engine::HostOptimMode::Muon,
                "normuon" => cg_engine::HostOptimMode::NorMuon,
                other => bail!("unknown --optim '{other}'; expected adamw, muon, or normuon"),
            };

            let t0 = Instant::now();
            let tokens_per_step = (micro_batch * seq_len * 2) as u32;
            let scheduler = WallClockSchedulerConfig {
                target_job_secs: 5.0,
                tokens_per_step,
                h_min: 1,
                h_max: 1,
                staleness_half_life: 3.0,
                max_lag: hops.max(4) + 4,
                ref_tokens: u64::from(tokens_per_step),
            };
            eprintln!(
                "[audit-chain] Building {hops}-hop BF16+INT4 checkpoint-diff chain on {} ({device:?}, {dtype:?}, optim={optim}, probe H={local_steps})...",
                spec.name
            );
            let profile_id = match opt_mode {
                cg_engine::HostOptimMode::AdamW => "adamw_v1",
                cg_engine::HostOptimMode::Muon => "muon_ns5_fresh_v1",
                cg_engine::HostOptimMode::NorMuon => "normuon_ns5_fresh_v1",
            };
            let mut cluster = launch_cluster_with_profile(
                "audit_chain_opt_a",
                spec.clone(),
                scheduler,
                micro_batch,
                seq_len,
                device,
                dtype,
                28.0,
                SaveDType::Bf16,
                0.05,
                Some(profile_id),
            )
            .await?;
            cluster.agg.verify_cfg.force_spot_audit = false;
            if opt_mode != cg_engine::HostOptimMode::AdamW {
                cluster.agg.set_optimizer_mode(opt_mode, None, None);
            }

            let mut worker = VolunteerWorker::new(
                "vol-audit-chain",
                &cluster.coord_url,
                spec.clone(),
                device,
                dtype,
                28 * 1024 * 1024 * 1024,
                micro_batch,
                seq_len,
                2000.0,
                false,
            )?;
            if opt_mode != cg_engine::HostOptimMode::AdamW {
                worker.engine.set_optimizer_mode(opt_mode, None, None);
            }

            // Advance server from step 0 -> step `hops` via real accepted rounds so the store
            // contains both checkpoints/step_{hops}/model.safetensors (BF16) and every real
            // CGPT2 INT4 diff edge diffs/step_{k}_to_{k+1}.cgpt2!
            for r in 0..hops {
                let _ = worker.run_one_round(None).await?;
                let tick = cluster.agg.process_pending_once().await?;
                if tick.accepted != 1 {
                    bail!("audit-chain setup round {} rejected: {:?}", r + 1, tick.verdicts);
                }
            }
            let target_step = cluster.agg.outer.global_step;
            if target_step != hops {
                bail!("expected global_step={hops}, got {target_step}");
            }

            // Freeze server at target_step (no intervening merges!) and snapshot exact FP32 master.
            let target_master: BTreeMap<String, Vec<f32>> = cluster
                .agg
                .outer
                .master
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect();

            // Path A: Full BF16 checkpoint at target_step (0 diff hops)
            let full_ckpt_bytes = cluster
                .agg
                .store
                .get_bytes(&format!("checkpoints/step_{target_step}/model.safetensors"))
                .await?;
            let path_a_weights = decode_hf_safetensors_bytes(&full_ckpt_bytes, &spec)?;

            // Path B: BF16 checkpoint at step 0 + exact `hops` sequential CGPT2 INT4 diffs!
            let base0_bytes = cluster
                .agg
                .store
                .get_bytes("checkpoints/step_0/model.safetensors")
                .await?;
            let mut path_b_weights = decode_hf_safetensors_bytes(&base0_bytes, &spec)?;
            let mut applied_hops = 0u64;
            for h in 0..target_step {
                let diff_bytes = cluster
                    .agg
                    .store
                    .get_bytes(&format!("diffs/step_{h}_to_{}.cgpt2", h + 1))
                    .await?;
                let next_s = apply_checkpoint_diff(&mut path_b_weights, &diff_bytes, h, &spec_sha)?;
                if next_s != h + 1 {
                    bail!("diff hop {h} landed on step {next_s}");
                }
                applied_hops += 1;
            }

            let probe_shard = TokenShard::synthetic_structured(
                spec.vocab_size as u32,
                32768,
                7777,
                "audit-chain-probe",
            )?;
            let grad_accum = 2usize;
            let tokens_per_micro = (micro_batch * seq_len) as u64;

            let run_local_h = |eng: &mut cg_model_burn::BurnComputeEngine,
                               start_w: &BTreeMap<String, Vec<f32>>|
             -> Result<(BTreeMap<String, Vec<f32>>, u32, u64)> {
                let ns0 = eng.optimizer_ns_calls();
                eng.reload_weights(start_w)?;
                let mut offset = 0u64;
                let mut committed = 0u32;
                for _ in 0..local_steps {
                    eng.zero_grads();
                    for _ in 0..grad_accum {
                        let b = probe_shard.sample_microbatch(offset, micro_batch, seq_len);
                        offset = offset.wrapping_add(tokens_per_micro);
                        let _ = eng.forward_backward_microbatch(&b, micro_batch, seq_len)?;
                    }
                    let orep = eng.optimizer_step(1.0 / (grad_accum as f32))?;
                    if orep.skipped_overflow {
                        bail!("unexpected skipped_overflow in audit-chain probe");
                    }
                    committed += 1;
                }
                let end_w = eng.export_master_weights();
                let delta = compute_pseudo_gradient(start_w, &end_w)?;
                let ns_d = eng.optimizer_ns_calls().saturating_sub(ns0);
                Ok((delta, committed, ns_d))
            };

            // Precompute canonical server-master replay ONCE from frozen FP32 target_master!
            let (server_master_replay_delta, server_committed, server_ns_delta) =
                run_local_h(&mut cluster.agg.engine, &target_master)?;

            let eval_path = |label: &str,
                             hop_count: u64,
                             start_w: &BTreeMap<String, Vec<f32>>,
                             w_eng: &mut cg_model_burn::BurnComputeEngine,
                             v_eng: &mut cg_model_burn::BurnComputeEngine|
             -> Result<serde_json::Value> {
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                let mut train_diff_sq = 0.0_f64;
                let mut train_ref_sq = 0.0_f64;
                let mut max_abs = 0.0_f32;
                for (k, rv) in &target_master {
                    let sv = &start_w[k];
                    let is_train = !spec.is_param_frozen(k);
                    for (&a, &b) in sv.iter().zip(rv.iter()) {
                        let d = (a - b) as f64;
                        let r = b as f64;
                        diff_sq += d * d;
                        ref_sq += r * r;
                        if is_train {
                            train_diff_sq += d * d;
                            train_ref_sq += r * r;
                        }
                        max_abs = max_abs.max((a - b).abs());
                    }
                }
                let base_rel_err = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
                let base_rel_err_trainable =
                    train_diff_sq.sqrt() / train_ref_sq.sqrt().max(1e-12);

                let (raw_worker_delta, worker_committed, worker_ns_delta) =
                    run_local_h(w_eng, start_w)?;
                let (same_start_replay_delta, same_committed, _) = run_local_h(v_eng, start_w)?;

                let blob = encode_cgpt2(
                    &raw_worker_delta,
                    target_step,
                    target_step,
                    &spec_sha,
                    Cgpt2EncodeConfig::default(),
                )?;
                let decoded_packet = decode_cgpt2(&blob)?.tensors;

                let cos1_raw_vs_same_start =
                    global_cosine(&raw_worker_delta, &same_start_replay_delta)?;
                let cos2_packet_vs_raw = global_cosine(&decoded_packet, &raw_worker_delta)?;
                let cos3_packet_vs_server_master =
                    global_cosine(&decoded_packet, &server_master_replay_delta)?;
                let cos_raw_vs_server_master =
                    global_cosine(&raw_worker_delta, &server_master_replay_delta)?;

                Ok(json!({
                    "path": label,
                    "diff_hops": hop_count,
                    "base_rel_err": base_rel_err,
                    "base_rel_err_trainable": base_rel_err_trainable,
                    "base_max_abs_diff": max_abs,
                    "worker_committed_updates": worker_committed,
                    "same_start_committed_updates": same_committed,
                    "worker_ns_calls_delta": worker_ns_delta,
                    "cgpt2_packet_bytes": blob.len(),
                    "cos1_raw_vs_same_start_replay": cos1_raw_vs_same_start,
                    "cos2_packet_vs_raw_worker": cos2_packet_vs_raw,
                    "cos_raw_vs_server_master_replay": cos_raw_vs_server_master,
                    "cos3_packet_vs_server_master_replay": cos3_packet_vs_server_master,
                    "passes_095_gate": cos3_packet_vs_server_master.is_finite()
                        && cos3_packet_vs_server_master >= 0.95,
                }))
            };

            let res_full = eval_path(
                "full_bf16_ckpt",
                0,
                &path_a_weights,
                &mut worker.engine,
                &mut cluster.agg.engine,
            )?;
            let res_diff = eval_path(
                "diff_chain_int4",
                applied_hops,
                &path_b_weights,
                &mut worker.engine,
                &mut cluster.agg.engine,
            )?;

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "experiment": "astra_009_sec3_audit_chain_replay_integrity",
                    "preset": spec.name,
                    "device": format!("{device:?}"),
                    "dtype": format!("{dtype:?}"),
                    "checkpoint_dtype": "Bf16",
                    "worker_optim_mode": worker.engine.optimizer_mode_label(),
                    "verifier_optim_mode": cluster.agg.engine.optimizer_mode_label(),
                    "target_step": target_step,
                    "hops": applied_hops,
                    "probe_local_steps_H": local_steps,
                    "grad_accum": grad_accum,
                    "server_master_committed_updates": server_committed,
                    "server_master_ns_calls_delta": server_ns_delta,
                    "paths": [res_full, res_diff],
                    "total_wall_secs": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                }))?
            );
        }
        Command::CrossAudit {
            preset,
            device,
            dtype,
            vram_limit_gb,
            optim,
            local_steps,
            grad_accum,
            micro_batch,
            seq_len,
            seed,
            label,
            disable_scaler,
            save_raw,
            export_bundle,
            verify_bundle,
        } => {
            use cg_proto::{AnchorFreezePolicy, MoeInitMode, MoeRouterMode, MoeTargetSections};
            use std::collections::BTreeMap;

            #[derive(Debug, Clone, Serialize, Deserialize)]
            struct CrossAuditBundle {
                preset: String,
                spec_sha256: String,
                seed: u64,
                start_weights_fnv64: u64,
                total_key_count: usize,
                local_steps: u32,
                grad_accum: usize,
                micro_batch: usize,
                seq_len: usize,
                worker_label: String,
                worker_device: String,
                worker_dtype: String,
                worker_vram_limit_gb: f64,
                worker_optim_arg: String,
                worker_optim_mode: String,
                worker_scaler_before: f32,
                worker_scaler_after: f32,
                worker_ns_calls_delta: u64,
                worker_attempts: u32,
                worker_committed_updates: u32,
                worker_skipped_overflows: u32,
                worker_consumed_tokens: u64,
                worker_first_loss: f32,
                worker_last_loss: f32,
                worker_raw_l2_norm: f64,
                worker_max_abs_frozen_delta_raw: f32,
                worker_max_abs_frozen_delta_packet: f32,
                worker_layer1_frozen_exact_zero: bool,
                worker_cos_cgpt2_vs_raw: f64,
                cgpt2_packet_bytes: usize,
                cgpt2_packet_fnv64: u64,
                cgpt2_packet_path: String,
                raw_delta_path: Option<String>,
            }

            let build_preset = |name: &str| -> Result<ModelSpec> {
                match name.to_ascii_lowercase().as_str() {
                    "tiny-option-a" => Ok(ModelSpec::tiny_v2_option_a_oracle()),
                    "v18-tiny" => {
                        let mut s = ModelSpec::tiny_v1_7_oracle();
                        s.name = "crowd-v1.8-tiny-gated-258".into();
                        s.gqa_output_gate = true;
                        s.core_gqa_layers = Some(vec![1]); // 1-indexed core layer!
                        Ok(s)
                    }
                    "moe-100m-option-a" => {
                        let mut s = ModelSpec::moe_100m_smoke();
                        s.name = "crowd-v2-moe-100m-option-a-cross-audit".into();
                        if let Some(m) = s.moe.as_mut() {
                            m.anchor_freeze_policy = Some(AnchorFreezePolicy::FullAnchor);
                            m.router_mode = MoeRouterMode::CosineSigmoid;
                            m.init_mode = MoeInitMode::ZeroDown;
                            m.target_sections = MoeTargetSections::CoreAndExit;
                            m.per_loop_alpha = true;
                            m.use_load_bias = true;
                            m.max_gate_sum = Some(1.0);
                        }
                        Ok(s)
                    }
                    other => bail!(
                        "unknown --preset '{other}'; expected tiny-option-a, v18-tiny, or moe-100m-option-a"
                    ),
                }
            };

            let parse_opt = |s: &str| -> Result<cg_engine::HostOptimMode> {
                match s.to_ascii_lowercase().as_str() {
                    "adamw" => Ok(cg_engine::HostOptimMode::AdamW),
                    "muon" => Ok(cg_engine::HostOptimMode::Muon),
                    "normuon" => Ok(cg_engine::HostOptimMode::NorMuon),
                    other => bail!("unknown --optim '{other}'; expected adamw, muon, or normuon"),
                }
            };

            let fnv64_bytes = |bytes: &[u8]| -> u64 {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in bytes {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h
            };

            // Astra `#012` Sec 3: hash ALL elements of ALL keys (including `engram.table.weight`)!
            let weights_fnv64_full = |w: &BTreeMap<String, Vec<f32>>| -> u64 {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for (k, vals) in w {
                    for &b in k.as_bytes() {
                        h ^= u64::from(b);
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    for &v in vals {
                        for b in v.to_bits().to_le_bytes() {
                            h ^= u64::from(b);
                            h = h.wrapping_mul(0x0000_0100_0000_01b3);
                        }
                    }
                }
                h
            };

            let delta_l2_and_rel = |a: &BTreeMap<String, Vec<f32>>, b: &BTreeMap<String, Vec<f32>>| -> (f64, f64, f64) {
                let (mut sa, mut sb, mut sd) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (k, av) in a {
                    let bv = &b[k];
                    for (&x, &y) in av.iter().zip(bv.iter()) {
                        let xf = f64::from(x);
                        let yf = f64::from(y);
                        sa += xf * xf;
                        sb += yf * yf;
                        sd += (xf - yf) * (xf - yf);
                    }
                }
                let na = sa.sqrt();
                let nb = sb.sqrt();
                let rel = sd.sqrt() / nb.max(1e-18);
                (na, nb, rel)
            };

            let max_frozen_delta = |spec: &ModelSpec, delta: &BTreeMap<String, Vec<f32>>| -> f32 {
                let mut mx = 0.0_f32;
                for (k, vals) in delta {
                    if spec.is_param_frozen(k) || k.ends_with(".moe.router.load_bias") {
                        for &v in vals {
                            mx = mx.max(v.abs());
                        }
                    }
                }
                mx
            };

            let write_raw_delta_bin = |path: &std::path::Path, delta: &BTreeMap<String, Vec<f32>>| -> Result<()> {
                let mut buf = Vec::new();
                buf.extend_from_slice(&(delta.len() as u32).to_le_bytes());
                for (k, vals) in delta {
                    let kb = k.as_bytes();
                    buf.extend_from_slice(&(kb.len() as u32).to_le_bytes());
                    buf.extend_from_slice(kb);
                    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for &v in vals {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(path, &buf)?;
                Ok(())
            };

            let read_raw_delta_bin = |path: &std::path::Path| -> Result<BTreeMap<String, Vec<f32>>> {
                let buf = std::fs::read(path)?;
                let mut cur = 0usize;
                let n_keys = u32::from_le_bytes(buf[cur..cur + 4].try_into()?) as usize;
                cur += 4;
                let mut out = BTreeMap::new();
                for _ in 0..n_keys {
                    let klen = u32::from_le_bytes(buf[cur..cur + 4].try_into()?) as usize;
                    cur += 4;
                    let k = String::from_utf8(buf[cur..cur + klen].to_vec())?;
                    cur += klen;
                    let vlen = u64::from_le_bytes(buf[cur..cur + 8].try_into()?) as usize;
                    cur += 8;
                    let mut vals = Vec::with_capacity(vlen);
                    for _ in 0..vlen {
                        vals.push(f32::from_le_bytes(buf[cur..cur + 4].try_into()?));
                        cur += 4;
                    }
                    out.insert(k, vals);
                }
                Ok(out)
            };

            struct ProbeRun {
                delta: BTreeMap<String, Vec<f32>>,
                backend: String,
                dtype: String,
                opt_label: String,
                scaler_before: f32,
                scaler_after: f32,
                ns_delta: u64,
                attempts: u32,
                committed: u32,
                skipped: u32,
                consumed_tokens: u64,
                first_loss: f32,
                last_loss: f32,
            }

            let run_local_probe = |spec: &ModelSpec,
                                   w_core: &BTreeMap<String, Vec<f32>>,
                                   engram_init: Option<Vec<f32>>,
                                   w_full: &BTreeMap<String, Vec<f32>>,
                                   dev_choice: BackendChoice,
                                   dt_choice: PrecisionMode,
                                   vlim_gb: f64,
                                   opt_mode: cg_engine::HostOptimMode,
                                   no_scaler: bool,
                                   h_steps: u32,
                                   g_accum: usize,
                                   mb: usize,
                                   sl: usize|
             -> Result<ProbeRun> {
                let vlim_bytes = (vlim_gb * 1024.0 * 1024.0 * 1024.0) as u64;
                let (dev, caps) = cg_model_burn::open_device(dev_choice, dt_choice, Some(vlim_bytes))?;
                let active_prec = caps.active_precision;
                let budget = cg_engine::VramBudgetPlanner::plan(spec, vlim_bytes, active_prec, mb, sl);
                let backend_str = caps.backend.clone();
                let mut eng = cg_model_burn::BurnComputeEngine::from_weights(
                    spec.clone(),
                    dev,
                    caps,
                    budget,
                    w_core.clone(),
                    engram_init,
                )?;
                if no_scaler {
                    eng.set_grad_scaler(cg_engine::GradScaler::disabled());
                } else {
                    eng.set_grad_scaler(cg_engine::GradScaler::for_precision(active_prec));
                }
                if opt_mode != cg_engine::HostOptimMode::AdamW {
                    eng.set_optimizer_mode(opt_mode, None, None);
                }

                let probe_shard = TokenShard::synthetic_structured(
                    spec.vocab_size as u32,
                    32768,
                    7777,
                    "cross-audit-probe",
                )?;
                let tokens_per_micro = (mb * sl) as u64;
                let ns0 = eng.optimizer_ns_calls();
                let scaler_before = eng.grad_scaler().scale();
                let mut offset = 0u64;
                let mut attempts = 0u32;
                let mut committed = 0u32;
                let mut skipped = 0u32;
                let mut consec_skips = 0u32;
                let mut first_loss = f32::NAN;
                let mut last_loss = f32::NAN;

                // Exact `cg-client`/`cg-verify` retry semantics on `skipped_overflow` (Astra `#012` Sec 3):
                // rewind `offset` to `step_start_offset`, abort after 5 consecutive skips on one step!
                while committed < h_steps {
                    let step_start_offset = offset;
                    eng.zero_grads();
                    let mut step_loss = 0.0_f32;
                    for _ in 0..g_accum {
                        let b = probe_shard.sample_microbatch(offset, mb, sl);
                        offset = offset.wrapping_add(tokens_per_micro);
                        let rep = eng.forward_backward_microbatch(&b, mb, sl)?;
                        if !rep.total_loss.is_finite() {
                            bail!("non-finite loss {} on attempt {}", rep.total_loss, attempts + 1);
                        }
                        step_loss += rep.total_loss;
                    }
                    step_loss /= g_accum.max(1) as f32;
                    attempts += 1;
                    let orep = eng.optimizer_step(1.0 / (g_accum.max(1) as f32))?;
                    if orep.skipped_overflow {
                        skipped += 1;
                        consec_skips += 1;
                        offset = step_start_offset;
                        if consec_skips >= 5 {
                            bail!(
                                "aborted cross-audit probe after 5 consecutive skipped_overflow retries at committed={committed}"
                            );
                        }
                    } else {
                        consec_skips = 0;
                        committed += 1;
                        if first_loss.is_nan() {
                            first_loss = step_loss;
                        }
                        last_loss = step_loss;
                    }
                }
                let scaler_after = eng.grad_scaler().scale();
                let end_w = eng.export_master_weights();
                if end_w.len() != w_full.len()
                    || !w_full.keys().all(|k| end_w.contains_key(k))
                {
                    bail!(
                        "exported key set mismatch (got {} vs start {}; missing engram.table.weight?)",
                        end_w.len(),
                        w_full.len()
                    );
                }
                let delta = compute_pseudo_gradient(w_full, &end_w)?;
                let ns_d = eng.optimizer_ns_calls().saturating_sub(ns0);
                let opt_label = eng.optimizer_mode_label().to_owned();
                Ok(ProbeRun {
                    delta,
                    backend: backend_str,
                    dtype: format!("{active_prec:?}"),
                    opt_label,
                    scaler_before,
                    scaler_after,
                    ns_delta: ns_d,
                    attempts,
                    committed,
                    skipped,
                    consumed_tokens: offset,
                    first_loss,
                    last_loss,
                })
            };

            let t0 = Instant::now();
            if let Some(bundle_path) = verify_bundle {
                let raw_json = std::fs::read_to_string(&bundle_path)?;
                let bundle: CrossAuditBundle = serde_json::from_str(&raw_json)?;
                let spec = build_preset(&bundle.preset)?;
                let spec_sha = spec.spec_sha256();
                if spec_sha != bundle.spec_sha256 {
                    bail!(
                        "bundle spec_sha256 mismatch: bundle={} local={spec_sha}",
                        bundle.spec_sha256
                    );
                }
                let (w_core, eg_init) = init_deterministic(&spec, bundle.seed);
                let mut w_full = w_core.clone();
                if let Some(eg) = &eg_init {
                    w_full.insert("engram.table.weight".into(), eg.clone());
                }
                let chk = weights_fnv64_full(&w_full);
                if chk != bundle.start_weights_fnv64 || w_full.len() != bundle.total_key_count {
                    bail!(
                        "start weights checksum/key mismatch: bundle=({},{}) local=({chk},{})",
                        bundle.start_weights_fnv64,
                        bundle.total_key_count,
                        w_full.len()
                    );
                }
                let pkt_bytes = std::fs::read(&bundle.cgpt2_packet_path)?;
                let pkt_fnv = fnv64_bytes(&pkt_bytes);
                if pkt_fnv != bundle.cgpt2_packet_fnv64 {
                    bail!(
                        "stale/corrupted packet at '{}': expected fnv64={}, got {pkt_fnv}",
                        bundle.cgpt2_packet_path,
                        bundle.cgpt2_packet_fnv64
                    );
                }
                let decoded = decode_cgpt2(&pkt_bytes)?.tensors;
                if decoded.len() != w_full.len() || !w_full.keys().all(|k| decoded.contains_key(k)) {
                    bail!(
                        "CGPT2 packet missing keys: decoded={} vs expected {}",
                        decoded.len(),
                        w_full.len()
                    );
                }
                let opt_mode = parse_opt(&optim)?;
                let vrun = run_local_probe(
                    &spec,
                    &w_core,
                    eg_init,
                    &w_full,
                    device,
                    dtype,
                    vram_limit_gb,
                    opt_mode,
                    disable_scaler,
                    bundle.local_steps,
                    bundle.grad_accum,
                    bundle.micro_batch,
                    bundle.seq_len,
                )?;

                let cos_c3 = global_cosine(&decoded, &vrun.delta)?;
                let (pkt_norm, verifier_norm, pkt_rel_l2) = delta_l2_and_rel(&decoded, &vrun.delta);
                let (cos_c1, raw_rel_l2, norm_ratio) = if let Some(ref rp) = bundle.raw_delta_path {
                    let raw_d = read_raw_delta_bin(std::path::Path::new(rp))?;
                    let c1 = global_cosine(&raw_d, &vrun.delta)?;
                    let (rn, vn, rl2) = delta_l2_and_rel(&raw_d, &vrun.delta);
                    (Some(c1), Some(rl2), rn / vn.max(1e-18))
                } else {
                    (None, None, bundle.worker_raw_l2_norm / verifier_norm.max(1e-18))
                };
                let verifier_max_frozen = max_frozen_delta(&spec, &vrun.delta);
                let pkt_max_frozen = max_frozen_delta(&spec, &decoded);
                let layer1_pass = pkt_max_frozen == 0.0 && bundle.worker_layer1_frozen_exact_zero;
                let passes_095 = cos_c3.is_finite()
                    && cos_c3 >= 0.95
                    && layer1_pass
                    && bundle.worker_committed_updates == bundle.local_steps
                    && vrun.committed == bundle.local_steps;
                let v_label = label.unwrap_or_else(|| format!("{}_{}_{}", vrun.backend, vrun.dtype, vrun.opt_label));

                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "experiment": "sprint2_track_b2_cross_backend_spot_audit",
                        "mode": "verify",
                        "preset": bundle.preset,
                        "total_key_count": w_full.len(),
                        "local_steps_H": bundle.local_steps,
                        "grad_accum": bundle.grad_accum,
                        "micro_batch": bundle.micro_batch,
                        "seq_len": bundle.seq_len,
                        "worker_label": bundle.worker_label,
                        "worker_device": bundle.worker_device,
                        "worker_dtype": bundle.worker_dtype,
                        "worker_optim_arg": bundle.worker_optim_arg,
                        "worker_optim_mode": bundle.worker_optim_mode,
                        "worker_scaler_before_after": [bundle.worker_scaler_before, bundle.worker_scaler_after],
                        "worker_attempts": bundle.worker_attempts,
                        "worker_committed_updates": bundle.worker_committed_updates,
                        "worker_skipped_overflows": bundle.worker_skipped_overflows,
                        "worker_ns_calls_delta": bundle.worker_ns_calls_delta,
                        "worker_first_last_loss": [bundle.worker_first_loss, bundle.worker_last_loss],
                        "worker_raw_l2_norm": bundle.worker_raw_l2_norm,
                        "worker_max_abs_frozen_delta_raw": bundle.worker_max_abs_frozen_delta_raw,
                        "packet_max_abs_frozen_delta": pkt_max_frozen,
                        "layer1_frozen_exact_zero": layer1_pass,
                        "cgpt2_packet_bytes": bundle.cgpt2_packet_bytes,
                        "verifier_label": v_label,
                        "verifier_device": vrun.backend,
                        "verifier_dtype": vrun.dtype,
                        "verifier_optim_arg": optim,
                        "verifier_optim_mode": vrun.opt_label,
                        "verifier_scaler_before_after": [vrun.scaler_before, vrun.scaler_after],
                        "verifier_attempts": vrun.attempts,
                        "verifier_committed_updates": vrun.committed,
                        "verifier_skipped_overflows": vrun.skipped,
                        "verifier_ns_calls_delta": vrun.ns_delta,
                        "verifier_first_last_loss": [vrun.first_loss, vrun.last_loss],
                        "verifier_l2_norm": verifier_norm,
                        "verifier_max_abs_frozen_delta": verifier_max_frozen,
                        "packet_l2_norm": pkt_norm,
                        "norm_ratio_worker_over_verifier": norm_ratio,
                        "c1_raw_vs_verifier_replay": cos_c1,
                        "c2_packet_vs_raw_worker": bundle.worker_cos_cgpt2_vs_raw,
                        "c3_packet_vs_verifier_replay": cos_c3,
                        "rel_l2_raw_vs_verifier": raw_rel_l2,
                        "rel_l2_packet_vs_verifier": pkt_rel_l2,
                        "passes_095_gate": passes_095,
                        "total_wall_secs": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                    }))?
                );
            } else if let Some(out_path) = export_bundle {
                let spec = build_preset(&preset)?;
                let spec_sha = spec.spec_sha256();
                let (w_core, eg_init) = init_deterministic(&spec, seed);
                let mut w_full = w_core.clone();
                if let Some(eg) = &eg_init {
                    w_full.insert("engram.table.weight".into(), eg.clone());
                }
                let chk = weights_fnv64_full(&w_full);
                let opt_mode = parse_opt(&optim)?;
                let wrun = run_local_probe(
                    &spec,
                    &w_core,
                    eg_init,
                    &w_full,
                    device,
                    dtype,
                    vram_limit_gb,
                    opt_mode,
                    disable_scaler,
                    local_steps,
                    grad_accum,
                    micro_batch,
                    seq_len,
                )?;

                let blob = encode_cgpt2(
                    &wrun.delta,
                    0,
                    0,
                    &spec_sha,
                    Cgpt2EncodeConfig::default(),
                )?;
                let decoded = decode_cgpt2(&blob)?.tensors;
                let cos_pkt_raw = global_cosine(&decoded, &wrun.delta)?;
                let (raw_norm, _, _) = delta_l2_and_rel(&wrun.delta, &wrun.delta);
                let raw_frozen_max = max_frozen_delta(&spec, &wrun.delta);
                let pkt_frozen_max = max_frozen_delta(&spec, &decoded);

                let pkt_path = out_path.with_extension("cgpt2");
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&pkt_path, &blob)?;
                let raw_path_str = if save_raw {
                    let rp = out_path.with_extension("rawf32");
                    write_raw_delta_bin(&rp, &wrun.delta)?;
                    Some(rp.to_string_lossy().into_owned())
                } else {
                    None
                };
                let w_label = label.unwrap_or_else(|| format!("{}_{}_{}", wrun.backend, wrun.dtype, wrun.opt_label));
                let bundle = CrossAuditBundle {
                    preset: preset.clone(),
                    spec_sha256: spec_sha,
                    seed,
                    start_weights_fnv64: chk,
                    total_key_count: w_full.len(),
                    local_steps,
                    grad_accum,
                    micro_batch,
                    seq_len,
                    worker_label: w_label,
                    worker_device: wrun.backend,
                    worker_dtype: wrun.dtype,
                    worker_vram_limit_gb: vram_limit_gb,
                    worker_optim_arg: optim,
                    worker_optim_mode: wrun.opt_label,
                    worker_scaler_before: wrun.scaler_before,
                    worker_scaler_after: wrun.scaler_after,
                    worker_ns_calls_delta: wrun.ns_delta,
                    worker_attempts: wrun.attempts,
                    worker_committed_updates: wrun.committed,
                    worker_skipped_overflows: wrun.skipped,
                    worker_consumed_tokens: wrun.consumed_tokens,
                    worker_first_loss: wrun.first_loss,
                    worker_last_loss: wrun.last_loss,
                    worker_raw_l2_norm: raw_norm,
                    worker_max_abs_frozen_delta_raw: raw_frozen_max,
                    worker_max_abs_frozen_delta_packet: pkt_frozen_max,
                    worker_layer1_frozen_exact_zero: raw_frozen_max == 0.0 && pkt_frozen_max == 0.0,
                    worker_cos_cgpt2_vs_raw: cos_pkt_raw,
                    cgpt2_packet_bytes: blob.len(),
                    cgpt2_packet_fnv64: fnv64_bytes(&blob),
                    cgpt2_packet_path: pkt_path.to_string_lossy().into_owned(),
                    raw_delta_path: raw_path_str,
                };
                std::fs::write(&out_path, serde_json::to_string_pretty(&bundle)?)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "experiment": "sprint2_track_b2_cross_backend_spot_audit",
                        "mode": "export",
                        "bundle_path": out_path.to_string_lossy(),
                        "bundle": bundle,
                        "total_wall_secs": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                    }))?
                );
            } else {
                bail!("cross-audit requires either --export-bundle <path> or --verify-bundle <path>");
            }
        }
    }
    Ok(())
}
