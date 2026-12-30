use anyhow::{Result, bail};
use cg_client::{
    VolunteerWorker,
    pause::ActivityPauseConfig,
    state::ClientControl,
    tui::run_tui_loop,
    updater::{
        ReleaseArtifact, ReleaseManifest, check_or_apply_update, current_target_triple,
        sign_release_manifest,
    },
    v17_coord::{V17AuthExpired, V17ClientConfig, V17CoordinatorClient},
    web::spawn_web_dashboard,
};
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::BurnComputeEngine;
use cg_proto::{ModelSpec, MoeMode, parse_cli_optim_profile, unix_now_secs};
use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "crowdgpt-client",
    version,
    about = "CrowdGPT v2 All-in-One Pure-Rust Volunteer Client (CLI, Ratatui TUI, Web-UI, Gaming Pause, Ed25519 Updater, v1.7 burn_backend Bridge)"
)]
struct Cli {
    /// Drop-in `crowdgpt-rs` / `rs_release.py` hardware self-check (`--check --device <dev>`).
    #[arg(long)]
    check: bool,
    /// Target device for top-level `--check` (`cuda[:N]|rocm[:N]|vulkan[:N]|metal|cpu|auto`).
    #[arg(long, default_value = "auto")]
    device: BackendChoice,
    /// Optional GPU device index override (equivalent to `--device <backend>:<N>`; or env `CROWDGPT_DEVICE_INDEX`).
    #[arg(long)]
    device_index: Option<usize>,
    #[command(subcommand)]
    cmd: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Hardware + GEMM self-check on target GPU backend (CUDA / ROCm / Vulkan / Metal / CPU).
    Check {
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long)]
        device_index: Option<usize>,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
    },
    /// Run a hardware calibration micro-benchmark to measure real `tok/s` for Equal-Wall-Clock scheduling.
    Bench {
        #[arg(long, default_value = "v17")]
        preset: String,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long)]
        device_index: Option<usize>,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long)]
        vram_limit_gb: Option<f64>,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 10.0)]
        duration_secs: f64,
    },
    /// Connect to `crowdgpt-coord` and contribute GPU compute (with live Ratatui TUI, embedded
    /// local Web Dashboard, and automatic Gaming/Activity Pause).
    Train {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        coord: String,
        #[arg(long, default_value = "volunteer-1")]
        volunteer_id: String,
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long)]
        device_index: Option<usize>,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long)]
        vram_limit_gb: Option<f64>,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 32)]
        seq_len: usize,
        #[arg(long, default_value_t = 500.0)]
        calibrated_tok_s: f64,
        /// Run automatic startup micro-benchmark to measure real hardware `tok/s` before joining.
        #[arg(long)]
        auto_calibrate: bool,
        /// Number of rounds to complete (`0` = run continuously until stopped via TUI/Web/Ctrl-C).
        #[arg(long, default_value_t = 1)]
        rounds: usize,
        /// Optional Top-K block sparsity ratio for slow home uplinks (e.g. 0.20).
        #[arg(long)]
        sparse_keep_ratio: Option<f32>,
        /// Disable interactive Ratatui TUI and emit structured JSON logs on stdout.
        #[arg(long)]
        headless: bool,
        /// Local address for the embedded Web Dashboard (`--no-web` disables it).
        #[arg(long, default_value = "127.0.0.1:7860")]
        web_listen: String,
        /// Disable the embedded local Web Dashboard server.
        #[arg(long)]
        no_web: bool,
        /// Disable automatic Gaming/Activity pause detection.
        #[arg(long)]
        no_gaming_pause: bool,
        /// Inner optimizer family (`adamw|muon|normuon`) or versioned profile ID; must match coordinator signed profile unless `--optim-profile auto` is set.
        #[arg(long, default_value = "adamw")]
        optim: String,
        /// Optional versioned inner optimizer profile (`auto`, `adamw_v1`, `muon_ns5_fresh_v1`, `normuon_ns5_fresh_v1`, `normuon_8bit_ns5_fresh_v1`).
        #[arg(long)]
        optim_profile: Option<String>,
        /// Maximum cumulative `CGPT2` INT4 diff hops before forcing a clean full checkpoint refresh.
        #[arg(long, default_value_t = 8)]
        max_cumulative_diff_hops: usize,
        /// Extra process names that should trigger auto-pause (may be repeated).
        #[arg(long = "pause-on-proc")]
        pause_on_proc: Vec<String>,
    },
    /// Drop-in `burn_backend.py` compatible runner (`run --server URL --no-tui --device DEV --layout LAYOUT [--v17] [--vram-gb X] [--rounds N] [--anon] [--state-dir DIR]`).
    /// Emits exact `[status]`, `[train] step S/T loss=L tps=TPS left=Xm`, and `[progress]` lines.
    Run {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        server: String,
        #[arg(long)]
        no_tui: bool,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        /// Optional GPU device index override (equivalent to `--device <backend>:<N>`; or env `CROWDGPT_DEVICE_INDEX`).
        #[arg(long)]
        device_index: Option<usize>,
        #[arg(long, default_value = "max")]
        layout: String,
        #[arg(long, default_value_t = 0)]
        rounds: usize,
        /// Optional VRAM budget cap in GiB (auto-detected from GPU hardware when omitted).
        #[arg(long)]
        vram_gb: Option<f64>,
        #[arg(long)]
        v17: bool,
        #[arg(long)]
        anon: bool,
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Offline local Crowd-v1.7 smoke/benchmark mode using local `model__*.safetensors` (+ optional engram blob).
        #[arg(long)]
        offline_v17_model: Option<PathBuf>,
        #[arg(long)]
        offline_v17_engram: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        offline_steps: usize,
        #[arg(long, default_value_t = 2)]
        batch: usize,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        /// Optional local Web Dashboard address for standalone `run --v17` (disabled by default under `--no-tui`).
        #[arg(long)]
        web_listen: Option<String>,
        /// Disable the embedded local Web Dashboard server.
        #[arg(long)]
        no_web: bool,
        /// Disable automatic Gaming/Activity pause detection.
        #[arg(long)]
        no_gaming_pause: bool,
        /// Extra process names that should trigger auto-pause (may be repeated).
        #[arg(long = "pause-on-proc")]
        pause_on_proc: Vec<String>,
    },
    /// Check for an Ed25519-signed binary update and optionally apply it atomically.
    Update {
        #[arg(long)]
        manifest_url: String,
        #[arg(long)]
        pubkey_hex: String,
        /// Actually download, SHA-256 verify, and atomically swap the current binary.
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        target: Option<String>,
    },
    /// Admin/CI helper: sign a release manifest JSON (single binary OR full multi-OS assets directory)
    /// with an Ed25519 secret seed.
    SignRelease {
        #[arg(long)]
        version: String,
        #[arg(long)]
        secret_seed_hex: String,
        /// Single binary to sign (use together with `--download-url`, or pass `--assets-dir` instead).
        #[arg(long)]
        binary: Option<PathBuf>,
        /// Download URL for `--binary`.
        #[arg(long)]
        download_url: Option<String>,
        /// Directory of `crowdgpt-client-<target>[.exe]` release binaries to bundle into one manifest.
        #[arg(long)]
        assets_dir: Option<PathBuf>,
        /// Base URL prefix for `--assets-dir` (each artifact URL becomes `<base_url>/<filename>`).
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        target: Option<String>,
        #[arg(long, default_value = "CrowdGPT v2 release")]
        notes: String,
        #[arg(long)]
        out: PathBuf,
    },
}

fn load_saved_auth_token(state_dir: &std::path::Path, server_url: &str) -> Option<String> {
    let raw = std::fs::read_to_string(state_dir.join("auth_token.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let saved_server = val.get("server")?.as_str()?.trim().trim_end_matches('/');
    let want_server = server_url.trim().trim_end_matches('/');
    if saved_server != want_server {
        return None;
    }
    let tok = val.get("token")?.as_str()?.trim();
    if tok.is_empty() {
        None
    } else {
        Some(tok.to_owned())
    }
}

fn resolve_device_choice(device: BackendChoice, device_index: Option<usize>) -> BackendChoice {
    let idx = device_index.or_else(|| {
        std::env::var("CROWDGPT_DEVICE_INDEX")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    match idx {
        Some(i) => device.with_index(i),
        None => device,
    }
}

fn preset_spec(name: &str) -> Result<ModelSpec> {
    match name.to_ascii_lowercase().as_str() {
        "v17" => Ok(ModelSpec::crowd_v1_7()),
        "v18-gated" => Ok(ModelSpec::crowd_v1_8_gated()),
        "v18-258" => Ok(ModelSpec::crowd_v1_8_258(false)),
        "v18-gated-258" => Ok(ModelSpec::crowd_v1_8_258(true)),
        "v18-win512" => Ok(ModelSpec::crowd_v1_8_win512(false)),
        "v18-gated-win512" => Ok(ModelSpec::crowd_v1_8_win512(true)),
        "tiny" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-option-a" | "tiny-moe-option-a" => Ok(ModelSpec::tiny_v2_option_a_oracle()),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "moe100m" | "moe-100m" => Ok(ModelSpec::moe_100m_smoke()),
        "moe-100m-option-a" => {
            let mut spec = ModelSpec::moe_100m_smoke();
            spec.name = "crowd-v2-moe-100m-option-a-smoke".into();
            if let Some(m) = spec.moe.as_mut() {
                m.anchor_freeze_policy = Some(cg_proto::AnchorFreezePolicy::FullAnchor);
                m.router_mode = cg_proto::MoeRouterMode::CosineSigmoid;
                m.init_mode = cg_proto::MoeInitMode::ZeroDown;
                m.target_sections = cg_proto::MoeTargetSections::CoreAndExit;
                m.per_loop_alpha = true;
                m.use_load_bias = true;
                m.max_gate_sum = Some(1.0);
            }
            Ok(spec)
        }
        "2b" => Ok(ModelSpec::dense_2b_v2_candidate()),
        "moe4b-option-a" => Ok(ModelSpec::moe_4b_a1b_option_a()),
        other => bail!("unknown preset '{other}'"),
    }
}

fn main() -> Result<()> {
    // Default CubeCL/wgpu command batching to 32 (optimal +5-15% throughput on Vulkan RADV/Windows
    // without overflowing command buffers) whenever the user or wrapper has not set it explicitly.
    if std::env::var_os("CUBECL_WGPU_MAX_TASKS").is_none() {
        // SAFETY: executed at process entry before spawning any background threads or tokio runtime.
        unsafe {
            std::env::set_var("CUBECL_WGPU_MAX_TASKS", "32");
        }
    }
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async_main())
}

async fn async_main() -> Result<()> {
    let cli = Cli::parse();
    if cli.check {
        let _ = cg_model_burn::init_persistent_kernel_cache(None);
        let check_device = resolve_device_choice(cli.device, cli.device_index);
        match BurnComputeEngine::new(
            ModelSpec::tiny_v1_7_oracle(),
            check_device,
            PrecisionMode::Auto,
            8 * 1024 * 1024 * 1024,
            1,
            32,
            1,
        )
        .and_then(|e| {
            e.self_check()?;
            Ok(e)
        }) {
            Ok(engine) => {
                let c = engine.capabilities();
                println!(
                    "[check] ok {} ({}, {:?})",
                    c.device_name, c.backend, c.active_precision
                );
                return Ok(());
            }
            Err(err) => {
                println!("[check] fail {err}");
                std::process::exit(1);
            }
        }
    }
    let Some(cmd) = cli.cmd else {
        bail!("no subcommand provided (pass --help, --check, check, bench, train, or run)");
    };
    match cmd {
        Command::Check {
            device,
            device_index,
            dtype,
        } => {
            let device = resolve_device_choice(device, device_index);
            let _ = cg_model_burn::init_persistent_kernel_cache(None);
            let detected_vram_bytes = cg_model_burn::detect_device_vram_bytes(device);
            let (resolved_vram_bytes, vram_auto) =
                cg_model_burn::resolve_vram_limit_bytes(device, None);
            let engine = BurnComputeEngine::new(
                ModelSpec::tiny_v1_7_oracle(),
                device,
                dtype,
                resolved_vram_bytes,
                1,
                32,
                1,
            )?;
            engine.self_check()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "target": current_target_triple(),
                    "detected_vram_gb": detected_vram_bytes.map(|b| ((b as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0),
                    "resolved_vram_budget_gb": ((resolved_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0,
                    "vram_auto_detected": vram_auto,
                    "capabilities": engine.capabilities(),
                }))?
            );
        }
        Command::Bench {
            preset,
            device,
            device_index,
            dtype,
            vram_limit_gb,
            batch,
            seq_len,
            duration_secs,
        } => {
            let device = resolve_device_choice(device, device_index);
            let _ = cg_model_burn::init_persistent_kernel_cache(None);
            let spec = preset_spec(&preset)?;
            let (vram_limit_bytes, _) =
                cg_model_burn::resolve_vram_limit_bytes(device, vram_limit_gb);
            let mut worker = VolunteerWorker::new(
                "bench",
                "http://127.0.0.1:0",
                spec.clone(),
                device,
                dtype,
                vram_limit_bytes,
                batch,
                seq_len,
                1.0,
                false,
            )?;
            let tok_s = worker.calibrate_tok_s(batch, seq_len, duration_secs)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "ok",
                    "preset": spec.name,
                    "calibrated_tok_s": (tok_s * 10.0).round() / 10.0,
                    "capabilities": worker.engine.capabilities(),
                    "budget_plan": worker.engine.budget_plan(),
                }))?
            );
        }
        Command::Train {
            coord,
            volunteer_id,
            preset,
            device,
            device_index,
            dtype,
            vram_limit_gb,
            batch,
            seq_len,
            calibrated_tok_s,
            auto_calibrate,
            rounds,
            sparse_keep_ratio,
            headless,
            web_listen,
            no_web,
            no_gaming_pause,
            optim,
            optim_profile,
            max_cumulative_diff_hops,
            pause_on_proc,
        } => {
            let device = resolve_device_choice(device, device_index);
            let _ = cg_model_burn::init_persistent_kernel_cache(None);
            let spec = preset_spec(&preset)?;
            let (vram_limit_bytes, _) =
                cg_model_burn::resolve_vram_limit_bytes(device, vram_limit_gb);
            let resolved_vram_gb = (vram_limit_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let mut worker = VolunteerWorker::new(
                volunteer_id.clone(),
                coord.clone(),
                spec.clone(),
                device,
                dtype,
                vram_limit_bytes,
                batch,
                seq_len,
                calibrated_tok_s,
                false,
            )?;
            worker.max_cumulative_diff_hops = max_cumulative_diff_hops.max(1);
            match optim_profile.as_deref().map(str::trim) {
                Some(raw) if raw.eq_ignore_ascii_case("auto") => {
                    worker.auto_adopt_ticket_optim_profile = true;
                }
                Some(raw) => {
                    let prof = parse_cli_optim_profile(raw)?;
                    worker.engine.apply_inner_optim_profile(&prof)?;
                }
                None => {
                    let prof = parse_cli_optim_profile(&optim)?;
                    if prof.id != cg_proto::PROFILE_ADAMW_V1.id {
                        worker.engine.apply_inner_optim_profile(&prof)?;
                    }
                }
            }
            worker.sparse_keep_ratio = sparse_keep_ratio;

            let pause_cfg = ActivityPauseConfig {
                enabled: !no_gaming_pause,
                ..Default::default()
            }
            .with_extra_processes(&pause_on_proc);
            worker.pause_cfg = pause_cfg;

            let caps = worker.engine.capabilities().clone();
            let use_tui = !headless && std::io::stdout().is_terminal();

            let web_url_initial = if no_web {
                None
            } else {
                Some(format!("http://{web_listen}"))
            };
            let ctrl = ClientControl::new(
                volunteer_id,
                coord,
                web_url_initial,
                spec.name.clone(),
                caps.backend.clone(),
                caps.device_name.clone(),
                format!("{:?}", caps.active_precision).to_ascii_lowercase(),
                resolved_vram_gb,
                calibrated_tok_s,
                rounds,
                !no_gaming_pause,
            );
            worker.control = Some(ctrl.clone());

            let web_handle = if !no_web {
                match spawn_web_dashboard(&web_listen, ctrl.clone()).await {
                    Ok((bound_url, h)) => {
                        ctrl.push_log(format!("Local Web Dashboard listening at {bound_url}"));
                        if !use_tui {
                            eprintln!("[client] local Web Dashboard listening at {bound_url}");
                        }
                        Some(h)
                    }
                    Err(e) => {
                        ctrl.push_log(format!("Web Dashboard disabled (bind failed: {e})"));
                        None
                    }
                }
            } else {
                None
            };

            let tui_thread = if use_tui {
                let c_tui = ctrl.clone();
                Some(std::thread::spawn(move || {
                    let _ = run_tui_loop(c_tui);
                }))
            } else {
                None
            };

            // Optional automatic hardware calibration on startup
            if auto_calibrate {
                let _ = worker.calibrate_tok_s(batch, seq_len, 5.0)?;
            }

            let mut completed = 0usize;
            while !ctrl.is_stopped() && (rounds == 0 || completed < rounds) {
                match worker.run_one_round(None).await {
                    Ok(rep) => {
                        completed += 1;
                        if !use_tui {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "round": completed,
                                    "submission_id": rep.submission_id,
                                    "base_step": rep.base_step,
                                    "local_steps": rep.local_steps,
                                    "used_checkpoint_diff": rep.used_checkpoint_diff,
                                    "downloaded_bytes": rep.downloaded_bytes,
                                    "uploaded_delta_bytes": rep.uploaded_delta_bytes,
                                    "mean_train_loss": rep.mean_train_loss,
                                    "observed_tok_s": (rep.observed_tok_s * 10.0).round() / 10.0,
                                    "wall_secs": (rep.wall_secs * 100.0).round() / 100.0,
                                }))?
                            );
                        }
                    }
                    Err(e) => {
                        if ctrl.is_stopped() {
                            break;
                        }
                        ctrl.push_log(format!("Round error: {e}"));
                        if !use_tui {
                            return Err(e);
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }
            }

            ctrl.request_stop();
            if let Some(h) = web_handle {
                h.abort();
            }
            if let Some(t) = tui_thread {
                let _ = t.join();
            }
        }
        Command::Run {
            server,
            no_tui,
            device,
            device_index,
            layout,
            rounds,
            vram_gb,
            v17,
            anon,
            state_dir,
            offline_v17_model,
            offline_v17_engram,
            offline_steps,
            batch,
            seq_len,
            web_listen,
            no_web,
            no_gaming_pause,
            pause_on_proc,
        } => {
            let device = resolve_device_choice(device, device_index);
            let resolved_state_dir =
                state_dir.unwrap_or_else(|| PathBuf::from("./crowdgpt-v17-state"));
            let _ = cg_model_burn::init_persistent_kernel_cache(Some(
                &resolved_state_dir.join("cubecl-cache"),
            ));
            let (vram_limit_bytes, vram_auto) =
                cg_model_burn::resolve_vram_limit_bytes(device, vram_gb);
            let resolved_vram_gb = (vram_limit_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let spec = if v17 || offline_v17_model.is_some() {
                ModelSpec::crowd_v1_7()
            } else {
                ModelSpec::tiny_v1_7_oracle()
            };

            // Offline Crowd-v1.7 local training/verification mode (emits exact burn_backend.py protocol!)
            if let Some(model_blob) = offline_v17_model {
                println!(
                    "VRAM budget: {resolved_vram_gb:.2} GiB ({})",
                    if vram_auto { "auto-detected" } else { "configured" }
                );
                println!("[status] preparing");
                let mut engine = BurnComputeEngine::from_v17_flat_blobs(
                    spec.clone(),
                    &model_blob,
                    offline_v17_engram.as_deref(),
                    device,
                    PrecisionMode::Auto,
                    vram_limit_bytes,
                    batch,
                    seq_len,
                )?;
                engine.self_check()?;
                let eff_b = engine.budget_plan().micro_batch;
                let caps = engine.capabilities().clone();
                println!(
                    "Loaded Crowd-v1.7 on {} ({}, {:?}, layout={layout}, batch={eff_b}, seq={seq_len})",
                    caps.device_name, caps.backend, caps.active_precision
                );
                println!("[status] training");
                let tokens: Vec<i64> = (0..eff_b * (seq_len + 1))
                    .map(|i| ((i * 7919 + 17) % spec.vocab_size) as i64)
                    .collect();
                let target_steps = offline_steps.max(1);
                let mut ema_tps = 0.0_f64;
                for s in 1..=target_steps {
                    let rep = engine.forward_backward_microbatch(&tokens, eff_b, seq_len)?;
                    let step_tps = (rep.tokens as f64) / (rep.total_ms / 1000.0).max(1e-6);
                    ema_tps = if ema_tps == 0.0 {
                        step_tps
                    } else {
                        0.7 * ema_tps + 0.3 * step_tps
                    };
                    let rem_steps = target_steps.saturating_sub(s);
                    let left_min = (rem_steps as f64) * (rep.total_ms / 60_000.0);
                    println!(
                        "[train] step {s}/{target_steps} loss={:.4} tps={} left={:.2}m",
                        rep.total_loss,
                        step_tps.round() as u64,
                        left_min
                    );
                    if s % 4 == 0 || s == target_steps {
                        let opt = engine.optimizer_step(1.0 / ((s.min(4)) as f32))?;
                        println!(
                            "Optimizer step {}: grad_norm={:.4} opt_ms={:.1} pack_ms={:.1} overflow={}",
                            opt.step, opt.grad_norm, opt.host_optim_ms, opt.weight_sync_ms, opt.skipped_overflow
                        );
                    }
                }
                println!("[status] idle");
                println!("Round complete. Next round in 0s...");
                return Ok(());
            }

            // Live CrowdGPT v1.7 coordinator mode (`--v17`): exact `/fl/round_status`, `/fl/task`,
            // HF content-addressed blob cache, Range-GET shards, SPK3/SPK2 + Engram Q4/BF16,
            // direct & chunked `/fl/submit`, round-rollover abort, and `burn_backend.py` log lines.
            if v17 {
                println!(
                    "VRAM budget: {resolved_vram_gb:.2} GiB ({})",
                    if vram_auto { "auto-detected" } else { "configured" }
                );
                let token = if anon {
                    None
                } else {
                    std::env::var("CROWDGPT_TOKEN")
                        .ok()
                        .filter(|s| !s.is_empty())
                        .or_else(|| load_saved_auth_token(&resolved_state_dir, &server))
                };

                let stop_flag = Arc::new(AtomicBool::new(false));
                let stop_for_sig = stop_flag.clone();

                // When launched by `burn_backend.py` with `--no-tui`, keep the embedded Web Dashboard
                // off by default unless the user explicitly passed `--web-listen`; standalone runs
                // enable it unless `--no-web` is set.
                let effective_web_addr = if no_web {
                    None
                } else if let Some(addr) = web_listen {
                    Some(addr)
                } else if !no_tui {
                    Some("127.0.0.1:7860".to_owned())
                } else {
                    None
                };

                let (control, web_handle) = if let Some(addr) = effective_web_addr {
                    let ctrl = ClientControl::new(
                        if anon { "anon".into() } else { "v17-rust".into() },
                        server.clone(),
                        Some(format!("http://{addr}")),
                        spec.name.clone(),
                        format!("{device:?}").to_ascii_lowercase(),
                        format!("{device:?}"),
                        "auto".into(),
                        resolved_vram_gb,
                        0.0,
                        rounds,
                        !no_gaming_pause,
                    );
                    let handle = match spawn_web_dashboard(&addr, ctrl.clone()).await {
                        Ok((bound_url, h)) => {
                            ctrl.push_log(format!("Local Web Dashboard listening at {bound_url}"));
                            eprintln!("[client] local Web Dashboard listening at {bound_url}");
                            Some(h)
                        }
                        Err(e) => {
                            ctrl.push_log(format!("Web Dashboard disabled (bind failed: {e})"));
                            None
                        }
                    };
                    (Some(ctrl), handle)
                } else {
                    (None, None)
                };

                let ctrl_for_sig = control.clone();
                let sig_task = tokio::spawn(async move {
                    if tokio::signal::ctrl_c().await.is_ok() {
                        stop_for_sig.store(true, Ordering::Relaxed);
                        if let Some(c) = ctrl_for_sig {
                            c.request_stop();
                        }
                    }
                });

                // Avoid fighting Python wrapper's own activity pause when `--no-tui` is used
                // unless user explicitly added `--pause-on-proc`.
                let pause_enabled = !no_gaming_pause && (!no_tui || !pause_on_proc.is_empty());
                let pause_cfg = ActivityPauseConfig {
                    enabled: pause_enabled,
                    ..Default::default()
                }
                .with_extra_processes(&pause_on_proc);

                let mut client = V17CoordinatorClient::new(V17ClientConfig {
                    server_url: server,
                    device,
                    layout,
                    vram_limit_bytes,
                    max_rounds: rounds,
                    token,
                    anon,
                    state_dir: resolved_state_dir,
                    requested_batch: batch,
                    default_seq_len: seq_len,
                    spec,
                    heartbeat_interval: Duration::from_secs(15),
                    pause_cfg,
                    stop_flag: Some(stop_flag),
                    control,
                })?;
                let res = client.run_loop().await;
                sig_task.abort();
                if let Some(h) = web_handle {
                    h.abort();
                }
                if let Err(ref err) = res {
                    if err.downcast_ref::<V17AuthExpired>().is_some() {
                        eprintln!("[auth] {err}");
                        std::process::exit(2);
                    }
                }
                return res;
            }

            // Live v2 coordinator mode: connect via VolunteerWorker emitting burn_backend.py status lines
            let volunteer_id = if anon {
                format!("anon-{}", unix_now_secs() % 1_000_000)
            } else {
                std::env::var("CROWDGPT_VOLUNTEER_ID")
                    .unwrap_or_else(|_| format!("rust-{}", unix_now_secs() % 1_000_000))
            };
            println!("[status] waiting");
            let mut worker = VolunteerWorker::new(
                volunteer_id,
                server,
                spec,
                device,
                PrecisionMode::Auto,
                vram_limit_bytes,
                batch,
                seq_len,
                4000.0,
                false,
            )?;
            let mut completed = 0usize;
            loop {
                if rounds > 0 && completed >= rounds {
                    break;
                }
                completed += 1;
                println!("Round {completed}");
                println!("[status] downloading");
                match worker.run_one_round(None).await {
                    Ok(rep) => {
                        println!(
                            "[train] step {}/{} loss={:.4} tps={} left=0.00m",
                            rep.local_steps,
                            rep.local_steps,
                            rep.mean_train_loss,
                            rep.observed_tok_s.round() as u64
                        );
                        println!("[status] uploading");
                        println!("Submitted successfully!");
                        println!("[status] waiting");
                        println!("Round complete. Next round in 2s...");
                    }
                    Err(e) => {
                        println!("Round failed (1 in a row). Retrying in 5s... ({e})");
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            }
            println!("[status] idle");
        }
        Command::Update {
            manifest_url,
            pubkey_hex,
            apply,
            target,
        } => {
            let rep =
                check_or_apply_update(&manifest_url, &pubkey_hex, apply, target.as_deref()).await?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Command::SignRelease {
            version,
            secret_seed_hex,
            binary,
            download_url,
            assets_dir,
            base_url,
            target,
            notes,
            out,
        } => {
            let mut artifacts = Vec::new();
            if let Some(dir) = assets_dir {
                let base = base_url
                    .as_deref()
                    .map(|s| s.trim_end_matches('/'))
                    .ok_or_else(|| anyhow::anyhow!("--base-url is required with --assets-dir"))?;
                let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_file())
                    .collect();
                entries.sort();
                for path in entries {
                    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if !fname.starts_with("crowdgpt-client-") || fname.ends_with(".sha256") {
                        continue;
                    }
                    let tgt = fname
                        .trim_start_matches("crowdgpt-client-")
                        .trim_end_matches(".exe")
                        .to_owned();
                    let bytes = std::fs::read(&path)?;
                    let sha = hex::encode(Sha256::digest(&bytes));
                    artifacts.push(ReleaseArtifact {
                        target: tgt,
                        download_url: format!("{base}/{fname}"),
                        binary_sha256: sha,
                        size_bytes: bytes.len() as u64,
                    });
                }
                if artifacts.is_empty() {
                    bail!("no crowdgpt-client-* binaries found in '{}'", dir.display());
                }
            } else {
                let bin_path = binary.ok_or_else(|| {
                    anyhow::anyhow!("pass either --binary + --download-url or --assets-dir + --base-url")
                })?;
                let dl_url = download_url.ok_or_else(|| {
                    anyhow::anyhow!("--download-url is required with --binary")
                })?;
                let bytes = std::fs::read(&bin_path)?;
                let sha = hex::encode(Sha256::digest(&bytes));
                artifacts.push(ReleaseArtifact {
                    target: target.unwrap_or_else(|| current_target_triple().to_owned()),
                    download_url: dl_url,
                    binary_sha256: sha,
                    size_bytes: bytes.len() as u64,
                });
            }
            let manifest = ReleaseManifest {
                version,
                published_at_unix: unix_now_secs(),
                release_notes: notes,
                artifacts,
            };
            let (signed, pub_hex) = sign_release_manifest(manifest, &secret_seed_hex)?;
            std::fs::write(&out, serde_json::to_string_pretty(&signed)?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "signed",
                    "manifest_path": out,
                    "artifact_count": signed.manifest.artifacts.len(),
                    "release_public_key_hex": pub_hex,
                }))?
            );
        }
    }
    Ok(())
}
