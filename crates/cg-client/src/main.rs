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
    web::spawn_web_dashboard,
};
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::BurnComputeEngine;
use cg_proto::{ModelSpec, MoeMode, unix_now_secs};
use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "crowdgpt-client",
    version,
    about = "CrowdGPT v2 All-in-One Pure-Rust Volunteer Client (CLI, Ratatui TUI, Web-UI, Gaming Pause, Ed25519 Updater)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Hardware + GEMM self-check on target GPU backend (CUDA / ROCm / Vulkan / Metal / CPU).
    Check {
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
    },
    /// Run a hardware calibration micro-benchmark to measure real `tok/s` for Equal-Wall-Clock scheduling.
    Bench {
        #[arg(long, default_value = "v17")]
        preset: String,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 8.0)]
        vram_limit_gb: f64,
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
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 8.0)]
        vram_limit_gb: f64,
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
    /// Admin/CI helper: sign a release manifest JSON with an Ed25519 secret seed.
    SignRelease {
        #[arg(long)]
        version: String,
        #[arg(long)]
        secret_seed_hex: String,
        #[arg(long)]
        binary: PathBuf,
        #[arg(long)]
        download_url: String,
        #[arg(long)]
        target: Option<String>,
        #[arg(long, default_value = "CrowdGPT v2 release")]
        notes: String,
        #[arg(long)]
        out: PathBuf,
    },
}

fn preset_spec(name: &str) -> Result<ModelSpec> {
    match name.to_ascii_lowercase().as_str() {
        "v17" => Ok(ModelSpec::crowd_v1_7()),
        "tiny" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "moe100m" => Ok(ModelSpec::moe_100m_smoke()),
        "2b" => Ok(ModelSpec::dense_2b_v2_candidate()),
        other => bail!("unknown preset '{other}'"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Check { device, dtype } => {
            let engine = BurnComputeEngine::new(
                ModelSpec::tiny_v1_7_oracle(),
                device,
                dtype,
                8 * 1024 * 1024 * 1024,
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
                    "capabilities": engine.capabilities(),
                }))?
            );
        }
        Command::Bench {
            preset,
            device,
            dtype,
            vram_limit_gb,
            batch,
            seq_len,
            duration_secs,
        } => {
            let spec = preset_spec(&preset)?;
            let mut worker = VolunteerWorker::new(
                "bench",
                "http://127.0.0.1:0",
                spec.clone(),
                device,
                dtype,
                (vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64,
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
            pause_on_proc,
        } => {
            let spec = preset_spec(&preset)?;
            let mut worker = VolunteerWorker::new(
                volunteer_id.clone(),
                coord.clone(),
                spec.clone(),
                device,
                dtype,
                (vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64,
                batch,
                seq_len,
                calibrated_tok_s,
                false,
            )?;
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
                vram_limit_gb,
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
            target,
            notes,
            out,
        } => {
            let bytes = std::fs::read(&binary)?;
            let sha = hex::encode(Sha256::digest(&bytes));
            let manifest = ReleaseManifest {
                version,
                published_at_unix: unix_now_secs(),
                release_notes: notes,
                artifacts: vec![ReleaseArtifact {
                    target: target.unwrap_or_else(|| current_target_triple().to_owned()),
                    download_url,
                    binary_sha256: sha,
                    size_bytes: bytes.len() as u64,
                }],
            };
            let (signed, pub_hex) = sign_release_manifest(manifest, &secret_seed_hex)?;
            std::fs::write(&out, serde_json::to_string_pretty(&signed)?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "signed",
                    "manifest_path": out,
                    "release_public_key_hex": pub_hex,
                }))?
            );
        }
    }
    Ok(())
}
