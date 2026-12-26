use anyhow::{Context, Result, bail};
use cg_codec::{Cgpt2EncodeConfig, decode_cgpt2, encode_cgpt2};
use cg_engine::{BackendChoice, ComputeEngine, GradScaler, PrecisionMode, VramBudgetPlanner};
use cg_model_burn::{BurnComputeEngine, SaveDType, weights::init_deterministic};
use cg_proto::{ModelSpec, MoeMode};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "cg-bench", about = "CrowdGPT v2 Gate-0 Pure-Rust Burn/CubeCL Benchmark & Parity Tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List physical GPUs visible to Burn/CubeCL.
    Devices,
    /// Run a quick GPU compute + GEMM self-check.
    Check {
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
    },
    /// Verify exact mathematical parity against a PyTorch golden fixture JSON.
    Parity {
        #[arg(long)]
        fixture: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: BackendChoice,
        #[arg(long, default_value = "f32")]
        dtype: PrecisionMode,
        /// Optional number of checkpointed initial stages (0 = zero checkpointing, default = all).
        #[arg(long)]
        ckpt_stages: Option<usize>,
    },
    /// Run Gate-0 throughput & peak VRAM benchmark.
    Bench {
        #[arg(long, default_value = "v17")]
        preset: String,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        warmup: usize,
        #[arg(long, default_value_t = 4)]
        steps: usize,
        #[arg(long, default_value_t = 8.0)]
        vram_limit_gb: f64,
        /// Optional DRM card sysfs path (e.g. /sys/class/drm/card1/device/mem_info_vram_used)
        /// for hardware-level peak VRAM sampling across both ROCm and Vulkan.
        #[arg(long)]
        vram_sysfs: Option<PathBuf>,
        /// Run one HostAdamW optimizer step after timed micro-steps to measure host sync cost.
        #[arg(long)]
        include_optim: bool,
        /// Disable Gated DeltaNet (replace core blocks with full GQA) to isolate DeltaNet cost.
        #[arg(long)]
        no_deltanet: bool,
        /// Override chunked cross-entropy chunk size in tokens.
        #[arg(long)]
        ce_chunk: Option<usize>,
        /// Number of initial stages to activation-checkpoint (0 = zero checkpointing, omit = full).
        #[arg(long)]
        ckpt_stages: Option<usize>,
        /// Override tiled causal attention chunk size (e.g. 256, 512, 1024).
        #[arg(long)]
        attn_tile: Option<usize>,
        /// Disable dynamic FP16 GradScaler (for ablation).
        #[arg(long)]
        disable_scaler: bool,
        /// Override host-gradient streaming flush threshold in MiB (e.g. 1 = per-stage, 128, 384).
        #[arg(long)]
        stream_flush_mb: Option<usize>,
    },
    /// Import a HuggingFace safetensors checkpoint or Crowd-v1.7 flat blobs, optionally run
    /// a forward+backward verification step on GPU, export standard HF safetensors, and verify reload.
    Checkpoint {
        #[arg(long, default_value = "v17")]
        preset: String,
        /// Path to standard HF safetensors file or checkpoint directory.
        #[arg(long)]
        import_hf: Option<PathBuf>,
        /// Path to Crowd-v1.7 flat-packed model blob (`model__*.safetensors`).
        #[arg(long)]
        import_v17_model: Option<PathBuf>,
        /// Optional path to Crowd-v1.7 engram blob (`engram__*.safetensors`).
        #[arg(long)]
        import_v17_engram: Option<PathBuf>,
        /// Directory to write standard HuggingFace `config.json` + `model.safetensors`.
        #[arg(long)]
        export_hf: Option<PathBuf>,
        /// Export dtype: f32, bf16, or f16.
        #[arg(long, default_value = "bf16")]
        export_dtype: String,
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "auto")]
        dtype: PrecisionMode,
        #[arg(long, default_value_t = 12.0)]
        vram_limit_gb: f64,
        /// Also execute one forward+backward step before & after HF export to verify numerical identity.
        #[arg(long)]
        verify_step: bool,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
    },
    /// Benchmark `CGPT2` INT4+Zstd (and optional Top-K sparse) encode/decode speed, compression
    /// ratio, and cosine fidelity on full-scale model weights (e.g. 661M Crowd-v1.7).
    CodecBench {
        #[arg(long, default_value = "v17")]
        preset: String,
        #[arg(long, default_value_t = 1)]
        zstd_level: i32,
        #[arg(long)]
        sparse_keep_ratio: Option<f32>,
    },
}

#[derive(Deserialize)]
struct GoldenFixture {
    batch: usize,
    seq_len: usize,
    tokens: Vec<i64>,
    loss: f64,
    parameters: BTreeMap<String, Vec<f32>>,
    gradients: BTreeMap<String, Vec<f32>>,
}

fn preset_spec(name: &str) -> Result<ModelSpec> {
    match name.to_ascii_lowercase().as_str() {
        "v17" | "crowd-v1.7" => Ok(ModelSpec::crowd_v1_7()),
        "tiny" | "oracle" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "2b" | "dense2b" => Ok(ModelSpec::dense_2b_v2_candidate()),
        "moe4b" => Ok(ModelSpec::moe_4b_a1b_coarse()),
        other => bail!(
            "unknown preset '{other}'; expected v17, tiny, tiny-moe-delta, tiny-moe-sparse, 2b, or moe4b"
        ),
    }
}

fn parse_save_dtype(s: &str) -> Result<SaveDType> {
    match s.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(SaveDType::F32),
        "bf16" => Ok(SaveDType::Bf16),
        "f16" | "fp16" => Ok(SaveDType::F16),
        other => bail!("unknown export dtype '{other}'; expected f32, bf16, or f16"),
    }
}

fn read_u64_sysfs(path: &PathBuf) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn spawn_vram_monitor(path: Option<PathBuf>) -> (Arc<AtomicBool>, Arc<AtomicU64>, Option<u64>) {
    let stop = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(0));
    let baseline = path.as_ref().and_then(read_u64_sysfs);
    if let Some(base) = baseline {
        peak.store(base, Ordering::Relaxed);
    }
    if let Some(p) = path {
        let stop_c = stop.clone();
        let peak_c = peak.clone();
        std::thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                if let Some(val) = read_u64_sysfs(&p) {
                    peak_c.fetch_max(val, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
    }
    (stop, peak, baseline)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &b) in got.iter().zip(want.iter()) {
        let d = f64::from(a) - f64::from(b);
        err_sq += d * d;
        ref_sq += f64::from(b) * f64::from(b);
    }
    err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Devices => {
            println!(
                "{}",
                serde_json::to_string_pretty(&cg_model_burn::backend::list_physical_devices())?
            );
        }
        Command::Check { device, dtype } => {
            let spec = ModelSpec::tiny_v1_7_oracle();
            let engine = BurnComputeEngine::new(
                spec,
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
                serde_json::to_string_pretty(&json!({
                    "status": "ok",
                    "capabilities": engine.capabilities(),
                }))?
            );
        }
        Command::Parity {
            fixture,
            device,
            dtype,
            ckpt_stages,
        } => {
            let text = fs::read_to_string(&fixture)
                .with_context(|| format!("reading fixture {}", fixture.display()))?;
            let mut fx: GoldenFixture = serde_json::from_str(&text)?;
            let spec = ModelSpec::tiny_v1_7_oracle();
            let engram_w = fx.parameters.remove("engram.table.weight");

            let (dev, caps) = cg_model_burn::open_device(device, dtype, Some(8 * 1024 * 1024 * 1024))?;
            let budget = VramBudgetPlanner::plan(
                &spec,
                8 * 1024 * 1024 * 1024,
                caps.active_precision,
                fx.batch,
                fx.seq_len,
            );
            let mut engine = BurnComputeEngine::from_weights(
                spec,
                dev,
                caps,
                budget,
                fx.parameters,
                engram_w,
            )?;
            if let Some(cs) = ckpt_stages {
                engine.set_ckpt_stages(cs);
            }
            let report = engine.forward_backward_microbatch(&fx.tokens, fx.batch, fx.seq_len)?;
            let grads = engine.download_gpu_grads_f32();

            let loss_diff = (f64::from(report.total_loss) - fx.loss).abs();
            let mut worst_name = String::new();
            let mut worst_rel = 0.0_f64;
            let mut global_err_sq = 0.0_f64;
            let mut global_ref_sq = 0.0_f64;
            let mut checked = 0usize;

            for (name, want) in &fx.gradients {
                let got = grads
                    .get(name)
                    .with_context(|| format!("missing gradient for '{name}'"))?;
                if got.len() != want.len() {
                    bail!("grad shape mismatch for '{name}': {} vs {}", got.len(), want.len());
                }
                let r = rel_l2(got, want);
                if r > worst_rel {
                    worst_rel = r;
                    worst_name = name.clone();
                }
                for (&a, &b) in got.iter().zip(want.iter()) {
                    let d = f64::from(a) - f64::from(b);
                    global_err_sq += d * d;
                    global_ref_sq += f64::from(b) * f64::from(b);
                }
                checked += 1;
            }
            let all_grad_rel = global_err_sq.sqrt() / global_ref_sq.sqrt().max(1e-12);
            let tol = if dtype == PrecisionMode::F32 { 5e-4 } else { 5e-2 };
            let pass = loss_diff < tol && all_grad_rel < tol;

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "status": if pass { "PASS" } else { "FAIL" },
                    "capabilities": engine.capabilities(),
                    "burn_loss": report.total_loss,
                    "pytorch_loss": fx.loss,
                    "loss_abs_diff": loss_diff,
                    "all_grad_rel_l2": all_grad_rel,
                    "worst_tensor": worst_name,
                    "worst_rel_l2": worst_rel,
                    "checked_tensors": checked,
                }))?
            );
            if !pass {
                bail!("parity check failed: loss_diff={loss_diff:.6}, all_grad_rel={all_grad_rel:.6}");
            }
        }
        Command::Bench {
            preset,
            device,
            dtype,
            batch,
            seq_len,
            warmup,
            steps,
            vram_limit_gb,
            vram_sysfs,
            include_optim,
            no_deltanet,
            ce_chunk,
            ckpt_stages,
            attn_tile,
            disable_scaler,
            stream_flush_mb,
        } => {
            let mut spec = preset_spec(&preset)?;
            if no_deltanet {
                spec.use_deltanet = false;
                spec.name = format!("{}-pure-gqa", spec.name);
            }
            if let Some(c) = ce_chunk {
                spec.chunked_ce_tokens = c;
            }
            let vram_limit_bytes = (vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64;
            let (stop_mon, peak_vram, base_vram) = spawn_vram_monitor(vram_sysfs.clone());

            let t_init = Instant::now();
            eprintln!("[gate0] initializing {} on {:?} ({:?})...", spec.name, device, dtype);
            let mut engine = BurnComputeEngine::new(
                spec.clone(),
                device,
                dtype,
                vram_limit_bytes,
                batch,
                seq_len,
                42,
            )?;
            if disable_scaler {
                engine.set_grad_scaler(GradScaler::disabled());
            }
            if let Some(cs) = ckpt_stages {
                engine.set_ckpt_stages(cs);
            }
            if let Some(at) = attn_tile {
                engine.set_attn_tile(at);
            }
            if let Some(mb) = stream_flush_mb {
                engine.set_stream_flush_threshold_bytes(mb * 1024 * 1024);
            }
            let log_vram = |phase: &str| {
                if let Some(cur) = vram_sysfs.as_ref().and_then(read_u64_sysfs) {
                    let pk = peak_vram.load(Ordering::Relaxed);
                    eprintln!(
                        "[vram:{phase}] cur={:.1} MiB peak={:.1} MiB",
                        cur as f64 / (1024.0 * 1024.0),
                        pk as f64 / (1024.0 * 1024.0),
                    );
                }
            };
            log_vram("after_init");
            eprintln!("[gate0] init done in {:.1} ms; running self_check...", t_init.elapsed().as_secs_f64() * 1000.0);
            engine.self_check()?;
            let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
            eprintln!("[gate0] self_check ok (total init {:.1} ms); budget={:?}", init_ms, engine.budget_plan());

            let eff_batch = engine.budget_plan().micro_batch;
            let n_tok_row = seq_len + 1;
            let tokens: Vec<i64> = (0..eff_batch * n_tok_row)
                .map(|i| ((i * 7919 + 17) % spec.vocab_size) as i64)
                .collect();

            engine.zero_grads();
            for w in 0..warmup {
                eprintln!("[gate0] warmup {w} start (batch={eff_batch}, seq_len={seq_len})...");
                let rep = engine.forward_backward_microbatch(&tokens, eff_batch, seq_len)?;
                eprintln!(
                    "[gate0] warmup {w} done: total={:.1}ms fwd={:.1}ms bwd={:.1}ms loss={:.4}",
                    rep.total_ms, rep.forward_ms, rep.backward_ms, rep.total_loss
                );
            }
            log_vram("after_warmup");

            // Reset peak sampler right after warmup (keep post-init peak as well)
            let post_warmup_peak = peak_vram.load(Ordering::Relaxed);
            if let Some(cur) = vram_sysfs.as_ref().and_then(read_u64_sysfs) {
                peak_vram.store(cur, Ordering::Relaxed);
            }

            engine.zero_grads();
            let t0 = Instant::now();
            let mut sum_fwd = 0.0;
            let mut sum_bwd = 0.0;
            let mut last_loss = 0.0_f32;
            let mut last_aux = 0.0_f32;
            for s in 0..steps {
                let rep = engine.forward_backward_microbatch(&tokens, eff_batch, seq_len)?;
                eprintln!(
                    "[gate0] step {s}/{steps}: total={:.1}ms fwd={:.1}ms bwd={:.1}ms tok/s={:.1} loss={:.4} aux={:.5} scale={:.1}",
                    rep.total_ms,
                    rep.forward_ms,
                    rep.backward_ms,
                    (rep.tokens as f64) / (rep.total_ms / 1000.0),
                    rep.total_loss,
                    rep.aux_loss,
                    engine.grad_scaler().scale(),
                );
                sum_fwd += rep.forward_ms;
                sum_bwd += rep.backward_ms;
                last_loss = rep.total_loss;
                last_aux = rep.aux_loss;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            log_vram("after_steps");

            let optim_report = if include_optim {
                Some(engine.optimizer_step(1.0 / (steps as f32))?)
            } else {
                None
            };
            log_vram("after_optim");

            stop_mon.store(true, Ordering::Relaxed);
            let peak_bytes = peak_vram.load(Ordering::Relaxed).max(post_warmup_peak);
            let delta_vram_mib = base_vram.map(|b| peak_bytes.saturating_sub(b) as f64 / (1024.0 * 1024.0));
            let abs_vram_mib = if peak_bytes > 0 {
                Some(peak_bytes as f64 / (1024.0 * 1024.0))
            } else {
                None
            };

            let total_tokens = eff_batch * seq_len * steps;
            let tok_s = total_tokens as f64 / elapsed;
            let ms_per_step = (elapsed / steps as f64) * 1000.0;

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "engine": "cg-model-burn-v2",
                    "preset": spec.name,
                    "core_params": spec.core_param_count(),
                    "engram_params": spec.engram_table_param_count(),
                    "capabilities": engine.capabilities(),
                    "budget_plan": engine.budget_plan(),
                    "init_ms": (init_ms * 10.0).round() / 10.0,
                    "batch": eff_batch,
                    "seq_len": seq_len,
                    "steps": steps,
                    "ms_per_step": (ms_per_step * 100.0).round() / 100.0,
                    "avg_forward_ms": ((sum_fwd / steps as f64) * 100.0).round() / 100.0,
                    "avg_backward_ms": ((sum_bwd / steps as f64) * 100.0).round() / 100.0,
                    "tok_s": (tok_s * 10.0).round() / 10.0,
                    "peak_vram_abs_mib": abs_vram_mib.map(|v| (v * 10.0).round() / 10.0),
                    "peak_vram_delta_mib": delta_vram_mib.map(|v| (v * 10.0).round() / 10.0),
                    "last_loss": last_loss,
                    "last_aux_loss": last_aux,
                    "grad_scaler_enabled": engine.grad_scaler().is_enabled(),
                    "grad_scale": engine.grad_scaler().scale(),
                    "optimizer_step": optim_report,
                }))?
            );
        }
        Command::Checkpoint {
            preset,
            import_hf,
            import_v17_model,
            import_v17_engram,
            export_hf,
            export_dtype,
            device,
            dtype,
            vram_limit_gb,
            verify_step,
            batch,
            seq_len,
        } => {
            let spec = preset_spec(&preset)?;
            let vram_limit_bytes = (vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64;
            let save_dt = parse_save_dtype(&export_dtype)?;

            let t_load = Instant::now();
            let mut engine = if let Some(v17_m) = &import_v17_model {
                BurnComputeEngine::from_v17_flat_blobs(
                    spec.clone(),
                    v17_m,
                    import_v17_engram.as_deref(),
                    device,
                    dtype,
                    vram_limit_bytes,
                    batch,
                    seq_len,
                )?
            } else if let Some(hf_p) = &import_hf {
                BurnComputeEngine::from_hf_checkpoint(
                    spec.clone(),
                    hf_p,
                    device,
                    dtype,
                    vram_limit_bytes,
                    batch,
                    seq_len,
                )?
            } else {
                BurnComputeEngine::new(
                    spec.clone(),
                    device,
                    dtype,
                    vram_limit_bytes,
                    batch,
                    seq_len,
                    42,
                )?
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let tokens: Vec<i64> = (0..batch * (seq_len + 1))
                .map(|i| ((i * 7919 + 17) % spec.vocab_size) as i64)
                .collect();

            let pre_step = if verify_step {
                let rep = engine.forward_backward_microbatch(&tokens, batch, seq_len)?;
                engine.zero_grads();
                Some(rep)
            } else {
                None
            };

            let mut export_ms = None;
            let mut reload_ms = None;
            let mut reload_loss_diff = None;
            if let Some(out_dir) = &export_hf {
                let t_exp = Instant::now();
                engine.save_hf_checkpoint(out_dir, save_dt, true)?;
                export_ms = Some(t_exp.elapsed().as_secs_f64() * 1000.0);

                if verify_step {
                    let t_rel = Instant::now();
                    let mut reloaded = BurnComputeEngine::from_hf_checkpoint(
                        spec.clone(),
                        out_dir,
                        device,
                        dtype,
                        vram_limit_bytes,
                        batch,
                        seq_len,
                    )?;
                    reload_ms = Some(t_rel.elapsed().as_secs_f64() * 1000.0);
                    let post_rep = reloaded.forward_backward_microbatch(&tokens, batch, seq_len)?;
                    if let Some(pre) = &pre_step {
                        reload_loss_diff = Some((f64::from(pre.total_loss) - f64::from(post_rep.total_loss)).abs());
                    }
                }
            }

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "status": "ok",
                    "preset": spec.name,
                    "core_params": spec.core_param_count(),
                    "engram_params": spec.engram_table_param_count(),
                    "load_ms": (load_ms * 10.0).round() / 10.0,
                    "export_ms": export_ms.map(|v| (v * 10.0).round() / 10.0),
                    "reload_ms": reload_ms.map(|v| (v * 10.0).round() / 10.0),
                    "pre_step": pre_step,
                    "reload_loss_abs_diff": reload_loss_diff,
                    "capabilities": engine.capabilities(),
                }))?
            );
        }
        Command::CodecBench {
            preset,
            zstd_level,
            sparse_keep_ratio,
        } => {
            let spec = preset_spec(&preset)?;
            let spec_hash = spec.spec_sha256();
            let t_gen = Instant::now();
            let (mut core, _) = init_deterministic(&spec, 42);
            // Scale into realistic DiLoCo pseudo-gradient magnitude (~1e-4)
            core.par_iter_mut().for_each(|(_, v)| {
                for x in v.iter_mut() {
                    *x *= 0.01;
                }
            });
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
            let total_params: usize = core.values().map(|v| v.len()).sum();
            let raw_fp32_bytes = total_params * 4;
            let raw_bf16_bytes = total_params * 2;

            let cfg = Cgpt2EncodeConfig {
                zstd_level,
                sparse_keep_ratio,
                is_checkpoint_diff: false,
            };
            let t_enc = Instant::now();
            let blob = encode_cgpt2(&core, 10, 10, &spec_hash, cfg)?;
            let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

            let t_dec = Instant::now();
            let decoded = decode_cgpt2(&blob)?;
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            // Compute exact global cosine similarity across all tensors in parallel
            let keys: Vec<&String> = core.keys().collect();
            let (dot, na, nb) = keys
                .par_iter()
                .map(|&k| {
                    let a = &core[k];
                    let b = &decoded.tensors[k];
                    let mut d = 0.0_f64;
                    let mut sa = 0.0_f64;
                    let mut sb = 0.0_f64;
                    for (&x, &y) in a.iter().zip(b.iter()) {
                        let fx = f64::from(x);
                        let fy = f64::from(y);
                        d += fx * fy;
                        sa += fx * fx;
                        sb += fy * fy;
                    }
                    (d, sa, sb)
                })
                .reduce(|| (0.0, 0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
            let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-12);

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "preset": spec.name,
                    "params": total_params,
                    "zstd_level": zstd_level,
                    "sparse_keep_ratio": sparse_keep_ratio,
                    "init_ms": (gen_ms * 10.0).round() / 10.0,
                    "encode_ms": (encode_ms * 10.0).round() / 10.0,
                    "decode_ms": (decode_ms * 10.0).round() / 10.0,
                    "cgpt2_bytes": blob.len(),
                    "cgpt2_mib": ((blob.len() as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
                    "ratio_vs_bf16": ((raw_bf16_bytes as f64 / blob.len() as f64) * 100.0).round() / 100.0,
                    "ratio_vs_fp32": ((raw_fp32_bytes as f64 / blob.len() as f64) * 100.0).round() / 100.0,
                    "global_cosine": (cosine * 1_000_000.0).round() / 1_000_000.0,
                }))?
            );
        }
    }
    Ok(())
}
