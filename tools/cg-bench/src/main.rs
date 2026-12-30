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
    /// Run per-op large-shape (v1.7) determinism & accuracy diagnostics against CPU.
    Diag {
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
        #[arg(long, default_value = "bf16")]
        dtype: PrecisionMode,
    },
    /// Verify Astra `idea_012` mixed-BF16/FP32-dest NS5 precision & `#007` fused v1.8 GQA gate kernels on real GPU.
    DiagV18 {
        #[arg(long, default_value = "auto")]
        device: BackendChoice,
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
        #[arg(long)]
        vram_limit_gb: Option<f64>,
        /// Optional DRM card sysfs path (e.g. /sys/class/drm/card1/device/mem_info_vram_used)
        /// for hardware-level peak VRAM sampling across both ROCm and Vulkan.
        #[arg(long)]
        vram_sysfs: Option<PathBuf>,
        /// Run optimizer steps after timed micro-steps to measure cold & steady-state warm AdamW cost
        /// and report amortized end-to-end tok/s across `--accum` micro-steps.
        #[arg(long)]
        include_optim: bool,
        /// Gradient accumulation window used when computing amortized end-to-end tok/s (default: 8).
        #[arg(long, default_value_t = 8)]
        accum: usize,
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
        /// Print top-15 parameter gradient norms (and non-finite counts) before optimizer_step.
        #[arg(long)]
        grad_report: bool,
        /// Optimizer family (`adamw`, `muon`, `normuon`).
        #[arg(long, default_value = "adamw")]
        optim: String,
        /// Optional repeated full training cycles (`accum` micro-steps + `optimizer_step`) after
        /// warmup to measure TRUE unamortized wall-clock tok/s (0 = skip, default).
        #[arg(long, default_value_t = 0)]
        optim_cycles: usize,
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
    /// Benchmark CrowdGPT v1.7 wire-compatible `SPK3` + `SPK2` (FP32 controls + 1/16 2-bit Lloyd)
    /// encode/decode speed on all 661,049,233 Crowd-v1.7 parameters, optionally writing the blob
    /// to `--out` for bit-exact cross-verification with live Python `spk3.py`/`spk2.py`.
    Spk3Bench {
        #[arg(long, default_value_t = 0.0625)]
        frac: f32,
        #[arg(long)]
        out: Option<PathBuf>,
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
        "v18-gated" => Ok(ModelSpec::crowd_v1_8_gated()),
        "v18-258" => Ok(ModelSpec::crowd_v1_8_258(false)),
        "v18-gated-258" => Ok(ModelSpec::crowd_v1_8_258(true)),
        "v18-win512" => Ok(ModelSpec::crowd_v1_8_win512(false)),
        "v18-gated-win512" => Ok(ModelSpec::crowd_v1_8_win512(true)),
        "tiny" | "oracle" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-moe-option-a" => Ok(ModelSpec::tiny_v2_option_a_oracle()),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "2b" | "dense2b" => Ok(ModelSpec::dense_2b_v2_candidate()),
        "moe4b" => Ok(ModelSpec::moe_4b_a1b_coarse()),
        "moe4b-option-a" => Ok(ModelSpec::moe_4b_a1b_option_a()),
        other => bail!(
            "unknown preset '{other}'; expected v17, v18-gated, v18-258, v18-gated-258, v18-win512, v18-gated-win512, tiny, tiny-moe-delta, tiny-moe-option-a, tiny-moe-sparse, 2b, moe4b, or moe4b-option-a"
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
    if std::env::var_os("CUBECL_WGPU_MAX_TASKS").is_none() {
        // SAFETY: executed at process entry before spawning any background threads or GPU runtimes.
        unsafe {
            std::env::set_var("CUBECL_WGPU_MAX_TASKS", "32");
        }
    }
    let cli = Cli::parse();
    let _ = cg_model_burn::init_persistent_kernel_cache(None);
    match cli.cmd {
        Command::Devices => {
            println!(
                "{}",
                serde_json::to_string_pretty(&cg_model_burn::backend::list_physical_devices())?
            );
        }
        Command::Check { device, dtype } => {
            let spec = ModelSpec::tiny_v1_7_oracle();
            let detected_vram_bytes = cg_model_burn::detect_device_vram_bytes(device);
            let (resolved_vram_bytes, vram_auto) =
                cg_model_burn::resolve_vram_limit_bytes(device, None);
            let engine = BurnComputeEngine::new(
                spec,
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
                serde_json::to_string_pretty(&json!({
                    "status": "ok",
                    "detected_vram_gb": detected_vram_bytes.map(|b| ((b as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0),
                    "resolved_vram_budget_gb": ((resolved_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0,
                    "vram_auto_detected": vram_auto,
                    "capabilities": engine.capabilities(),
                }))?
            );
        }
        Command::DiagV18 { device } => {
            use cg_engine::zeropower_via_newtonschulz5_f32;
            use cg_model_burn::burn::tensor::{DType, Tensor, TensorData};
            use cg_model_burn::kernels::{
                fused_block_ops::{
                    fused_gqa_o_gate_apply, fused_gqa_o_gate_bwd, fused_gqa_o_gate_fwd,
                },
                gpu_adamw::{
                    gpu_zeropower_ns5_all_bf16_diag, gpu_zeropower_ns5_f32,
                    gpu_zeropower_ns5_mixed_f32_dest,
                },
                native_blas::native_blas_diag_summary,
            };
            let (dev, caps) = cg_model_burn::open_device(device, PrecisionMode::Bf16, Some(28 * 1024 * 1024 * 1024))?;
            eprintln!("[diag-v18] device={:?} blas={}", caps.backend, native_blas_diag_summary(&caps.backend));

            // 1. Astra `idea_012` EXACT 6-matrix rank-1/low-rank falsifier + production 1536x4352 / 1536x1536!
            let build_low_rank = |n: usize, r: usize| -> Vec<f32> {
                let mut g = vec![0.0_f32; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut acc = 0.0_f64;
                        for k in 0..r {
                            let u = (((73 * i + 19 * k + 31 * i * k + 13) % 101) as f64) - 50.0;
                            let v = (((13 * j + 31 * k + 17 * j * k + 7) % 103) as f64) - 51.0;
                            acc += u * v;
                        }
                        g[i * n + j] = (acc / 16384.0) as f32;
                    }
                }
                g
            };
            let build_prod = |rows: usize, cols: usize, rank: usize| -> Vec<f32> {
                let mut g = vec![0.0_f32; rows * cols];
                let mut u = vec![0.0_f32; rows * rank];
                let mut v = vec![0.0_f32; rank * cols];
                for (i, x) in u.iter_mut().enumerate() {
                    *x = (((i * 37 + 11) % 101) as f32 - 50.0) * 0.01;
                }
                for (i, x) in v.iter_mut().enumerate() {
                    *x = (((i * 29 + 7) % 103) as f32 - 51.0) * 0.01;
                }
                for i in 0..rows {
                    for k in 0..rank {
                        let uik = u[i * rank + k];
                        for j in 0..cols {
                            g[i * cols + j] += uik * v[k * cols + j];
                        }
                    }
                }
                g
            };
            let cases: Vec<(&str, usize, usize, Vec<f32>)> = vec![
                ("2x2_rank1_#004", 2, 2, vec![256.0/1024.0, 272.0/1024.0, 272.0/1024.0, 289.0/1024.0]),
                ("N16_r1", 16, 16, build_low_rank(16, 1)),
                ("N32_r4", 32, 32, build_low_rank(32, 4)),
                ("N32_r16", 32, 32, build_low_rank(32, 16)),
                ("N32_r32", 32, 32, build_low_rank(32, 32)),
                ("N64_r27", 64, 64, build_low_rank(64, 27)),
                ("prod_1536x1536_r32", 1536, 1536, build_prod(1536, 1536, 32)),
                ("prod_1536x4352_r32", 1536, 4352, build_prod(1536, 4352, 32)),
            ];
            let require_all_finite = |name: &str, v: &[f32], expected_len: usize| -> Result<()> {
                if v.len() != expected_len {
                    bail!("{name}: length mismatch ({} vs expected {expected_len})", v.len());
                }
                if let Some((idx, val)) = v.iter().enumerate().find(|(_, x)| !x.is_finite()) {
                    bail!("{name}: non-finite value {val} at index {idx}");
                }
                Ok(())
            };
            let rel_err_cos_norm = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
                let mut diff2 = 0.0_f64;
                let mut na2 = 0.0_f64;
                let mut nb2 = 0.0_f64;
                let mut dot = 0.0_f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let xf = f64::from(x);
                    let yf = f64::from(y);
                    diff2 += (xf - yf) * (xf - yf);
                    na2 += xf * xf;
                    nb2 += yf * yf;
                    dot += xf * yf;
                }
                let na = na2.sqrt().max(1e-30);
                let nb = nb2.sqrt().max(1e-30);
                (diff2.sqrt() / nb, dot / (na * nb), na / nb)
            };
            println!("=== [1/4] Astra idea_012 GPU NS5 Mixed-Precision Falsifier on {} ===", caps.backend);
            println!("{:20} | {:>11} {:>11} {:>10} | {:>10} {:>10} {:>8}", "Case", "allBF16_err", "idea12_err", "fp32_err", "idea12_cos", "idea12_nr", "ms_i12");
            for (label, rows, cols, g) in cases {
                let len = rows * cols;
                let ref_host = zeropower_via_newtonschulz5_f32(&g, rows, cols, 5, 1e-7);
                let g_gpu = Tensor::<2>::from_data(TensorData::new(g, [rows, cols]), &dev);
                let o_fp32: Vec<f32> = gpu_zeropower_ns5_f32(g_gpu.clone(), 5, 1e-7).into_data().try_to_vec().unwrap();
                let o_allbf16: Vec<f32> = gpu_zeropower_ns5_all_bf16_diag(g_gpu.clone(), 5, 1e-7).into_data().try_to_vec().unwrap();
                let _ = gpu_zeropower_ns5_mixed_f32_dest(g_gpu.clone(), 5, 1e-7).into_data();
                let t0 = Instant::now();
                let o_i12: Vec<f32> = gpu_zeropower_ns5_mixed_f32_dest(g_gpu, 5, 1e-7).into_data().try_to_vec().unwrap();
                let ms_i12 = t0.elapsed().as_secs_f64() * 1000.0;
                require_all_finite(&format!("{label}:fp32"), &o_fp32, len)?;
                require_all_finite(&format!("{label}:allbf16"), &o_allbf16, len)?;
                require_all_finite(&format!("{label}:idea12"), &o_i12, len)?;
                let (e_fp32, _, _) = rel_err_cos_norm(&o_fp32, &ref_host);
                let (e_bf, _, _) = rel_err_cos_norm(&o_allbf16, &ref_host);
                let (e_i12, c_i12, nr_i12) = rel_err_cos_norm(&o_i12, &ref_host);
                println!("{label:20} | {e_bf:11.5} {e_i12:11.5} {e_fp32:10.5} | {c_i12:10.6} {nr_i12:10.6} {ms_i12:8.2}");
                if !e_fp32.is_finite() || e_fp32 > 5e-4 {
                    bail!("GPU FP32 NS5 gate FAILED on {label}: fp32_err={e_fp32}");
                }
                if !e_i12.is_finite() || !c_i12.is_finite() || !nr_i12.is_finite()
                    || e_i12 > 0.05 || c_i12 < 0.999 || (nr_i12 - 1.0).abs() > 0.02
                {
                    bail!("Astra idea_012 acceptance gate FAILED on {label}: err={e_i12} cos={c_i12} nr={nr_i12}");
                }
            }

            // 2. Astra #007/#008 Sec 2: Real ROCm CubeCL verification of fused `gqa_o_gate_fwd/apply/bwd` (NaN-hardened!)
            println!("\n=== [2/4] Astra #007/#008 Real-GPU Fused v1.8 GQA Gate Kernel Verification ===");
            for (label, n, nh, hd, use_bf16) in [
                ("prod_BF16_4096x16x96", 4096usize, 16usize, 96usize, true),
                ("prod_FP32_4096x16x96", 4096, 16, 96, false),
                ("odd_BF16_37x5x160", 37, 5, 160, true),
                ("odd_FP32_37x5x160", 37, 5, 160, false),
            ] {
                let a_raw: Vec<f32> = (0..n * nh * hd).map(|i| (((i * 17 + 3) % 251) as f32 - 125.0) * 0.015).collect();
                let do_raw: Vec<f32> = (0..n * nh * hd).map(|i| (((i * 23 + 7) % 241) as f32 - 120.0) * 0.015).collect();
                let g_raw: Vec<f32> = (0..n * nh).map(|i| {
                    match i % 7 {
                        0 => 0.0,
                        1 => 20.0,
                        2 => -20.0,
                        _ => (((i * 31) % 199) as f32 - 99.0) * 0.05,
                    }
                }).collect();
                let a_in: Vec<f32> = if use_bf16 { a_raw.iter().map(|&x| half::bf16::from_f32(x).to_f32()).collect() } else { a_raw };
                let do_in: Vec<f32> = if use_bf16 { do_raw.iter().map(|&x| half::bf16::from_f32(x).to_f32()).collect() } else { do_raw };

                let a_t = Tensor::<2>::from_data(TensorData::new(a_in.clone(), [n, nh * hd]), &dev);
                let do_t = Tensor::<2>::from_data(TensorData::new(do_in.clone(), [n, nh * hd]), &dev);
                let g_t = Tensor::<2>::from_data(TensorData::new(g_raw.clone(), [n, nh]), &dev);
                let a_dt = if use_bf16 { a_t.cast(DType::BF16) } else { a_t };
                let do_dt = if use_bf16 { do_t.cast(DType::BF16) } else { do_t };

                let (o_t, sig_t) = fused_gqa_o_gate_fwd(a_dt.clone(), g_t, nh, hd);
                let o_app_t = fused_gqa_o_gate_apply(a_dt.clone(), sig_t.clone(), nh, hd);
                let (da_t, dg_t) = fused_gqa_o_gate_bwd(do_dt, a_dt, sig_t.clone(), nh, hd);

                let o_got: Vec<f32> = o_t.cast(DType::F32).into_data().try_to_vec().unwrap();
                let oa_got: Vec<f32> = o_app_t.cast(DType::F32).into_data().try_to_vec().unwrap();
                let sig_got: Vec<f32> = sig_t.into_data().try_to_vec().unwrap();
                let da_got: Vec<f32> = da_t.cast(DType::F32).into_data().try_to_vec().unwrap();
                let dg_got: Vec<f32> = dg_t.into_data().try_to_vec().unwrap();

                require_all_finite(&format!("{label}:o"), &o_got, n * nh * hd)?;
                require_all_finite(&format!("{label}:oa"), &oa_got, n * nh * hd)?;
                require_all_finite(&format!("{label}:sig"), &sig_got, n * nh)?;
                require_all_finite(&format!("{label}:da"), &da_got, n * nh * hd)?;
                require_all_finite(&format!("{label}:dg"), &dg_got, n * nh)?;

                let mut max_reapply = 0.0_f32;
                let mut max_ds = 0.0_f64;
                let mut max_do = 0.0_f64;
                let mut max_da = 0.0_f64;
                let mut max_da_abs = 0.0_f32;
                let mut max_dg_ratio = 0.0_f64;
                for p in 0..n * nh {
                    let s_ref = 1.0_f64 / (1.0 + (-f64::from(g_raw[p])).exp());
                    max_ds = max_ds.max((f64::from(sig_got[p]) - s_ref).abs());
                    let mut dot = 0.0_f64;
                    let mut abs_dot = 0.0_f64;
                    for d in 0..hd {
                        let idx = p * hd + d;
                        max_reapply = max_reapply.max((o_got[idx] - oa_got[idx]).abs());
                        let eo = f64::from(a_in[idx]) * 2.0 * s_ref;
                        let eda = f64::from(do_in[idx]) * 2.0 * s_ref;
                        let eo_q = if use_bf16 { f64::from(half::bf16::from_f32(eo as f32).to_f32()) } else { eo };
                        let eda_q = if use_bf16 { f64::from(half::bf16::from_f32(eda as f32).to_f32()) } else { eda };
                        max_do = max_do.max((f64::from(o_got[idx]) - eo_q).abs());
                        max_da = max_da.max((f64::from(da_got[idx]) - eda_q).abs());
                        max_da_abs = max_da_abs.max(da_got[idx].abs());
                        dot += f64::from(do_in[idx]) * f64::from(a_in[idx]);
                        abs_dot += (f64::from(do_in[idx]) * f64::from(a_in[idx])).abs();
                    }
                    let edg = dot * 2.0 * s_ref * (1.0 - s_ref);
                    let tol_dg = 1e-6 + 5e-6 * abs_dot;
                    max_dg_ratio = max_dg_ratio.max((f64::from(dg_got[p]) - edg).abs() / tol_dg);
                }
                let y_da_tol = if use_bf16 { 1.6e-2 } else { 1e-5 };
                println!("{label:22} | reapply_diff={max_reapply:.2e} max_ds={max_ds:.2e} max_dY={max_do:.2e} max_dA={max_da:.2e} max_dL/tol={max_dg_ratio:.3}");
                if max_reapply > 0.0 || max_ds > 1e-6 || max_do > y_da_tol || max_da > y_da_tol || max_da_abs < 1e-3 || max_dg_ratio > 1.0 {
                    bail!("Fused gqa_o_gate FAILED Astra #007/#008 gate on {label}: do={max_do} da={max_da} da_abs={max_da_abs}");
                }
            }

            // 3. Real-GPU Fused NorMuon Row-Variance Post-Kernel + Composed Tall 4352x1536 Full GpuAdamW Step!
            println!("\n=== [3/4] Real-GPU Fused NorMuon Row-Variance + Composed Tall 4352x1536 Step Parity ===");
            use cg_model_burn::kernels::gpu_adamw::{
                GpuAdamW, GpuAdamWMode, fused_normuon_post_tensor,
            };
            for (label, rows, cols, is_zero) in [
                ("2x2_tiny", 2usize, 2usize, false),
                ("prod_1536x4352_ffn", 1536, 4352, false),
                ("prod_4352x1536_down", 4352, 1536, false),
                ("zero_64x128", 64, 128, true),
            ] {
                let len = rows * cols;
                let w0: Vec<f32> = (0..len).map(|i| (((i * 19 + 5) % 197) as f32 - 98.0) * 0.002).collect();
                let o0: Vec<f32> = if is_zero {
                    vec![0.0_f32; len]
                } else {
                    (0..len).map(|i| (((i * 29 + 11) % 193) as f32 - 96.0) * 0.004).collect()
                };
                let rv0: Vec<f32> = (0..rows).map(|r| ((r * 13 + 1) % 53) as f32 * 0.0005).collect();
                let rms_scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
                let b2 = 0.95_f32;
                let bc2 = 1.0_f32 - b2.powi(3);
                let eps = 1e-8_f32;
                let decay_mul = 0.999_f32;
                let lr = 0.02_f32;

                let mut rv_ref = vec![0.0_f64; rows];
                let mut inv_d_ref = vec![0.0_f64; rows];
                let mut pre_sq = 0.0_f64;
                let mut post_sq = 0.0_f64;
                for r in 0..rows {
                    let mut rsq = 0.0_f64;
                    for c in 0..cols {
                        let v = f64::from(o0[r * cols + c]) * f64::from(rms_scale);
                        rsq += v * v;
                    }
                    let rv = f64::from(b2) * f64::from(rv0[r]) + (1.0 - f64::from(b2)) * (rsq / cols as f64);
                    rv_ref[r] = rv;
                    let inv_d = 1.0 / ((rv / f64::from(bc2)).sqrt() + f64::from(eps));
                    inv_d_ref[r] = inv_d;
                    pre_sq += rsq;
                    post_sq += rsq * inv_d * inv_d;
                }
                let ratio = pre_sq.sqrt().max(f64::from(eps)) / post_sq.sqrt().max(f64::from(eps));
                let mut w_ref = vec![0.0_f64; len];
                for r in 0..rows {
                    let sc = inv_d_ref[r] * ratio * f64::from(rms_scale) * f64::from(lr);
                    for c in 0..cols {
                        let idx = r * cols + c;
                        w_ref[idx] = f64::from(w0[idx]) * f64::from(decay_mul) - sc * f64::from(o0[idx]);
                    }
                }

                let w_t = Tensor::<1>::from_data(TensorData::new(w0.clone(), [len]), &dev);
                let o_t = Tensor::<1>::from_data(TensorData::new(o0, [len]), &dev);
                let rv_t = Tensor::<1>::from_data(TensorData::new(rv0, [rows]), &dev);
                let p_t = w_t.clone().cast(DType::BF16);
                let (w_out, rv_out, p_out) = fused_normuon_post_tensor(
                    w_t, o_t, rv_t, p_t, rows, cols, rms_scale, b2, bc2, eps, decay_mul, lr,
                );
                let w_got: Vec<f32> = w_out.into_data().try_to_vec().unwrap();
                let rv_got: Vec<f32> = rv_out.into_data().try_to_vec().unwrap();
                let p_got: Vec<f32> = p_out.cast(DType::F32).into_data().try_to_vec().unwrap();
                require_all_finite(&format!("{label}:w"), &w_got, len)?;
                require_all_finite(&format!("{label}:rv"), &rv_got, rows)?;
                require_all_finite(&format!("{label}:p"), &p_got, len)?;
                let max_dw = w_got.iter().zip(w_ref.iter()).map(|(&a, &b)| (f64::from(a) - b).abs()).fold(0.0_f64, f64::max);
                let max_drv = rv_got.iter().zip(rv_ref.iter()).map(|(&a, &b)| (f64::from(a) - b).abs()).fold(0.0_f64, f64::max);
                let max_dp = w_got.iter().zip(p_got.iter()).map(|(&w, &p)| (half::bf16::from_f32(w).to_f32() - p).abs()).fold(0.0_f32, f32::max);
                println!("{label:22} | max_dW={max_dw:.2e} max_dRV={max_drv:.2e} max_dBF16={max_dp:.2e}");
                if max_dw > 5e-5 || max_drv > 5e-5 || max_dp > 0.0 {
                    bail!("Fused NorMuon post kernel FAILED on {label}: dw={max_dw} drv={max_drv} dp={max_dp}");
                }
            }
            // Composed tall 4352x1536 end-to-end GpuAdamW (NS5 + transpose + flatten + fused NorMuon post) vs HostAdamW!
            {
                let (rows, cols) = (4352usize, 1536usize);
                let len = rows * cols;
                let cfg = cg_engine::HostAdamWConfig {
                    mode: cg_engine::HostOptimMode::NorMuon,
                    muon_lr: 0.02,
                    muon_momentum: 0.95,
                    muon_norm_beta2: 0.95,
                    muon_weight_decay: 0.01,
                    grad_clip_norm: 0.0,
                    ..Default::default()
                };
                let mut host = cg_engine::HostAdamW::new(cfg);
                let mut gpu = GpuAdamW::with_mode(cfg, GpuAdamWMode::Fp32);
                let key = "core_blocks.0.down_proj.weight".to_string();
                let mut w_init = vec![0.0_f32; len];
                let mut g1 = vec![0.0_f32; len];
                // Non-periodic pseudo-random xorshift so rank is full + tiny row stress at row 0!
                let mut st = 0x9E37_79B9_7F4A_7C15u64;
                let mut next_f = || -> f32 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.02
                };
                for x in &mut w_init { *x = next_f(); }
                for r in 0..rows {
                    let row_scale = if r == 0 {
                        1e-6_f32
                    } else if r == 1 {
                        0.0_f32
                    } else {
                        1.0_f32
                    };
                    for c in 0..cols {
                        g1[r * cols + c] = next_f() * row_scale;
                    }
                }
                host.register_with_shape(key.clone(), w_init.clone(), Some((rows, cols)));
                let w_gpu = Tensor::<1>::from_data(TensorData::new(w_init.clone(), [len]), &dev);
                let mut gpu_params = BTreeMap::new();
                gpu_params.insert(key.clone(), w_gpu.clone().cast(DType::BF16));
                gpu.register_with_shape(key.clone(), w_gpu, Some((rows, cols)), &dev);
                let decay_mul = 1.0_f32 - cfg.muon_lr * cfg.muon_weight_decay;
                let mut h_prev = w_init.clone();
                let mut g_prev = w_init.clone();
                for s_i in 0..3usize {
                    let gs: Vec<f32> = g1.iter().enumerate().map(|(i, &x)| x * if (i + s_i) % 5 == 0 { 0.8 } else { 1.0 }).collect();
                    host.accumulate(&key, &gs);
                    let mut gg = BTreeMap::new();
                    gg.insert(key.clone(), Tensor::<1>::from_data(TensorData::new(gs, [len]), &dev));
                    let _ = host.step(1.0);
                    let (gn, nf) = gpu.grad_norm_and_finite(&gg, 1.0);
                    if nf { bail!("composed tall 4352x1536 grad non-finite"); }
                    gpu.step(&mut gg, &mut gpu_params, 1.0, gn, None);

                    // Astra `idea_015` Sec 3: verify tiny row 0, exact-zero row 1, and ordinary row 2 per step!
                    let g_cur = gpu.export_master_weights(&gpu_params)[&key].clone();
                    let h_cur = &host.slots[&key].master;
                    require_all_finite("composed_tall_step", &g_cur, len)?;
                    // Exact-zero row 1: must move ONLY by explicit weight decay!
                    let mut row1_err = 0.0_f32;
                    for c in 0..cols {
                        let idx = cols + c;
                        let want = g_prev[idx] * decay_mul;
                        row1_err = row1_err.max((g_cur[idx] - want).abs());
                    }
                    if row1_err > 1e-6 {
                        bail!("Composed tall NorMuon step {}: exact-zero row 1 drifted by {row1_err:.3e}", s_i + 1);
                    }
                    // Tiny row 0 & ordinary row 2: exclude decay and verify per-row cosine & norm ratio!
                    for (r_label, r_idx, max_rel, min_cos) in [
                        ("row0_tiny", 0usize, 0.05_f64, 0.995_f64),
                        ("row2_norm", 2usize, 0.03_f64, 0.999_f64),
                    ] {
                        let h_upd: Vec<f32> = (0..cols).map(|c| h_prev[r_idx * cols + c] * decay_mul - h_cur[r_idx * cols + c]).collect();
                        let g_upd: Vec<f32> = (0..cols).map(|c| g_prev[r_idx * cols + c] * decay_mul - g_cur[r_idx * cols + c]).collect();
                        let (r_rel, r_cos, r_nr) = rel_err_cos_norm(&g_upd, &h_upd);
                        let h_norm: f64 = h_upd.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
                        if h_norm < 1e-9 || r_rel > max_rel || r_cos < min_cos || (r_nr - 1.0).abs() > 0.05 {
                            bail!("Composed tall NorMuon step {} {r_label} FAILED: rel={r_rel:.4} cos={r_cos:.5} nr={r_nr:.5} h_norm={h_norm:.3e}", s_i + 1);
                        }
                    }
                    h_prev = h_cur.clone();
                    g_prev = g_cur;
                }
                let g_exp = gpu.export_master_weights(&gpu_params);
                let dh: Vec<f32> = host.slots[&key].master.iter().zip(w_init.iter()).map(|(a, b)| a - b).collect();
                let dg: Vec<f32> = g_exp[&key].iter().zip(w_init.iter()).map(|(a, b)| a - b).collect();
                let (rel_e, cos_e, nr_e) = rel_err_cos_norm(&dg, &dh);
                println!("composed_4352x1536_3st | rel_err={rel_e:.5} cos={cos_e:.6} norm_ratio={nr_e:.6} row0+row1+row2=PASS ns_calls={}", gpu.ns_calls());
                if rel_e > 0.03 || cos_e < 0.9995 || (nr_e - 1.0).abs() > 0.02 || gpu.ns_calls() != 3 {
                    bail!("Composed tall 4352x1536 GPU NorMuon FAILED: rel={rel_e} cos={cos_e} nr={nr_e}");
                }
            }

            // 4. Astra #008 Sec 1: EXACT Analytic GPU VJP at Displaced Tile (`T=2048, qt=W=512, q=1536` + overlap `q=1535,1536` + edge W/T)!
            println!("\n=== [4/4] Astra #008 Analytic GPU VJP Sliding-Window GQA Verification ===");
            use cg_model_burn::kernels::fused_attn::{
                fused_flash_attn_bwd_cubecl, fused_flash_attn_fwd_cubecl_windowed,
            };
            for (dt_label, dt_use, tol_o, tol_dv, tol_dk) in [
                ("FP32", DType::F32, 1e-6_f64, 1e-6_f64, 1e-6_f64),
                ("BF16", DType::BF16, 2e-4_f64, 2e-4_f64, 2e-4_f64),
            ] {
                let (b, nh, nk, t, hd, w) = (1usize, 16usize, 4usize, 2048usize, 96usize, 512usize);
                let inv_w = 1.0_f64 / (w as f64);
                let scale = 1.0_f64 / (hd as f64).sqrt();
                for n_active_heads in [1usize, 4usize] {
                    let mut q_v = vec![0.0_f32; b * nh * t * hd];
                    let k_v = vec![0.0_f32; b * nk * t * hd];
                    let mut v_v = vec![0.0_f32; b * nk * t * hd];
                    let mut do_v = vec![0.0_f32; b * nh * t * hd];
                    for h in 0..n_active_heads {
                        q_v[h * t * hd + 1536 * hd + 0] = 1.0;
                        do_v[h * t * hd + 1536 * hd + 1] = 1.0;
                    }
                    // KV head 0 serves query heads 0..4
                    v_v[0 * t * hd + 1025 * hd + 1] = 1.0;
                    let q_t = Tensor::<3>::from_data(TensorData::new(q_v, [b * nh, t, hd]), &dev);
                    let k_t = Tensor::<3>::from_data(TensorData::new(k_v, [b * nk, t, hd]), &dev);
                    let v_t = Tensor::<3>::from_data(TensorData::new(v_v, [b * nk, t, hd]), &dev);
                    let do_t = Tensor::<3>::from_data(TensorData::new(do_v, [b * nh, t, hd]), &dev);
                    let (o_t, s_t) = fused_flash_attn_fwd_cubecl_windowed(q_t, k_t, v_t, nh, nk, 512, dt_use, true, w);
                    let o_v: Vec<f32> = o_t.into_data().try_to_vec().unwrap();
                    let (dq_t, dk_t, dv_t) = fused_flash_attn_bwd_cubecl(do_t, s_t.unwrap(), 1.0);
                    let dq_v: Vec<f32> = dq_t.into_data().try_to_vec().unwrap();
                    let dk_v: Vec<f32> = dk_t.into_data().try_to_vec().unwrap();
                    let dv_v: Vec<f32> = dv_t.into_data().try_to_vec().unwrap();
                    require_all_finite("win_vjp:o", &o_v, b * nh * t * hd)?;
                    require_all_finite("win_vjp:dq", &dq_v, b * nh * t * hd)?;
                    require_all_finite("win_vjp:dk", &dk_v, b * nk * t * hd)?;
                    require_all_finite("win_vjp:dv", &dv_v, b * nk * t * hd)?;

                    let mut eo = 0.0_f64;
                    let mut edv = 0.0_f64;
                    let mut edk = 0.0_f64;
                    let mut edq = 0.0_f64;
                    let mut out_support = 0.0_f32;
                    for h in 0..n_active_heads {
                        eo = eo.max((f64::from(o_v[h * t * hd + 1536 * hd + 1]) - inv_w).abs());
                    }
                    for &x in &dq_v { edq = edq.max(f64::from(x.abs())); }
                    let mult = n_active_heads as f64;
                    for k_pos in 0..t {
                        let dv_got = f64::from(dv_v[k_pos * hd + 1]);
                        let dk_got = f64::from(dk_v[k_pos * hd + 0]);
                        if (1025..=1536).contains(&k_pos) {
                            let want_dv = mult * inv_w;
                            let ind = if k_pos == 1025 { 1.0 } else { 0.0 };
                            let want_dk = mult * (ind - inv_w) * inv_w * scale;
                            edv = edv.max((dv_got - want_dv).abs());
                            edk = edk.max((dk_got - want_dk).abs());
                        } else {
                            out_support = out_support.max(dv_v[k_pos * hd + 1].abs()).max(dk_v[k_pos * hd + 0].abs());
                        }
                    }
                    println!("VJP {dt_label} h={n_active_heads} q=1536  | eO={eo:.2e} eDV={edv:.2e} eDK={edk:.2e} eDQ={edq:.2e} out_sup={out_support:.2e}");
                    if eo > tol_o || edv > tol_dv || edk > tol_dk || edq > 1e-6 || out_support > 0.0 {
                        bail!("Analytic VJP FAILED ({dt_label} h={n_active_heads}): eO={eo} eDV={edv} eDK={edk} eDQ={edq} out={out_support}");
                    }
                }
                // Overlap q=1535 & q=1536 (tile boundary!) -> dV=2/512 on 1025..=1535, 1/512 on 1024 & 1536!
                let mut do_ov = vec![0.0_f32; b * nh * t * hd];
                do_ov[1535 * hd + 1] = 1.0;
                do_ov[1536 * hd + 1] = 1.0;
                let zq = Tensor::<3>::from_data(TensorData::new(vec![0.0_f32; b * nh * t * hd], [b * nh, t, hd]), &dev);
                let zk = Tensor::<3>::from_data(TensorData::new(vec![0.0_f32; b * nk * t * hd], [b * nk, t, hd]), &dev);
                let zv = Tensor::<3>::from_data(TensorData::new(vec![0.0_f32; b * nk * t * hd], [b * nk, t, hd]), &dev);
                let do_t = Tensor::<3>::from_data(TensorData::new(do_ov, [b * nh, t, hd]), &dev);
                let (_, s_ov) = fused_flash_attn_fwd_cubecl_windowed(zq, zk, zv, nh, nk, 512, dt_use, true, w);
                let (_, _, dv_ov_t) = fused_flash_attn_bwd_cubecl(do_t, s_ov.unwrap(), 1.0);
                let dv_ov: Vec<f32> = dv_ov_t.into_data().try_to_vec().unwrap();
                require_all_finite("win_overlap:dv", &dv_ov, b * nk * t * hd)?;
                let mut e_ov = 0.0_f64;
                for k_pos in 0..t {
                    let want = if k_pos == 1024 || k_pos == 1536 {
                        inv_w
                    } else if (1025..=1535).contains(&k_pos) {
                        2.0 * inv_w
                    } else {
                        0.0
                    };
                    e_ov = e_ov.max((f64::from(dv_ov[k_pos * hd + 1]) - want).abs());
                }
                println!("VJP {dt_label} overlap 1535+36| max_eDV={e_ov:.2e}");
                if e_ov > tol_dv * 2.0 {
                    bail!("Tile-overlap accumulate VJP FAILED ({dt_label}): max_eDV={e_ov}");
                }

                // Astra `idea_015` Sec 2: Complementary signed-basis VJP with LARGE nonzero dQ, +/- dK, and dV!
                // q=1536, W=512, 1 active head: Q[q]=e_0, dO[q]=e_1, sigma=+1 on 1025..1281, -1 on 1281..1537,
                // K=sigma*e_2, V=16*sigma*e_1 -> O=0, dV[k,1]=1/512, dK[k,0]=+/-16/(512*sqrt(96)), dQ[q,2]=16/sqrt(96)!
                {
                    let mut qs = vec![0.0_f32; b * nh * t * hd];
                    let mut ks = vec![0.0_f32; b * nk * t * hd];
                    let mut vs = vec![0.0_f32; b * nk * t * hd];
                    let mut dos = vec![0.0_f32; b * nh * t * hd];
                    qs[1536 * hd + 0] = 1.0;
                    dos[1536 * hd + 1] = 1.0;
                    for k_pos in 1025..=1536 {
                        let sigma = if k_pos < 1281 { 1.0_f32 } else { -1.0_f32 };
                        ks[k_pos * hd + 2] = sigma;
                        vs[k_pos * hd + 1] = 16.0 * sigma;
                    }
                    let qst = Tensor::<3>::from_data(TensorData::new(qs, [b * nh, t, hd]), &dev);
                    let kst = Tensor::<3>::from_data(TensorData::new(ks, [b * nk, t, hd]), &dev);
                    let vst = Tensor::<3>::from_data(TensorData::new(vs, [b * nk, t, hd]), &dev);
                    let dost = Tensor::<3>::from_data(TensorData::new(dos, [b * nh, t, hd]), &dev);
                    let (os_t, ss_t) = fused_flash_attn_fwd_cubecl_windowed(qst, kst, vst, nh, nk, 512, dt_use, true, w);
                    let os_v: Vec<f32> = os_t.into_data().try_to_vec().unwrap();
                    let (dqs_t, dks_t, dvs_t) = fused_flash_attn_bwd_cubecl(dost, ss_t.unwrap(), 1.0);
                    let dqs_v: Vec<f32> = dqs_t.into_data().try_to_vec().unwrap();
                    let dks_v: Vec<f32> = dks_t.into_data().try_to_vec().unwrap();
                    let dvs_v: Vec<f32> = dvs_t.into_data().try_to_vec().unwrap();
                    require_all_finite("signed_vjp:o", &os_v, b * nh * t * hd)?;
                    require_all_finite("signed_vjp:dq", &dqs_v, b * nh * t * hd)?;
                    require_all_finite("signed_vjp:dk", &dks_v, b * nk * t * hd)?;
                    require_all_finite("signed_vjp:dv", &dvs_v, b * nk * t * hd)?;

                    let want_dq = 16.0_f64 * scale; // 1.632993
                    let want_dk_mag = 16.0_f64 * inv_w * scale; // 0.00318944
                    let rel_tol = if dt_use == DType::BF16 { 0.015_f64 } else { 1e-5_f64 };
                    let o_q_err = os_v[1536 * hd + 1].abs();
                    let dq_rel = (f64::from(dqs_v[1536 * hd + 2]) - want_dq).abs() / want_dq;
                    let mut dk_rel_max = 0.0_f64;
                    let mut dv_rel_max = 0.0_f64;
                    let mut dk_sum = 0.0_f64;
                    let mut leak_max = 0.0_f32;
                    for k_pos in 0..t {
                        if (1025..=1536).contains(&k_pos) {
                            let sigma = if k_pos < 1281 { 1.0_f64 } else { -1.0_f64 };
                            let want_dk = sigma * want_dk_mag;
                            let dk_got = f64::from(dks_v[k_pos * hd + 0]);
                            let dv_got = f64::from(dvs_v[k_pos * hd + 1]);
                            dk_sum += dk_got;
                            dk_rel_max = dk_rel_max.max((dk_got - want_dk).abs() / want_dk_mag);
                            dv_rel_max = dv_rel_max.max((dv_got - inv_w).abs() / inv_w);
                        } else {
                            leak_max = leak_max.max(dks_v[k_pos * hd + 0].abs()).max(dvs_v[k_pos * hd + 1].abs());
                        }
                    }
                    // Verify zero leakage into KV heads 1..nk!
                    for &x in &dks_v[t * hd..] { leak_max = leak_max.max(x.abs()); }
                    for &x in &dvs_v[t * hd..] { leak_max = leak_max.max(x.abs()); }
                    println!("VJP {dt_label} signed-basis  | O_err={o_q_err:.2e} rel_dQ={dq_rel:.4} rel_dK={dk_rel_max:.4} rel_dV={dv_rel_max:.4} sum_dK={dk_sum:.2e} leak={leak_max:.2e}");
                    if o_q_err > 1e-4 || dq_rel > rel_tol || dk_rel_max > rel_tol || dv_rel_max > rel_tol || dk_sum.abs() > 1e-4 || leak_max > 0.0 {
                        bail!("Signed-basis VJP FAILED ({dt_label}): dq_rel={dq_rel} dk_rel={dk_rel_max} dv_rel={dv_rel_max} sum_dk={dk_sum} leak={leak_max}");
                    }
                }
            }
            // Explicit W=511 and W=513 single-token boundary check at T=1024, qt=512!
            for test_w in [511usize, 513usize] {
                let (b, nh, nk, t, hd) = (1usize, 4usize, 2usize, 1024usize, 32usize);
                let q_v = vec![0.0_f32; b * nh * t * hd];
                let k_v = vec![0.0_f32; b * nk * t * hd];
                let mut v_v = vec![0.0_f32; b * nk * t * hd];
                v_v[0] = 1.0; // key 0, dim 0
                let qt_t = Tensor::<3>::from_data(TensorData::new(q_v, [b * nh, t, hd]), &dev);
                let kt_t = Tensor::<3>::from_data(TensorData::new(k_v, [b * nk, t, hd]), &dev);
                let vt_t = Tensor::<3>::from_data(TensorData::new(v_v, [b * nk, t, hd]), &dev);
                let (ow_t, _) = fused_flash_attn_fwd_cubecl_windowed(qt_t, kt_t, vt_t, nh, nk, 512, DType::F32, false, test_w);
                let ow_v: Vec<f32> = ow_t.into_data().try_to_vec().unwrap();
                require_all_finite("w511_513", &ow_v, b * nh * t * hd)?;
                let in_val = ow_v[(test_w - 1) * hd];
                let out_val = ow_v[test_w * hd];
                let want_in = 1.0_f32 / (test_w as f32);
                if (in_val - want_in).abs() > 1e-6 || out_val.abs() > 0.0 {
                    bail!("Boundary W={test_w} FAILED: at q={} got {in_val} (want {want_in}), at q={test_w} got {out_val}", test_w - 1);
                }
            }
            // Edge cases: W=1 (identity, dQ=dK=0), odd tail T=2051, W=511/513, and W>=T == W=0!
            {
                let (b, nh, nk, t, hd) = (2usize, 4usize, 2usize, 131usize, 32usize);
                let q_v: Vec<f32> = (0..b * nh * t * hd).map(|i| (((i * 17 + 3) % 73) as f32 - 36.0) * 0.02).collect();
                let k_v: Vec<f32> = (0..b * nk * t * hd).map(|i| (((i * 23 + 5) % 71) as f32 - 35.0) * 0.02).collect();
                let v_v: Vec<f32> = (0..b * nk * t * hd).map(|i| (((i * 31 + 7) % 67) as f32 - 33.0) * 0.02).collect();
                let do_v: Vec<f32> = (0..b * nh * t * hd).map(|i| if i < nh * t * hd { (((i * 41) % 61) as f32 - 30.0) * 0.02 } else { 0.0 }).collect();
                let qt = Tensor::<3>::from_data(TensorData::new(q_v, [b * nh, t, hd]), &dev);
                let kt = Tensor::<3>::from_data(TensorData::new(k_v, [b * nk, t, hd]), &dev);
                let vt = Tensor::<3>::from_data(TensorData::new(v_v.clone(), [b * nk, t, hd]), &dev);
                let dot = Tensor::<3>::from_data(TensorData::new(do_v, [b * nh, t, hd]), &dev);
                // W=1 -> O == repeat_kv(V), dQ == 0, dK == 0, batch 1 grads == 0!
                let (o_w1, s_w1) = fused_flash_attn_fwd_cubecl_windowed(qt.clone(), kt.clone(), vt.clone(), nh, nk, 64, DType::F32, true, 1);
                let (dq_w1, dk_w1, dv_w1) = fused_flash_attn_bwd_cubecl(dot.clone(), s_w1.unwrap(), 1.0);
                let o1v: Vec<f32> = o_w1.into_data().try_to_vec().unwrap();
                let dq1v: Vec<f32> = dq_w1.into_data().try_to_vec().unwrap();
                let dk1v: Vec<f32> = dk_w1.into_data().try_to_vec().unwrap();
                let dv1v: Vec<f32> = dv_w1.into_data().try_to_vec().unwrap();
                require_all_finite("W1:o", &o1v, b * nh * t * hd)?;
                require_all_finite("W1:dq", &dq1v, b * nh * t * hd)?;
                require_all_finite("W1:dk", &dk1v, b * nk * t * hd)?;
                require_all_finite("W1:dv", &dv1v, b * nk * t * hd)?;
                let mut e_w1_o = 0.0_f32;
                let group = nh / nk;
                for bi in 0..b {
                    for h in 0..nh {
                        let kh = bi * nk + (h / group);
                        let qh = bi * nh + h;
                        for idx in 0..t * hd {
                            e_w1_o = e_w1_o.max((o1v[qh * t * hd + idx] - v_v[kh * t * hd + idx]).abs());
                        }
                    }
                }
                let max_dq_w1 = dq1v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let max_dk_w1 = dk1v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let max_b1_dv = dv1v[nk * t * hd..].iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                // W>=T (W=256) vs W=0 (full causal) on odd T=131, qt=64 AND single-tile qt=256!
                let (o_full, s_full) = fused_flash_attn_fwd_cubecl_windowed(qt.clone(), kt.clone(), vt.clone(), nh, nk, 64, DType::F32, true, 0);
                let (o_bigw, s_bigw) = fused_flash_attn_fwd_cubecl_windowed(qt, kt, vt, nh, nk, 256, DType::F32, true, 256);
                let (dq_f, dk_f, dv_f) = fused_flash_attn_bwd_cubecl(dot.clone(), s_full.unwrap(), 1.0);
                let (dq_w, dk_w, dv_w) = fused_flash_attn_bwd_cubecl(dot, s_bigw.unwrap(), 1.0);
                let diff_max = |a: Tensor<3>, b: Tensor<3>| -> Result<f32> {
                    let av: Vec<f32> = a.into_data().try_to_vec().unwrap();
                    let bv: Vec<f32> = b.into_data().try_to_vec().unwrap();
                    require_all_finite("edge_a", &av, av.len())?;
                    require_all_finite("edge_b", &bv, av.len())?;
                    Ok(av.iter().zip(bv.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max))
                };
                let d_o = diff_max(o_full, o_bigw)?;
                let d_dq = diff_max(dq_f, dq_w)?;
                let d_dk = diff_max(dk_f, dk_w)?;
                let d_dv = diff_max(dv_f, dv_w)?;
                println!("Edge W=1 & odd T=131   | W1(eO={e_w1_o:.2e},dQ={max_dq_w1:.2e},dK={max_dk_w1:.2e},b1dV={max_b1_dv:.2e}) W>=T_vs_0(O={d_o:.2e},dQ={d_dq:.2e},dK={d_dk:.2e},dV={d_dv:.2e})");
                if e_w1_o > 1e-5 || max_dq_w1 > 1e-6 || max_dk_w1 > 1e-6 || max_b1_dv > 0.0
                    || d_o > 1e-5 || d_dq > 1e-5 || d_dk > 1e-5 || d_dv > 1e-5
                {
                    bail!("Sliding-window edge cases FAILED!");
                }
            }
            // 5. Track B1 Consumer-GPU `< 12 GiB` VRAM 8-bit BF16-Residual NorMuon Verification!
            println!("\n=== [5/5] Track B1 Consumer-GPU 8-bit BF16-Residual NorMuon Verification ===");
            {
                use cg_engine::{HostAdamW, HostAdamWConfig, HostOptimMode};
                use cg_model_burn::cache::upload_f32_1d;
                use cg_model_burn::kernels::gpu_adamw::{
                    GpuAdamW, GpuAdamWMode, decode_bf16_residual_data,
                    fused_normuon_post_bf16res_tensor, upload_bf16_residual_u32,
                };

                // 5a. Direct GPU kernel parity of `fused_normuon_post_bf16res_tensor` vs FP64 reference
                let b2 = 0.95_f32;
                let bc2_row = 1.0 - b2;
                let eps = 1e-8_f32;
                let decay_mul = 0.9999_f32;
                let lr = 0.02_f32;
                for &(r, c, is_zero, label) in &[
                    (2usize, 2usize, false, "2x2_tiny"),
                    (1536, 4352, false, "prod_1536x4352_ffn"),
                    (4352, 1536, false, "prod_4352x1536_down"),
                    (64, 128, true, "zero_64x128"),
                ] {
                    let n = r * c;
                    let w0: Vec<f32> = (0..n)
                        .map(|i| (((i * 29 + 13) % 1009) as f32 / 1009.0 - 0.5) * 0.2)
                        .collect();
                    let mut orth: Vec<f32> = (0..n)
                        .map(|i| {
                            if is_zero {
                                0.0
                            } else {
                                (((i * 71 + 3) % 1013) as f32 / 1013.0 - 0.5) * 0.05
                            }
                        })
                        .collect();
                    if !is_zero && r >= 2 {
                        for j in 0..c {
                            orth[j] *= 1e-5; // tiny row 0
                            orth[c + j] = 0.0; // exact-zero row 1
                        }
                    }
                    let rv0: Vec<f32> = (0..r).map(|i| ((i % 7) as f32) * 1e-5).collect();
                    let rms_scale = 0.2_f32 * (r.max(c) as f32).sqrt();

                    // Exact FP64 reference matching `normuon_row_stats_kernel` & `[3/4]`
                    let mut rv_ref = vec![0.0_f64; r];
                    let mut row_scale = vec![0.0_f64; r];
                    let mut before_sq = 0.0_f64;
                    let mut after_sq = 0.0_f64;
                    for ri in 0..r {
                        let mut sq = 0.0_f64;
                        for ci in 0..c {
                            let x = f64::from(orth[ri * c + ci]) * f64::from(rms_scale);
                            sq += x * x;
                        }
                        before_sq += sq;
                        let mean_sq = sq / (c as f64);
                        let v_new = f64::from(b2) * f64::from(rv0[ri]) + (1.0 - f64::from(b2)) * mean_sq;
                        rv_ref[ri] = v_new;
                        let v_hat = v_new / f64::from(bc2_row);
                        let rs = 1.0 / (v_hat.sqrt() + f64::from(eps));
                        row_scale[ri] = rs;
                        after_sq += sq * rs * rs;
                    }
                    let ratio = before_sq.sqrt().max(f64::from(eps))
                        / after_sq.sqrt().max(f64::from(eps));
                    let mut w_ref = vec![0.0_f64; n];
                    for ri in 0..r {
                        let mult = f64::from(lr) * f64::from(rms_scale) * ratio * row_scale[ri];
                        for ci in 0..c {
                            let idx = ri * c + ci;
                            w_ref[idx] = f64::from(w0[idx]) * f64::from(decay_mul)
                                - mult * f64::from(orth[idx]);
                        }
                    }

                    let res_t = upload_bf16_residual_u32(&w0, &dev);
                    let orth_t = Tensor::<1>::from_data(TensorData::new(orth, [n]), &dev);
                    let rv_t = Tensor::<1>::from_data(TensorData::new(rv0, [r]), &dev);
                    let p_t = upload_f32_1d(&w0, &dev, DType::BF16);
                    let (res_n, rv_n, p_n) = fused_normuon_post_bf16res_tensor(
                        res_t, orth_t, rv_t, p_t, r, c, rms_scale, b2, bc2_row, eps, decay_mul, lr,
                    );
                    let p_data = p_n.into_data();
                    let w_got = decode_bf16_residual_data(&p_data, res_n.into_data(), n);
                    let rv_got: Vec<f32> = rv_n.into_data().try_to_vec().unwrap();
                    let mut max_dw = 0.0_f64;
                    let mut max_drv = 0.0_f64;
                    for i in 0..n {
                        if !w_got[i].is_finite() {
                            bail!("bf16res NorMuon kernel produced non-finite weight on {label}");
                        }
                        max_dw = max_dw.max((f64::from(w_got[i]) - w_ref[i]).abs());
                    }
                    for i in 0..r {
                        if !rv_got[i].is_finite() {
                            bail!("bf16res NorMuon kernel produced non-finite row_v on {label}");
                        }
                        max_drv = max_drv.max((f64::from(rv_got[i]) - rv_ref[i]).abs());
                    }
                    println!("BF16Res NorMuon {label:<20} | max_dW={max_dw:.2e} max_dRV={max_drv:.2e}");
                    if max_dw > 5e-5 || max_drv > 5e-5 {
                        bail!("BF16Res NorMuon kernel parity FAILED on {label}: max_dW={max_dw:.2e} max_dRV={max_drv:.2e}");
                    }
                }

                // 5b. Composed 3-step `4352x1536` GPU `Bf16Residual8Bit` NorMuon vs FP32 HostAdamW
                {
                    let (r, c) = (4352usize, 1536usize);
                    let n = r * c;
                    let name = "core_blocks.0.down_proj.weight";
                    let w0: Vec<f32> = (0..n)
                        .map(|i| (((i * 37 + 11) % 997) as f32 / 997.0 - 0.5) * 0.04)
                        .collect();
                    let cfg = HostAdamWConfig {
                        mode: HostOptimMode::NorMuon,
                        lr: 1e-3,
                        muon_lr: 0.01,
                        muon_weight_decay: 0.01,
                        grad_clip_norm: 0.0,
                        ..Default::default()
                    };
                    let mut host = HostAdamW::new(cfg);
                    host.register_with_shape(name.into(), w0.clone(), Some((r, c)));
                    let mut gpu8 = GpuAdamW::with_mode(cfg, GpuAdamWMode::Bf16Residual8Bit);
                    let mut gpu_params = BTreeMap::new();
                    gpu_params.insert(name.to_owned(), upload_f32_1d(&w0, &dev, DType::BF16));
                    gpu8.register_bf16_residual_with_shape(
                        name.into(),
                        n,
                        upload_bf16_residual_u32(&w0, &dev),
                        Some((r, c)),
                        &dev,
                    );
                    for s in 1..=3usize {
                        let mut g: Vec<f32> = (0..n)
                            .map(|i| (((i * (13 + s * 7) + 5) % 1009) as f32 / 1009.0 - 0.5) * 0.02)
                            .collect();
                        for j in 0..c {
                            g[j] *= 1e-5; // tiny row 0
                            g[c + j] = 0.0; // exact-zero row 1
                        }
                        host.accumulate(name, &g);
                        let mut gpu_grads = BTreeMap::new();
                        gpu_grads.insert(name.to_owned(), upload_f32_1d(&g, &dev, DType::BF16));
                        let _ = host.step(1.0);
                        let (gn, nf) = gpu8.grad_norm_and_finite(&gpu_grads, 1.0);
                        if nf {
                            bail!("BF16Res NorMuon 4352x1536 step {s} non-finite grad norm");
                        }
                        gpu8.step(&mut gpu_grads, &mut gpu_params, 1.0, gn, None);
                    }
                    let packed_words = gpu8.slots[name].mv_packed.as_ref().unwrap().dims()[0];
                    if packed_words != n.div_ceil(4) {
                        bail!("Expected 1.0 B/param m_packed ({}), got {packed_words}", n.div_ceil(4));
                    }
                    let g_w = &gpu8.export_master_weights(&gpu_params)[name];
                    let h_w = &host.slots[name].master;
                    let (mut dot, mut hsq, mut gsq, mut r1_drift) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for i in 0..n {
                        let dh = f64::from(h_w[i] - w0[i]);
                        let dg = f64::from(g_w[i] - w0[i]);
                        dot += dh * dg;
                        hsq += dh * dh;
                        gsq += dg * dg;
                        if i >= c && i < 2 * c {
                            r1_drift = r1_drift.max((dg - dh).abs());
                        }
                    }
                    let cos = dot / (hsq.sqrt() * gsq.sqrt()).max(1e-18);
                    println!(
                        "Composed 3-step 4352x1536 | label={} m_packed_words={} (1.0 B/p) cos={cos:.6} row1_drift={r1_drift:.2e}",
                        gpu8.label(),
                        packed_words
                    );
                    if !cos.is_finite() || cos < 0.995 || r1_drift > 1e-5 {
                        bail!("Composed 3-step 4352x1536 Bf16Residual8Bit NorMuon FAILED: cos={cos:.6} row1_drift={r1_drift:.2e}");
                    }
                }

                // 5c. Live 6-step GPU training convergence parity: `gpu-normuon-fp32` vs `gpu-normuon-8bit-bf16res`
                // (Astra `#012` Sec 2-3: distinct changing batches per step, explicit finiteness, and
                // FULL key coverage including `engram.table.weight`!)
                {
                    let mut spec = ModelSpec::tiny_v1_7_oracle();
                    spec.name = "crowd-v1.8-tiny-b1-parity".into();
                    spec.gqa_output_gate = true;
                    spec.core_gqa_layers = Some(vec![1]);
                    let (w_init, eg_init) = init_deterministic(&spec, 42);
                    let mut w_init_full = w_init.clone();
                    if let Some(eg) = &eg_init {
                        w_init_full.insert("engram.table.weight".into(), eg.clone());
                    }

                    let run_6_steps = |vram_gb: f64, want_label: &str| -> Result<(Vec<f32>, BTreeMap<String, Vec<f32>>)> {
                        let vlim = (vram_gb * 1024.0 * 1024.0 * 1024.0) as u64;
                        let (d_i, c_i) = cg_model_burn::open_device(device, PrecisionMode::Bf16, Some(vlim))?;
                        let b_i = VramBudgetPlanner::plan(&spec, vlim, c_i.active_precision, 2, 64);
                        let mut eng = BurnComputeEngine::from_weights(
                            spec.clone(),
                            d_i,
                            c_i,
                            b_i,
                            w_init.clone(),
                            eg_init.clone(),
                        )?;
                        eng.set_optimizer_mode(HostOptimMode::NorMuon, None, None);
                        if eng.optimizer_mode_label() != want_label {
                            bail!("Expected optimizer label '{want_label}', got '{}'", eng.optimizer_mode_label());
                        }
                        let mut losses = Vec::new();
                        for step_idx in 0..6usize {
                            let tokens: Vec<i64> = (0..2 * (64 + 1))
                                .map(|i| (((i + step_idx * 131) * 7919 + 17) % spec.vocab_size) as i64)
                                .collect();
                            eng.zero_grads();
                            let rep = eng.forward_backward_microbatch(&tokens, 2, 64)?;
                            if !rep.total_loss.is_finite() {
                                bail!("Non-finite loss on {want_label} step {}", step_idx + 1);
                            }
                            losses.push(rep.total_loss);
                            let orep = eng.optimizer_step(1.0)?;
                            if orep.skipped_overflow {
                                bail!("Unexpected overflow in {want_label} 6-step parity");
                            }
                        }
                        Ok((losses, eng.export_master_weights()))
                    };

                    let (l_fp32, w_fp32) = run_6_steps(28.0, "gpu-normuon-fp32")?;
                    let (l_q8, w_q8) = run_6_steps(12.0, "gpu-normuon-8bit-bf16res")?;
                    if w_fp32.len() != w_init_full.len() || w_q8.len() != w_init_full.len() {
                        bail!("Exported key count mismatch in 6-step parity (missing engram?)");
                    }
                    let (mut dot, mut s1, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for (k, v0) in &w_init_full {
                        let v1 = &w_fp32[k];
                        let v2 = &w_q8[k];
                        for i in 0..v0.len() {
                            let d1 = f64::from(v1[i] - v0[i]);
                            let d2 = f64::from(v2[i] - v0[i]);
                            dot += d1 * d2;
                            s1 += d1 * d1;
                            s2 += d2 * d2;
                        }
                    }
                    let delta_cos = dot / (s1.sqrt() * s2.sqrt()).max(1e-18);
                    let loss_diff = (l_fp32[5] - l_q8[5]).abs();
                    println!(
                        "Live 6-step v1.8 parity | keys={} fp32({:.4}->{:.4}) vs bf16res8({:.4}->{:.4}) | dLoss={:.4} delta_cos={:.6}",
                        w_init_full.len(), l_fp32[0], l_fp32[5], l_q8[0], l_q8[5], loss_diff, delta_cos
                    );
                    if !delta_cos.is_finite() || delta_cos < 0.985 || loss_diff > 0.05 {
                        bail!(
                            "Live 6-step v1.8 gpu-normuon-8bit-bf16res parity FAILED: l_fp32={:?} l_q8={:?} cos={delta_cos:.6}",
                            l_fp32, l_q8
                        );
                    }
                }
            }
            println!("ALL_DIAG_V18_GATES_PASS");
        }
        Command::Diag { device, dtype } => {
            use cg_model_burn::burn::tensor::{DType, Int, Tensor, TensorData};
            use cg_model_burn::{
                backend::burn_dtype,
                cache::{download_f32, upload_f32_1d},
                kernels::{
                    fused_attn::{fused_flash_attn_bwd_cubecl, fused_flash_attn_fwd_cubecl},
                    fused_block_ops::{
                        fused_interleaved_rope, fused_rmsnorm_bwd, fused_rmsnorm_fwd,
                        fused_swiglu_bwd, fused_swiglu_fwd,
                    },
                    fused_ce::fused_chunk_ce_fwd_bwd,
                    fused_deltanet::{fused_chunkwise_wy_bwd, fused_chunkwise_wy_fwd},
                    native_blas::{fast_matmul_2d, native_blas_diag_summary},
                },
            };

            let (dev, caps) = cg_model_burn::open_device(device, dtype, Some(28 * 1024 * 1024 * 1024))?;
            let dt = burn_dtype(caps.active_precision);
            eprintln!("[diag] device={:?} dt={dt:?}", caps);
            eprintln!("[diag:blas] {}", native_blas_diag_summary(&caps.backend));
            eprintln!("[diag] [1/6] GEMM accuracy, determinism & TFLOPS (6 v1.7 shapes)...");

            // 1. Test GEMM accuracy & determinism across v1.7 shapes (NN, NT, TN)
            for &(m, k, n, trans_a, trans_b, label) in &[
                (32usize, 64usize, 32usize, false, false, "tiny_NN_32x64x32"),
                (512, 1536, 1536, false, true, "qproj_NT_512x1536x1536"),
                (512, 1536, 4352, false, true, "gate_NT_512x1536x4352"),
                (1536, 512, 4352, true, false, "dgate_TN_1536x512x4352"),
                (512, 4352, 1536, false, false, "dx_NN_512x4352x1536"),
                (512, 1536, 65536, false, true, "lmhead_NT_512x1536x65536"),
            ] {
                let a_rows = if trans_a { k } else { m };
                let a_cols = if trans_a { m } else { k };
                let b_rows = if trans_b { n } else { k };
                let b_cols = if trans_b { k } else { n };

                let a_cpu: Vec<f32> = (0..a_rows * a_cols)
                    .map(|i| (((i * 131 + 7) % 1009) as f32 / 1009.0 - 0.5) * 0.1)
                    .collect();
                let b_cpu: Vec<f32> = (0..b_rows * b_cols)
                    .map(|i| (((i * 257 + 13) % 1013) as f32 / 1013.0 - 0.5) * 0.1)
                    .collect();

                let a_gpu = upload_f32_1d(&a_cpu, &dev, dt).reshape([a_rows, a_cols]);
                let b_gpu = upload_f32_1d(&b_cpu, &dev, dt).reshape([b_rows, b_cols]);

                let run_once = || -> Vec<f32> {
                    let aa = if trans_a { a_gpu.clone().transpose() } else { a_gpu.clone() };
                    let bb = if trans_b { b_gpu.clone().transpose() } else { b_gpu.clone() };
                    download_f32(fast_matmul_2d(aa, bb))
                };
                let g1 = run_once();
                let g2 = run_once();
                // Timed 20-iter TFLOPS microbenchmark
                let t_g = Instant::now();
                let mut last_t = None;
                for _ in 0..20 {
                    let aa = if trans_a { a_gpu.clone().transpose() } else { a_gpu.clone() };
                    let bb = if trans_b { b_gpu.clone().transpose() } else { b_gpu.clone() };
                    last_t = Some(fast_matmul_2d(aa, bb));
                }
                let _ = download_f32(last_t.unwrap().narrow(0, 0, 1).narrow(1, 0, 1));
                let ms = t_g.elapsed().as_secs_f64() * 1000.0 / 20.0;
                let tflops = (2.0 * (m as f64) * (k as f64) * (n as f64)) / (ms * 1e9);
                let mut det_max = 0.0_f32;
                let mut nf = 0usize;
                for (&x, &y) in g1.iter().zip(g2.iter()) {
                    if !x.is_finite() || !y.is_finite() {
                        nf += 1;
                    } else {
                        det_max = det_max.max((x - y).abs());
                    }
                }
                // Check 64 sample elements against exact CPU dot product
                let mut err_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for s in 0..64usize {
                    let r = (s * 17) % m;
                    let c = (s * 31) % n;
                    let mut acc = 0.0_f64;
                    for p in 0..k {
                        let av = if trans_a { a_cpu[p * m + r] } else { a_cpu[r * k + p] };
                        let bv = if trans_b { b_cpu[c * k + p] } else { b_cpu[p * n + c] };
                        acc += f64::from(av) * f64::from(bv);
                    }
                    let got = f64::from(g1[r * n + c]);
                    err_sq += (got - acc) * (got - acc);
                    ref_sq += acc * acc;
                }
                let rel = (err_sq / ref_sq.max(1e-12)).sqrt();
                eprintln!(
                    "[diag:gemm] {label:<28} rel_l2={rel:.5e} det_max={det_max:.5e} non_finite={nf} ms={ms:.3} tflops={tflops:.1}"
                );
            }

            // 2. Test RMSNorm fwd+bwd at (512, 1536) and (8192, 96)
            eprintln!("[diag] [2/6] Fused RMSNorm fwd+bwd determinism & accuracy...");
            for &(n, d, label) in &[(512usize, 1536usize, "rmsnorm_512x1536"), (8192, 96, "rmsnorm_8192x96")] {
                let x_cpu: Vec<f32> = (0..n * d).map(|i| (((i * 73 + 5) % 997) as f32 / 997.0 - 0.5) * 2.0).collect();
                let g_cpu: Vec<f32> = (0..d).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
                let dy_cpu: Vec<f32> = (0..n * d).map(|i| (((i * 41 + 11) % 991) as f32 / 991.0 - 0.5) * 0.2).collect();

                let x_g = upload_f32_1d(&x_cpu, &dev, DType::F32).reshape([n, d]);
                let g_g = upload_f32_1d(&g_cpu, &dev, DType::F32);
                let dy_g = upload_f32_1d(&dy_cpu, &dev, dt).reshape([n, d]);

                let (y1, inv1) = fused_rmsnorm_fwd(x_g.clone(), g_g.clone(), 1e-6, dt);
                let (y2, _inv2) = fused_rmsnorm_fwd(x_g.clone(), g_g.clone(), 1e-6, dt);
                let y1_v = download_f32(y1);
                let y2_v = download_f32(y2);
                let det_y = y1_v.iter().zip(y2_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);

                let (dx1, dg1) = fused_rmsnorm_bwd(dy_g.clone(), x_g.clone(), inv1.clone(), g_g.clone());
                let (dx2, dg2) = fused_rmsnorm_bwd(dy_g, x_g, inv1, g_g);
                let dx1_v = download_f32(dx1);
                let dx2_v = download_f32(dx2);
                let dg1_v = download_f32(dg1);
                let dg2_v = download_f32(dg2);
                let det_dx = dx1_v.iter().zip(dx2_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dg = dg1_v.iter().zip(dg2_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);

                // CPU reference check on first 16 rows
                let mut ref_y = vec![0.0_f32; 16 * d];
                for r in 0..16 {
                    let ms: f32 = x_cpu[r * d..(r + 1) * d].iter().map(|v| v * v).sum::<f32>() / d as f32;
                    let inv = 1.0 / (ms + 1e-6).sqrt();
                    for c in 0..d {
                        ref_y[r * d + c] = x_cpu[r * d + c] * inv * g_cpu[c];
                    }
                }
                let rel_y = rel_l2(&y1_v[..16 * d], &ref_y);
                eprintln!("[diag:norm] {label:<20} rel_y={rel_y:.5e} det_y={det_y:.5e} det_dx={det_dx:.5e} det_dg={det_dg:.5e}");
            }

            // 3. Test SwiGLU + RoPE + FlashAttn + FusedCE determinism & accuracy
            eprintln!("[diag] [3/6] Fused SwiGLU & GQA FlashAttention + RoPE...");
            {
                let (n, m) = (512usize, 4352usize);
                let g_v: Vec<f32> = (0..n * m).map(|i| (((i * 37) % 503) as f32 / 503.0 - 0.5) * 2.0).collect();
                let u_v: Vec<f32> = (0..n * m).map(|i| (((i * 59) % 509) as f32 / 509.0 - 0.5) * 2.0).collect();
                let da_v: Vec<f32> = (0..n * m).map(|i| (((i * 83) % 521) as f32 / 521.0 - 0.5) * 0.2).collect();
                let g_t = upload_f32_1d(&g_v, &dev, dt).reshape([n, m]);
                let u_t = upload_f32_1d(&u_v, &dev, dt).reshape([n, m]);
                let da_t = upload_f32_1d(&da_v, &dev, dt).reshape([n, m]);
                let o1 = download_f32(fused_swiglu_fwd(g_t.clone(), u_t.clone()));
                let o2 = download_f32(fused_swiglu_fwd(g_t.clone(), u_t.clone()));
                let (dg1, du1) = fused_swiglu_bwd(g_t.clone(), u_t.clone(), da_t.clone());
                let (dg2, du2) = fused_swiglu_bwd(g_t, u_t, da_t);
                let det_o = o1.iter().zip(o2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dg = download_f32(dg1).iter().zip(download_f32(dg2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_du = download_f32(du1).iter().zip(download_f32(du2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                eprintln!("[diag:swiglu] det_o={det_o:.5e} det_dg={det_dg:.5e} det_du={det_du:.5e}");
            }
            {
                let (b, nh, nk, t, hd) = (1usize, 16usize, 4usize, 512usize, 96usize);
                let q_v: Vec<f32> = (0..b * nh * t * hd).map(|i| (((i * 29) % 499) as f32 / 499.0 - 0.5) * 0.5).collect();
                let k_v: Vec<f32> = (0..b * nk * t * hd).map(|i| (((i * 43) % 491) as f32 / 491.0 - 0.5) * 0.5).collect();
                let v_v: Vec<f32> = (0..b * nk * t * hd).map(|i| (((i * 61) % 487) as f32 / 487.0 - 0.5) * 0.5).collect();
                let do_v: Vec<f32> = (0..b * nh * t * hd).map(|i| (((i * 71) % 479) as f32 / 479.0 - 0.5) * 0.1).collect();
                let q = upload_f32_1d(&q_v, &dev, DType::F32).reshape([b * nh, t, hd]);
                let k = upload_f32_1d(&k_v, &dev, DType::F32).reshape([b * nk, t, hd]);
                let v = upload_f32_1d(&v_v, &dev, DType::F32).reshape([b * nk, t, hd]);
                let d_o = upload_f32_1d(&do_v, &dev, DType::F32).reshape([b * nh, t, hd]);
                let (o1, s1) = fused_flash_attn_fwd_cubecl(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    nh,
                    nk,
                    512,
                    dt,
                    true,
                );
                let (o2, s2) = fused_flash_attn_fwd_cubecl(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    nh,
                    nk,
                    512,
                    dt,
                    true,
                );
                let o1_v = download_f32(o1);
                let o2_v = download_f32(o2);
                let det_o = o1_v.iter().zip(o2_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let (dq1, dk1, dv1) =
                    fused_flash_attn_bwd_cubecl(d_o.clone(), s1.unwrap(), 1.0);
                let (dq2, dk2, dv2) =
                    fused_flash_attn_bwd_cubecl(d_o, s2.unwrap(), 1.0);
                let dq1_v = download_f32(dq1);
                let dk1_v = download_f32(dk1);
                let dv1_v = download_f32(dv1);
                let det_dq = dq1_v.iter().zip(download_f32(dq2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dk = dk1_v.iter().zip(download_f32(dk2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dv = dv1_v.iter().zip(download_f32(dv2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let max_dq = dq1_v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let max_dk = dk1_v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let max_dv = dv1_v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let cos = upload_f32_1d(&vec![1.0; t * hd / 2], &dev, DType::F32).reshape([t, hd / 2]);
                let sin = upload_f32_1d(&vec![0.0; t * hd / 2], &dev, DType::F32).reshape([t, hd / 2]);
                let r1 = download_f32(fused_interleaved_rope(q.clone(), cos, sin, false));
                let rel_rope = rel_l2(&r1, &q_v);
                eprintln!("[diag:attn] det_o={det_o:.5e} det_dq={det_dq:.5e} det_dk={det_dk:.5e} det_dv={det_dv:.5e} max_dq={max_dq:.3e} max_dk={max_dk:.3e} max_dv={max_dv:.3e} rel_rope={rel_rope:.3e}");

                // Optional cuDNN 9 vs CubeCL GQA parity check on NVIDIA Ampere/Ada/Hopper/Blackwell (CROWDGPT_ATTN=cudnn)
                #[cfg(feature = "cuda")]
                {
                    let scale = (hd as f32).sqrt().recip();
                    let q_c = q.cast(dt);
                    let k_c = k.cast(dt);
                    let v_c = v.cast(dt);
                    let do_c = upload_f32_1d(&do_v, &dev, dt).reshape([b * nh, t, hd]);
                    if let Some((o_cd, lse_cd)) = cg_model_burn::kernels::cudnn_sdpa::try_cudnn_sdpa_fwd(
                        q_c.clone(),
                        k_c.clone(),
                        v_c.clone(),
                        nh,
                        nk,
                        scale,
                    ) {
                        let rel_o_cd = rel_l2(&download_f32(o_cd.clone()), &o1_v);
                        if let Some((dq_cd, dk_cd, dv_cd)) = cg_model_burn::kernels::cudnn_sdpa::try_cudnn_sdpa_bwd(
                            q_c,
                            k_c,
                            v_c,
                            o_cd,
                            do_c,
                            lse_cd,
                            nh,
                            nk,
                            scale,
                        ) {
                            let dq_cd_v = download_f32(dq_cd);
                            let dk_cd_v = download_f32(dk_cd);
                            let dv_cd_v = download_f32(dv_cd);
                            let nf_cd = dq_cd_v.iter().chain(dk_cd_v.iter()).chain(dv_cd_v.iter()).filter(|x| !x.is_finite()).count();
                            let rel_dq_cd = rel_l2(&dq_cd_v, &dq1_v);
                            let rel_dk_cd = rel_l2(&dk_cd_v, &dk1_v);
                            let rel_dv_cd = rel_l2(&dv_cd_v, &dv1_v);
                            eprintln!(
                                "[diag:cudnn9-gqa] ver={:?} rel_o={rel_o_cd:.4e} rel_dq={rel_dq_cd:.4e} rel_dk={rel_dk_cd:.4e} rel_dv={rel_dv_cd:.4e} non_finite={nf_cd}",
                                cg_model_burn::kernels::cudnn_sdpa::cudnn_version()
                            );
                        } else {
                            eprintln!(
                                "[diag:cudnn9-gqa] ver={:?} fwd rel_o={rel_o_cd:.4e}, bwd fell back to CubeCL",
                                cg_model_burn::kernels::cudnn_sdpa::cudnn_version()
                            );
                        }
                    } else {
                        eprintln!(
                            "[diag:cudnn9-gqa] skipped (cudnn_ver={:?}, dt={dt:?}, CROWDGPT_ATTN={:?})",
                            cg_model_burn::kernels::cudnn_sdpa::cudnn_version(),
                            std::env::var("CROWDGPT_ATTN").ok()
                        );
                    }
                }
            }
            eprintln!("[diag] [4/6] Fused Chunked Cross-Entropy (vocab=65536)...");
            {
                let (n, d, v) = (512usize, 1536usize, 65536usize);
                let h_v: Vec<f32> = (0..n * d).map(|i| (((i * 19) % 467) as f32 / 467.0 - 0.5) * 0.5).collect();
                let w_v: Vec<f32> = (0..v * d).map(|i| (((i * 23) % 463) as f32 / 463.0 - 0.5) * 0.05).collect();
                let lbl: Vec<i64> = (0..n).map(|i| ((i * 7919 + 17) % v) as i64).collect();
                let h_t = upload_f32_1d(&h_v, &dev, DType::F32).reshape([n, d]);
                let w_t = upload_f32_1d(&w_v, &dev, dt).reshape([v, d]);
                let l_t = Tensor::<1, Int>::from_data(TensorData::new(lbl, [n]), &dev);
                let (o1, n1, dh1, dw1) = fused_chunk_ce_fwd_bwd(h_t.clone(), w_t.clone(), l_t.clone(), 1e-4, dt, 1.0);
                let (o2, n2, dh2, dw2) = fused_chunk_ce_fwd_bwd(h_t, w_t, l_t, 1e-4, dt, 1.0);
                let o1s = download_f32(o1)[0] / n as f32;
                let o2s = download_f32(o2)[0] / n as f32;
                let n1s = download_f32(n1)[0] / n as f32;
                let n2s = download_f32(n2)[0] / n as f32;
                let dh1_v = download_f32(dh1);
                let dw1_v = download_f32(dw1);
                let det_dh = dh1_v.iter().zip(download_f32(dh2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dw = dw1_v.iter().zip(download_f32(dw2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let max_dh = dh1_v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                let max_dw = dw1_v.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                eprintln!("[diag:ce] obj=({o1s:.6}, {o2s:.6}) nll=({n1s:.6}, {n2s:.6}) det_dh={det_dh:.5e} det_dw={det_dw:.5e} max_dh={max_dh:.3e} max_dw={max_dw:.3e}");
            }
            eprintln!("[diag] [5/6] Fused Chunkwise DeltaNet WY fwd+bwd...");
            {
                let (bh, t, hd, cs) = (16usize, 512usize, 96usize, 64usize);
                let q_v: Vec<f32> = (0..bh * t * hd).map(|i| (((i * 29) % 499) as f32 / 499.0 - 0.5) * 0.2).collect();
                let k_v: Vec<f32> = (0..bh * t * hd).map(|i| (((i * 43) % 491) as f32 / 491.0 - 0.5) * 0.2).collect();
                let v_v: Vec<f32> = (0..bh * t * hd).map(|i| (((i * 61) % 487) as f32 / 487.0 - 0.5) * 0.2).collect();
                let la_v: Vec<f32> = (0..bh * t).map(|i| -0.05 - ((i * 17) % 100) as f32 * 0.002).collect();
                let bt_v: Vec<f32> = (0..bh * t).map(|i| 0.1 + ((i * 31) % 100) as f32 * 0.004).collect();
                let dy_v: Vec<f32> = (0..bh * t * hd).map(|i| (((i * 71) % 479) as f32 / 479.0 - 0.5) * 0.1).collect();
                let q = upload_f32_1d(&q_v, &dev, DType::F32).reshape([bh, t, hd]);
                let k = upload_f32_1d(&k_v, &dev, DType::F32).reshape([bh, t, hd]);
                let v = upload_f32_1d(&v_v, &dev, DType::F32).reshape([bh, t, hd]);
                let la = upload_f32_1d(&la_v, &dev, DType::F32).reshape([bh, t, 1]);
                let bt = upload_f32_1d(&bt_v, &dev, DType::F32).reshape([bh, t, 1]);
                let dy = upload_f32_1d(&dy_v, &dev, DType::F32).reshape([bh, t, hd]);
                let (y1, s1) = fused_chunkwise_wy_fwd(q.clone(), k.clone(), v.clone(), la.clone(), bt.clone(), cs, dt, true);
                let (y2, s2) = fused_chunkwise_wy_fwd(q, k, v, la, bt, cs, dt, true);
                let y1_v = download_f32(y1);
                let y2_v = download_f32(y2);
                let det_y = y1_v.iter().zip(y2_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let (dq1, dk1, dv1, dla1, dbt1) = fused_chunkwise_wy_bwd(dy.clone(), s1.unwrap(), 1.0);
                let (dq2, dk2, dv2, dla2, dbt2) = fused_chunkwise_wy_bwd(dy, s2.unwrap(), 1.0);
                let det_dq = download_f32(dq1).iter().zip(download_f32(dq2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dk = download_f32(dk1).iter().zip(download_f32(dk2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dv = download_f32(dv1).iter().zip(download_f32(dv2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dla = download_f32(dla1).iter().zip(download_f32(dla2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let det_dbt = download_f32(dbt1).iter().zip(download_f32(dbt2).iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let nf_y = y1_v.iter().filter(|x| !x.is_finite()).count();
                eprintln!("[diag:dn] det_y={det_y:.5e} nf_y={nf_y} det_dq={det_dq:.5e} det_dk={det_dk:.5e} det_dv={det_dv:.5e} det_dla={det_dla:.5e} det_dbt={det_dbt:.5e}");
            }
            eprintln!("[diag] [6/6] All diagnostics complete.");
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
            accum,
            no_deltanet,
            ce_chunk,
            ckpt_stages,
            attn_tile,
            disable_scaler,
            stream_flush_mb,
            grad_report,
            optim,
            optim_cycles,
        } => {
            let mut spec = preset_spec(&preset)?;
            if no_deltanet {
                spec.use_deltanet = false;
                spec.name = format!("{}-pure-gqa", spec.name);
            }
            if let Some(c) = ce_chunk {
                spec.chunked_ce_tokens = c;
            }
            let (vram_limit_bytes, vram_auto) =
                cg_model_burn::resolve_vram_limit_bytes(device, vram_limit_gb);
            let (stop_mon, peak_vram, base_vram) = spawn_vram_monitor(vram_sysfs.clone());

            let t_init = Instant::now();
            eprintln!(
                "[gate0] initializing {} on {:?} ({:?}, vram_budget={:.2} GiB {})...",
                spec.name,
                device,
                dtype,
                vram_limit_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                if vram_auto { "auto" } else { "explicit" },
            );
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
            let opt_mode = match optim.to_ascii_lowercase().as_str() {
                "adamw" => cg_engine::HostOptimMode::AdamW,
                "muon" => cg_engine::HostOptimMode::Muon,
                "normuon" => cg_engine::HostOptimMode::NorMuon,
                other => bail!("unknown --optim '{other}'; expected adamw, muon, or normuon"),
            };
            if opt_mode != cg_engine::HostOptimMode::AdamW {
                engine.set_optimizer_mode(opt_mode, None, None);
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
                eprintln!(
                    "[gate0] warmup {}/{warmup} start (batch={eff_batch}, seq_len={seq_len}, first run compiles GPU kernels)...",
                    w + 1
                );
                let rep = engine.forward_backward_microbatch(&tokens, eff_batch, seq_len)?;
                eprintln!(
                    "[gate0] warmup {}/{warmup} done: total={:.1}ms fwd={:.1}ms bwd={:.1}ms loss={:.4}",
                    w + 1,
                    rep.total_ms,
                    rep.forward_ms,
                    rep.backward_ms,
                    rep.total_loss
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
                let done_steps = s + 1;
                let rem_steps = steps.saturating_sub(done_steps);
                let eta_s = (t0.elapsed().as_secs_f64() / (done_steps as f64)) * (rem_steps as f64);
                eprintln!(
                    "[gate0] step {done_steps}/{steps}: total={:.1}ms fwd={:.1}ms bwd={:.1}ms tok/s={:.1} loss={:.4} aux={:.5} scale={:.1} eta=~{eta_s:.1}s",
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

            if grad_report {
                let scale_div = (steps as f64) * f64::from(engine.grad_scaler().scale());
                let grads = engine.download_gpu_grads_f32();
                let mut rows: Vec<(String, f64, f32, usize, usize)> = grads
                    .par_iter()
                    .map(|(name, v)| {
                        let mut sq = 0.0_f64;
                        let mut max_abs = 0.0_f32;
                        let mut non_finite = 0usize;
                        for &x in v {
                            if !x.is_finite() {
                                non_finite += 1;
                            } else {
                                let ax = x.abs();
                                if ax > max_abs {
                                    max_abs = ax;
                                }
                                let s = f64::from(x) / scale_div;
                                sq += s * s;
                            }
                        }
                        (name.clone(), sq.sqrt(), max_abs / (scale_div as f32), non_finite, v.len())
                    })
                    .collect();
                rows.sort_by(|a, b| {
                    b.3.cmp(&a.3)
                        .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
                });
                eprintln!("[grad_report] top-15 parameter grad norms (out of {}):", rows.len());
                for (name, norm, max_a, nf, len) in rows.iter().take(15) {
                    eprintln!(
                        "  {name:<48} norm={norm:.4e} max_abs={max_a:.4e} non_finite={nf} len={len}"
                    );
                }
            }

            let mut warm_optim_report = None;
            let optim_report = if include_optim || optim_cycles > 0 {
                let cold = engine.optimizer_step(1.0 / (steps as f32))?;
                // Run 1 extra micro-step + 2nd optimizer_step to measure steady-state warm optimizer
                // latency cleanly without one-time kernel JIT compilation overhead.
                let _ = engine.forward_backward_microbatch(&tokens, eff_batch, seq_len)?;
                warm_optim_report = Some(engine.optimizer_step(1.0)?);
                Some(cold)
            } else {
                None
            };
            let accum_n = accum.max(1);
            let mut true_cycle_ms: Option<f64> = None;
            let mut true_cycle_tok_s: Option<f64> = None;
            let mut true_cycle_ns_deltas: Vec<u64> = Vec::new();
            let mut skipped_overflow_cycles: usize = 0;
            if optim_cycles > 0 {
                engine.zero_grads();
                let t_cyc = Instant::now();
                for cyc in 0..optim_cycles {
                    let ns_before = engine.optimizer_ns_calls();
                    for _ in 0..accum_n {
                        let rep = engine.forward_backward_microbatch(&tokens, eff_batch, seq_len)?;
                        if !rep.total_loss.is_finite() {
                            bail!("cycle {} produced non-finite loss {}", cyc + 1, rep.total_loss);
                        }
                    }
                    let orep = engine.optimizer_step(1.0 / (accum_n as f32))?;
                    let ns_delta = engine.optimizer_ns_calls().saturating_sub(ns_before);
                    true_cycle_ns_deltas.push(ns_delta);
                    if orep.skipped_overflow || !orep.grad_norm.is_finite() {
                        skipped_overflow_cycles += 1;
                    }
                    eprintln!(
                        "[cycle {}/{optim_cycles}] accum={accum_n} opt_ms={:.1} sync_ms={:.1} skipped={} gnorm={:.4} ns_delta={ns_delta}",
                        cyc + 1,
                        orep.host_optim_ms,
                        orep.weight_sync_ms,
                        orep.skipped_overflow,
                        orep.grad_norm,
                    );
                    if orep.skipped_overflow {
                        bail!("Astra idea_015 guard: cycle {} skipped optimizer step on overflow!", cyc + 1);
                    }
                    if opt_mode != cg_engine::HostOptimMode::AdamW && ns_delta == 0 {
                        bail!("Astra idea_015 guard: cycle {} recorded 0 NS calls under {opt_mode:?}!", cyc + 1);
                    }
                }
                let cyc_elapsed = t_cyc.elapsed().as_secs_f64();
                let cyc_toks = (optim_cycles * accum_n * eff_batch * seq_len) as f64;
                true_cycle_ms = Some((cyc_elapsed / (optim_cycles as f64)) * 1000.0);
                true_cycle_tok_s = Some(cyc_toks / cyc_elapsed);
            }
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
            let warm_optim_total_ms = warm_optim_report
                .as_ref()
                .map(|r| r.host_optim_ms + r.weight_sync_ms);
            let amortized_ms_per_step =
                warm_optim_total_ms.map(|opt_ms| ms_per_step + opt_ms / (accum_n as f64));
            let amortized_tok_s = amortized_ms_per_step
                .map(|ams| ((eff_batch * seq_len) as f64) / (ams / 1000.0));

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "engine": "cg-model-burn-v2",
                    "preset": spec.name,
                    "core_params": spec.core_param_count(),
                    "engram_params": spec.engram_table_param_count(),
                    "capabilities": engine.capabilities(),
                    "budget_plan": engine.budget_plan(),
                    "optim_mode": engine.optimizer_mode_label(),
                    "max_cached_fused_blocks": engine.max_cached_fused_blocks(),
                    "grad_dtype": engine.grad_dtype_label(),
                    "init_ms": (init_ms * 10.0).round() / 10.0,
                    "batch": eff_batch,
                    "seq_len": seq_len,
                    "steps": steps,
                    "ms_per_step": (ms_per_step * 100.0).round() / 100.0,
                    "avg_forward_ms": ((sum_fwd / steps as f64) * 100.0).round() / 100.0,
                    "avg_backward_ms": ((sum_bwd / steps as f64) * 100.0).round() / 100.0,
                    "tok_s": (tok_s * 10.0).round() / 10.0,
                    "amortized_accum": accum_n,
                    "warm_optim_total_ms": warm_optim_total_ms.map(|v| (v * 100.0).round() / 100.0),
                    "amortized_ms_per_step": amortized_ms_per_step.map(|v| (v * 100.0).round() / 100.0),
                    "amortized_tok_s": amortized_tok_s.map(|v| (v * 10.0).round() / 10.0),
                    "optim_cycles": optim_cycles,
                    "skipped_overflow_cycles": skipped_overflow_cycles,
                    "true_cycle_ns_deltas": true_cycle_ns_deltas,
                    "true_cycle_ms": true_cycle_ms.map(|v| (v * 100.0).round() / 100.0),
                    "true_cycle_tok_s": true_cycle_tok_s.map(|v| (v * 10.0).round() / 10.0),
                    "peak_vram_abs_mib": abs_vram_mib.map(|v| (v * 10.0).round() / 10.0),
                    "peak_vram_delta_mib": delta_vram_mib.map(|v| (v * 10.0).round() / 10.0),
                    "last_loss": last_loss,
                    "last_aux_loss": last_aux,
                    "grad_scaler_enabled": engine.grad_scaler().is_enabled(),
                    "grad_scale": engine.grad_scaler().scale(),
                    "optimizer_step": optim_report,
                    "warm_optimizer_step": warm_optim_report,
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

            // Verify exact Crowd-v1.7 SPK3 control layout SHA-256 against canonical parameter order
            let (spk3_spans, spk3_ctrl_numel, spk3_sha256) = {
                use sha2::{Digest, Sha256};
                let layout = cg_model_burn::weights::parameter_layout(&spec);
                let mut pos: u32 = 0;
                let mut spans = 0usize;
                let mut ctrl_numel = 0usize;
                let mut h = Sha256::new();
                for (_name, numel, _is_1d) in &layout {
                    let n = *numel as u32;
                    if *numel <= 6144 {
                        h.update(pos.to_le_bytes());
                        h.update(n.to_le_bytes());
                        spans += 1;
                        ctrl_numel += *numel;
                    }
                    pos = pos.saturating_add(n);
                }
                let digest = h.finalize();
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                (spans, ctrl_numel, hex)
            };

            let mut pre_grad_norm = None;
            let pre_step = if verify_step {
                let rep = engine.forward_backward_microbatch(&tokens, batch, seq_len)?;
                let grads = engine.download_gpu_grads_f32();
                let scale = f64::from(engine.grad_scaler().scale().max(1.0));
                let sq: f64 = grads
                    .iter()
                    .filter(|(k, _)| k.as_str() != "engram.table.weight")
                    .map(|(_, v)| {
                        v.iter()
                            .map(|&g| {
                                let gu = f64::from(g) / scale;
                                gu * gu
                            })
                            .sum::<f64>()
                    })
                    .sum();
                pre_grad_norm = Some(sq.sqrt());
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
                    "spk3_control_spans": spk3_spans,
                    "spk3_control_numel": spk3_ctrl_numel,
                    "spk3_layout_sha256": spk3_sha256,
                    "spk3_v17_exact_match": spk3_sha256 == "4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab",
                    "load_ms": (load_ms * 10.0).round() / 10.0,
                    "export_ms": export_ms.map(|v| (v * 10.0).round() / 10.0),
                    "reload_ms": reload_ms.map(|v| (v * 10.0).round() / 10.0),
                    "pre_step": pre_step,
                    "pre_core_grad_norm": pre_grad_norm,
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
        Command::Spk3Bench { frac, out } => {
            use cg_codec::spk3::{
                SPK3_MODEL_PARAMS, decode_spk3, encode_spk3_flat, spk3_control_ranges_from_sizes,
            };
            let spec = ModelSpec::crowd_v1_7();
            let layout = cg_model_burn::weights::parameter_layout(&spec);
            let sizes: Vec<usize> = layout.iter().map(|(_, n, _)| *n).collect();
            let ranges = spk3_control_ranges_from_sizes(&sizes);

            let mut flat = vec![0.0_f32; SPK3_MODEL_PARAMS];
            flat.par_chunks_mut(65_536)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = ci * 65_536;
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        let idx = (base + j) as u64;
                        let h = idx.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let s = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                        let mag = ((h >> 40) as f32 / ((1u32 << 23) as f32)) * 0.01;
                        *slot = s * mag;
                    }
                });

            let t_enc = Instant::now();
            let (blob, stats) = encode_spk3_flat(&flat, &ranges, frac, None)?;
            let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

            let t_dec = Instant::now();
            let decoded = decode_spk3(&blob)?;
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            if let Some(p) = &out {
                fs::write(p, &blob).with_context(|| format!("writing {}", p.display()))?;
            }

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "status": "ok",
                    "model_params": SPK3_MODEL_PARAMS,
                    "control_spans": decoded.control_ranges.len(),
                    "control_params": decoded.controls.len(),
                    "spk2_chunks": stats.n_chunks,
                    "spk2_entries": stats.entries,
                    "spk2_quant_error": (stats.quant_error * 10_000.0).round() / 10_000.0,
                    "spk3_bytes": blob.len(),
                    "spk3_mib": ((blob.len() as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
                    "ratio_vs_bf16": (((SPK3_MODEL_PARAMS * 2) as f64 / blob.len() as f64) * 100.0).round() / 100.0,
                    "encode_ms": (encode_ms * 10.0).round() / 10.0,
                    "decode_ms": (decode_ms * 10.0).round() / 10.0,
                }))?
            );
        }
    }
    Ok(())
}
