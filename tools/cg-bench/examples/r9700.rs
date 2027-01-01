//! Offline v1.7 profile comparison. No coordinator, credentials or uploads.
use anyhow::{Result, ensure};
use cg_engine::{BackendChoice, ComputeEngine, PrecisionMode};
use cg_model_burn::{BurnComputeEngine, load_v17_flat_blobs};
use cg_proto::ModelSpec;
use clap::Parser;
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    engram: PathBuf,
    /// Little-endian u16, consecutive 4097-token windows.
    #[arg(long)]
    windows: PathBuf,
    /// Fail if the engine falls back to a different profile.
    #[arg(long)]
    expect: Option<String>,
    /// Effective batch is always 16. This sets the number of simultaneous windows.
    #[arg(long, default_value_t = 2)]
    batch: usize,
    /// Compare local layouts in separate processes and save the fastest for this state directory.
    #[arg(long, conflicts_with_all = ["expect", "write_reference", "compare", "batch"])]
    tune: Option<PathBuf>,
    /// Number of reference B=2 steps, independent of the selected batch.
    #[arg(long, default_value_t = 40)]
    steps: usize,
    /// Create a new local reference file (~4 GB). Use the same input files for comparison.
    #[arg(long, conflicts_with = "compare")]
    write_reference: Option<PathBuf>,
    #[arg(long)]
    compare: Option<PathBuf>,
}

fn tune(args: &Args, state: &std::path::Path) -> Result<()> {
    use std::process::Command;
    let mut best = None;
    let mut baseline = None;
    for batch in [2, 1, 4, 8] {
        let mut cmd = Command::new(std::env::current_exe()?);
        if batch == 2 {
            cmd.arg("--expect").arg("ffn1024");
        }
        let run = cmd
            .arg("--model")
            .arg(&args.model)
            .arg("--engram")
            .arg(&args.engram)
            .arg("--windows")
            .arg(&args.windows)
            .arg("--steps")
            .arg(args.steps.to_string())
            .arg("--batch")
            .arg(batch.to_string())
            .output()?;
        if !run.status.success() {
            eprintln!(
                "Batch {batch} failed ({})",
                String::from_utf8_lossy(&run.stderr)
                    .lines()
                    .last()
                    .unwrap_or("worker exited")
            );
            ensure!(
                batch != 2,
                "baseline failed, keeping previous configuration"
            );
            continue;
        }
        let text = std::str::from_utf8(&run.stdout)?;
        let result: serde_json::Value = serde_json::from_str(
            text.lines()
                .last()
                .ok_or_else(|| anyhow::anyhow!("no output"))?,
        )?;
        let speed = result["measured_tps"].as_f64().unwrap_or_default();
        let loss = result["mean_ce"].as_f64().unwrap_or(f64::NAN);
        ensure!(speed.is_finite() && speed > 0. && loss.is_finite());
        let reference = *baseline.get_or_insert(loss);
        println!(
            "B={batch}, accum={}, {speed:.0} tok/s, CE={loss:.6}",
            16 / batch
        );
        if (reference - loss).abs() > 0.01 {
            eprintln!("Skipping B={batch}: CE differs from the reference");
            continue;
        }
        // Keep the baseline on small differences to avoid tuning to timing noise.
        if best.as_ref().is_none_or(|(prev, _)| speed > prev * 1.02) {
            best = Some((speed, result));
        }
    }
    let (_, choice) = best.ok_or_else(|| anyhow::anyhow!("no valid profile"))?;
    fs::create_dir_all(state)?;
    let tmp = state.join(format!("cohort-layout.{}.tmp", std::process::id()));
    let mut writer = File::create_new(&tmp)?;
    writer.write_all(&serde_json::to_vec_pretty(&choice)?)?;
    writer.sync_all()?;
    drop(writer);
    fs::rename(tmp, state.join("cohort-layout.json"))?;
    println!("Selected B={}", choice["batch"]);
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    const SEQ: usize = 4096;
    ensure!(args.steps >= 16 && args.steps % 8 == 0);
    if let Some(state) = &args.tune {
        return tune(&args, state);
    }
    let batch = args.batch;
    ensure!(matches!(batch, 1 | 2 | 4 | 8));
    let accum = 16 / batch;
    let width = batch * (SEQ + 1);
    let data = fs::read(&args.windows)?;
    ensure!(args.steps <= data.len() / (4 * (SEQ + 1)));
    let steps = args.steps * 2 / batch;
    let tokens: Vec<i64> = data
        .chunks_exact(2)
        .take(steps * width)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]) as i64)
        .collect();
    let device = BackendChoice::Rocm(0);
    cg_model_burn::init_persistent_kernel_cache(Some(std::path::Path::new("cubecl-cache")));
    let (limit, auto) = cg_model_burn::resolve_vram_limit_bytes(device, None);
    ensure!(auto && limit >= 31 << 30);
    let spec = ModelSpec::crowd_v1_7();
    let (mut original, engram) = load_v17_flat_blobs(&spec, &args.model, Some(&args.engram))?;
    let mut engine = BurnComputeEngine::from_host_weights(
        spec,
        original.clone(),
        engram.clone(),
        device,
        PrecisionMode::Bf16,
        limit,
        batch,
        SEQ,
    )?;
    original.insert("engram.table.weight".into(), engram.unwrap());
    engine.self_check()?;
    let plan = engine.budget_plan();
    println!(
        "{}",
        json!({"gpu":engine.capabilities().device_name, "budget":limit,
        "profile":engine.r9700_profile_label(), "blocks":engine.max_cached_fused_blocks(),
        "ffn":engine.saves_ffn_activations(), "ce_chunk":plan.ce_chunk_tokens,
        "optim":engine.optimizer_mode_label(), "grad":engine.grad_dtype_label(),
        "batch":plan.micro_batch, "seq":plan.seq_len})
    );
    if let Some(expected) = args.expect {
        ensure!(engine.r9700_profile_label() == expected);
    }
    ensure!(engine.capabilities().active_precision == PrecisionMode::Bf16);
    ensure!(
        plan.micro_batch == batch,
        "insufficient memory for requested batch"
    );
    ensure!(
        engine.optimizer_mode_label() == "gpu-adamw-fp32",
        "optimizer changed to {}, excluding from tuning",
        engine.optimizer_mode_label()
    );
    engine.set_optimizer_hparams(0.0004, 0.0004, 0.01, 1.0);
    engine.set_emb_shared_beta(0.1);
    let mut measured = 0.0;
    let mut ce = 0.0;
    for w in 0..steps / accum {
        let start = Instant::now();
        engine.zero_grads();
        let mut losses = Vec::new();
        for m in 0..accum {
            let i = w * accum + m;
            let preview = i == 0 || (i + 1) % 10 == 0;
            engine.set_capture_preview(preview);
            let report = engine.forward_backward_microbatch(
                &tokens[i * width..(i + 1) * width],
                batch,
                SEQ,
            )?;
            if preview {
                engine.set_capture_preview(false);
                let _ = engine.take_preview_cards();
            }
            ensure!(
                report.tokens == batch * SEQ
                    && report.next_token_ce.is_finite()
                    && report.total_loss.is_finite()
            );
            ce += report.next_token_ce as f64;
            losses.push(report.next_token_ce);
        }
        let lr = 0.0004 * ((w + 1) as f32 / 10.0).min(1.0);
        engine.set_learning_rates(lr, lr);
        let opt = engine.optimizer_step(1.0 / accum as f32)?;
        let seconds = start.elapsed().as_secs_f64();
        ensure!(!opt.skipped_overflow && opt.grad_norm.is_finite());
        if w > 0 {
            measured += seconds;
        }
        println!(
            "{}",
            json!({"end":(w+1)*accum, "seconds":seconds, "ce":losses,
            "norm":opt.grad_norm, "tps":(batch*SEQ*accum) as f64/seconds})
        );
    }
    println!(
        "{}",
        json!({"measured_tps":((steps-accum)*batch*SEQ) as f64/measured,
        "mean_ce":ce/steps as f64, "steps":steps, "warmup":accum,
        "batch":batch,"seq":SEQ,"version":env!("CARGO_PKG_VERSION"),"model":"crowd-v1.7-1b",
        "gpu":engine.capabilities().device_name,"budget":limit,"device":format!("{device:?}")})
    );
    if args.write_reference.is_none() && args.compare.is_none() {
        return Ok(());
    }

    let mut writer = args
        .write_reference
        .map(File::create_new)
        .transpose()?
        .map(BufWriter::new);
    let mut reader = args
        .compare
        .map(File::open)
        .transpose()?
        .map(BufReader::new);
    let mut dot = 0.0;
    let mut norm = 0.0;
    let mut ref_norm = 0.0;
    let mut sq_err = 0.0;
    let mut n = 0usize;
    let mut buf = vec![0u8; 65536];
    for (name, updated) in engine.export_master_weights() {
        let start = original.remove(&name).unwrap();
        ensure!(start.len() == updated.len());
        n += start.len();
        for (u, s) in updated.chunks(16384).zip(start.chunks(16384)) {
            let bytes = &mut buf[..u.len() * 4];
            if let Some(r) = &mut reader {
                r.read_exact(bytes)?;
            }
            for ((x, y), b) in u.iter().zip(s).zip(bytes.chunks_exact_mut(4)) {
                let d = x - y;
                ensure!(d.is_finite());
                if reader.is_some() {
                    let r = f32::from_le_bytes((&*b).try_into().unwrap()) as f64;
                    dot += r * d as f64;
                    ref_norm += r * r;
                    sq_err += (d as f64 - r).powi(2);
                } else {
                    b.copy_from_slice(&d.to_le_bytes());
                }
                norm += (d as f64).powi(2);
            }
            if let Some(w) = &mut writer {
                w.write_all(bytes)?;
            }
        }
    }
    ensure!(original.is_empty() && norm > 0.0);
    if let Some(mut w) = writer {
        w.flush()?;
    }
    if let Some(mut r) = reader {
        ensure!(r.read(&mut buf)? == 0 && ref_norm.is_finite() && ref_norm > 0.0);
        println!(
            "{}",
            json!({"parameters":n, "cosine":dot/(ref_norm*norm).sqrt(),
            "rel_l2":(sq_err/ref_norm).sqrt()})
        );
    } else {
        println!("{}", json!({"parameters":n, "norm":norm.sqrt()}));
    }
    Ok(())
}
