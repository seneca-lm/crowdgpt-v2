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
    /// Little-endian u16, two consecutive 4097-token windows per microstep.
    #[arg(long)]
    windows: PathBuf,
    /// Fail if the engine falls back to a different profile.
    #[arg(long)]
    expect: String,
    #[arg(long, default_value_t = 40)]
    steps: usize,
    /// Create a new local reference file (~4 GB). Use the same input files for comparison.
    #[arg(long, conflicts_with = "compare")]
    write_reference: Option<PathBuf>,
    #[arg(long)]
    compare: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    const SEQ: usize = 4096;
    const BATCH: usize = 2;
    const ACCUM: usize = 8;
    const WIDTH: usize = BATCH * (SEQ + 1);
    let data = fs::read(&args.windows)?;
    ensure!(args.steps >= 16 && args.steps % ACCUM == 0 && args.steps <= data.len() / (2 * WIDTH));
    let tokens: Vec<i64> = data
        .chunks_exact(2)
        .take(args.steps * WIDTH)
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
        BATCH,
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
    ensure!(engine.r9700_profile_label() == args.expect);
    ensure!(plan.micro_batch == BATCH && engine.optimizer_mode_label() == "gpu-adamw-fp32");
    engine.set_optimizer_hparams(0.0004, 0.0004, 0.01, 1.0);
    engine.set_emb_shared_beta(0.1);
    let mut measured = 0.0;
    let mut ce = 0.0;
    for w in 0..args.steps / ACCUM {
        let start = Instant::now();
        engine.zero_grads();
        let mut losses = Vec::new();
        for m in 0..ACCUM {
            let i = w * ACCUM + m;
            let preview = i == 0 || (i + 1) % 10 == 0;
            engine.set_capture_preview(preview);
            let report = engine.forward_backward_microbatch(
                &tokens[i * WIDTH..(i + 1) * WIDTH],
                BATCH,
                SEQ,
            )?;
            if preview {
                engine.set_capture_preview(false);
                let _ = engine.take_preview_cards();
            }
            ensure!(
                report.tokens == BATCH * SEQ
                    && report.next_token_ce.is_finite()
                    && report.total_loss.is_finite()
            );
            ce += report.next_token_ce as f64;
            losses.push(report.next_token_ce);
        }
        let lr = 0.0004 * ((w + 1) as f32 / 10.0).min(1.0);
        engine.set_learning_rates(lr, lr);
        let opt = engine.optimizer_step(1.0 / ACCUM as f32)?;
        let seconds = start.elapsed().as_secs_f64();
        ensure!(!opt.skipped_overflow && opt.grad_norm.is_finite());
        if w > 0 {
            measured += seconds;
        }
        println!(
            "{}",
            json!({"end":(w+1)*ACCUM, "seconds":seconds, "ce":losses,
            "norm":opt.grad_norm, "tps":(BATCH*SEQ*ACCUM) as f64/seconds})
        );
    }
    println!(
        "{}",
        json!({"measured_tps":((args.steps-ACCUM)*BATCH*SEQ) as f64/measured,
        "mean_ce":ce/args.steps as f64, "steps":args.steps, "warmup":ACCUM})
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
