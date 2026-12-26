//! Pure-Rust FP64 Central Finite-Difference Gradcheck & Phase-1 Integration Test Suite.
//!
//! Verifies analytical gradients (Zero-Autodiff CubeCL kernels + MoE-FFN-Slot + Engram + MTP +
//! Loop-FiLM + Value-Residual) against independent central finite differences `(L(w+eps)-L(w-eps))/(2*eps)`
//! accumulated in FP64, plus dynamic FP16 `GradScaler` invariance/overflow recovery, Blueprint-C
//! `freeze_anchor` immutability, and HuggingFace `safetensors` checkpoint roundtrip equivalence.

use cg_engine::{BackendChoice, ComputeEngine, GradScaler, GradScalerConfig, PrecisionMode, VramBudgetPlanner};
use cg_model_burn::{BurnComputeEngine, SaveDType, open_device, weights::init_deterministic};
use cg_proto::{ModelSpec, MoeMode};
use std::collections::BTreeMap;

fn make_tokens(vocab: usize, batch: usize, seq_len: usize) -> Vec<i64> {
    (0..batch * (seq_len + 1))
        .map(|i| ((i * 37 + 11) % vocab) as i64)
        .collect()
}

/// Activates zero-initialized gates/FiLM/value-residual slightly so every branch carries strong,
/// non-degenerate gradient during finite-difference gradcheck.
fn activate_control_gates(core: &mut BTreeMap<String, Vec<f32>>) {
    if let Some(g) = core.get_mut("engram.gate") {
        g.fill(0.35);
    }
    for (k, v) in core.iter_mut() {
        if k.ends_with(".v_res_alpha") {
            v.fill(0.25);
        } else if k.ends_with(".loop_film_attn") || k.ends_with(".loop_film_mlp") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.08 * (((i as f32) * 0.31).sin());
            }
        } else if k == "loop_cond.loop_emb" {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.05 * (((i as f32) * 0.19).cos());
            }
        } else if k.ends_with(".moe.router.weight") {
            // Give router weights well-separated magnitudes so finite-difference `eps` never crosses a Top-K tie
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.65 * (((i as f32) * 1.17 + 0.3).sin());
            }
        }
    }
}

fn build_cpu_engine(
    spec: &ModelSpec,
    core: BTreeMap<String, Vec<f32>>,
    engram: Option<Vec<f32>>,
    batch: usize,
    seq_len: usize,
) -> BurnComputeEngine {
    let (dev, caps) = open_device(BackendChoice::Cpu, PrecisionMode::F32, Some(8 * 1024 * 1024 * 1024))
        .expect("open CPU Flex device");
    let budget = VramBudgetPlanner::plan(spec, 8 * 1024 * 1024 * 1024, caps.active_precision, batch, seq_len);
    BurnComputeEngine::from_weights(spec.clone(), dev, caps, budget, core, engram)
        .expect("build CPU BurnComputeEngine")
}

fn eval_total_loss_f64(
    spec: &ModelSpec,
    core: &BTreeMap<String, Vec<f32>>,
    engram: &Option<Vec<f32>>,
    tokens: &[i64],
    batch: usize,
    seq_len: usize,
) -> f64 {
    let mut eng = build_cpu_engine(spec, core.clone(), engram.clone(), batch, seq_len);
    let rep = eng
        .forward_backward_microbatch(tokens, batch, seq_len)
        .expect("eval forward_backward");
    f64::from(rep.total_loss)
}

/// Runs FP64 central finite-difference gradcheck on `(param_name, elem_idx)` probe points.
fn assert_fd_gradcheck(
    spec: &ModelSpec,
    mut core: BTreeMap<String, Vec<f32>>,
    mut engram: Option<Vec<f32>>,
    tokens: &[i64],
    batch: usize,
    seq_len: usize,
    probes: &[(&str, usize)],
    eps: f32,
    atol: f64,
    rtol: f64,
) {
    let mut engine = build_cpu_engine(spec, core.clone(), engram.clone(), batch, seq_len);
    let rep = engine
        .forward_backward_microbatch(tokens, batch, seq_len)
        .expect("analytical forward_backward");
    assert!(rep.total_loss.is_finite(), "non-finite loss: {}", rep.total_loss);
    let grads = engine.download_gpu_grads_f32();

    let mut max_abs_grad = 0.0_f64;
    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;
    let mut failures = Vec::new();

    for &(name, idx) in probes {
        let ana_vec = grads
            .get(name)
            .unwrap_or_else(|| panic!("missing analytical gradient for '{name}'"));
        let ana = f64::from(ana_vec[idx]);
        max_abs_grad = max_abs_grad.max(ana.abs());

        let step_eps = if name == "engram.table.weight" {
            eps.min(5e-4)
        } else {
            eps
        };
        let (orig, lp, lm) = if name == "engram.table.weight" {
            let tbl = engram.as_mut().expect("engram table");
            let orig = tbl[idx];
            tbl[idx] = (f64::from(orig) + f64::from(step_eps)) as f32;
            let lp = eval_total_loss_f64(spec, &core, &engram, tokens, batch, seq_len);
            let tbl = engram.as_mut().expect("engram table");
            tbl[idx] = (f64::from(orig) - f64::from(step_eps)) as f32;
            let lm = eval_total_loss_f64(spec, &core, &engram, tokens, batch, seq_len);
            engram.as_mut().expect("engram table")[idx] = orig;
            (orig, lp, lm)
        } else {
            let orig = core[name][idx];
            core.get_mut(name).unwrap()[idx] = (f64::from(orig) + f64::from(step_eps)) as f32;
            let lp = eval_total_loss_f64(spec, &core, &engram, tokens, batch, seq_len);
            core.get_mut(name).unwrap()[idx] = (f64::from(orig) - f64::from(step_eps)) as f32;
            let lm = eval_total_loss_f64(spec, &core, &engram, tokens, batch, seq_len);
            core.get_mut(name).unwrap()[idx] = orig;
            (orig, lp, lm)
        };
        let _ = orig;

        let fd = (lp - lm) / (2.0 * f64::from(step_eps));
        let abs_err = (ana - fd).abs();
        max_abs_err = max_abs_err.max(abs_err);
        let denom = ana.abs().max(fd.abs());
        if denom > 1e-4 {
            max_rel_err = max_rel_err.max(abs_err / denom);
        }
        let bound = atol + rtol * denom;
        if abs_err > bound {
            failures.push(format!(
                "{name}[{idx}]: ana={ana:.6e}, fd={fd:.6e}, abs_err={abs_err:.3e} > bound={bound:.3e}"
            ));
        }
    }

    eprintln!(
        "[gradcheck] {}: {} probes checked | max|grad|={:.3e} | max_abs_err={:.3e} | max_rel_err={:.3e}",
        spec.name,
        probes.len(),
        max_abs_grad,
        max_abs_err,
        max_rel_err
    );

    assert!(
        max_abs_grad > 1e-3,
        "suspiciously tiny gradients across all probes (max={max_abs_grad:.3e})"
    );
    assert!(
        failures.is_empty(),
        "FP64 central finite-difference gradcheck failures:\n{}",
        failures.join("\n")
    );
}

fn argmax_abs(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[test]
fn gradcheck_dense_v17_all_families() {
    let spec = ModelSpec::tiny_v1_7_oracle();
    let (batch, seq_len) = (1, 32); // 2 DeltaNet chunks (cs=16), full GQA, 2 loops, Engram, MTP
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 101);
    activate_control_gates(&mut core);

    // Find an active Engram row index touched by `tokens` so its gradient is non-zero
    let tok0 = tokens[0];
    let active_engram_bucket = ((tok0.wrapping_mul(1_000_003)) as usize) % spec.engram.as_ref().unwrap().buckets;
    let active_engram_idx = active_engram_bucket * spec.engram.as_ref().unwrap().dim + 3;

    // Active embed row touched by tokens[0]
    let active_emb_idx = (tokens[0] as usize) * spec.hidden_size + 5;

    let probes = vec![
        ("embed_tokens.weight", active_emb_idx),
        ("entry_blocks.0.norm1.weight", 7),
        ("entry_blocks.0.q_proj.weight", 19),
        ("entry_blocks.0.k_proj.weight", 13),
        ("entry_blocks.0.v_proj.weight", 11),
        ("entry_blocks.0.o_proj.weight", 23),
        ("entry_blocks.0.q_norm.weight", 3),
        ("entry_blocks.0.k_norm.weight", 5),
        ("entry_blocks.1.v_res_alpha", 0),
        ("core_blocks.0.loop_film_attn", 4),
        ("core_blocks.0.loop_film_mlp", spec.hidden_size + 9),
        ("core_blocks.0.deltanet.q_proj.weight", 17),
        ("core_blocks.0.deltanet.k_proj.weight", 29),
        ("core_blocks.0.deltanet.v_proj.weight", 31),
        ("core_blocks.0.deltanet.g_proj.weight", 37),
        ("core_blocks.0.deltanet.alpha_proj.weight", 7),
        ("core_blocks.0.deltanet.alpha_proj.bias", 1),
        ("core_blocks.0.deltanet.beta_proj.weight", 11),
        ("core_blocks.0.deltanet.beta_proj.bias", 2),
        ("core_blocks.0.deltanet.o_norm.weight", 4),
        ("core_blocks.0.deltanet.proj.weight", 41),
        ("core_blocks.3.q_proj.weight", 25),
        ("exit_blocks.0.gate_proj.weight", 15),
        ("exit_blocks.0.up_proj.weight", 27),
        ("exit_blocks.0.down_proj.weight", 33),
        ("loop_cond.loop_emb", spec.hidden_size + 3),
        ("loop_cond.loop_alpha", 1),
        ("loop_cond.loop_norm.weight", 12),
        ("engram.gate", 0),
        ("engram.norm.weight", 6),
        ("engram.proj.weight", 14),
        ("engram.table.weight", active_engram_idx),
        ("mtp_head.norm_h.weight", 5),
        ("mtp_head.norm_e.weight", 9),
        ("mtp_head.proj.weight", 21),
        ("mtp_head.out_norm.weight", 11),
        ("norm.weight", 8),
    ];

    assert_fd_gradcheck(&spec, core, engram, &tokens, batch, seq_len, &probes, 2e-3, 1.5e-3, 2e-2);
}

#[test]
fn gradcheck_moe_frozen_anchor_delta() {
    let mut spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta);
    // Force `max_gate_sum` cap (0.45) to actively clamp Top-2 sum (>0.50) AND boost aux-loss weight
    // so both the cap Jacobian and Switch-Transformer aux-loss gradient are rigorously verified!
    if let Some(m) = spec.moe.as_mut() {
        m.max_gate_sum = Some(0.45);
        m.aux_loss_weight = 0.05;
    }

    let (batch, seq_len) = (1, 32);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 202);
    activate_control_gates(&mut core);

    // Inspect analytical grads first to pick an actively routed expert in entry_blocks.0
    let mut probe_eng = build_cpu_engine(&spec, core.clone(), engram.clone(), batch, seq_len);
    let rep = probe_eng.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert!(rep.aux_loss > 0.0, "expected positive MoE aux_loss, got {}", rep.aux_loss);
    let g_map = probe_eng.download_gpu_grads_f32();

    let mut active_expert = 0usize;
    for e in 0..spec.moe.as_ref().unwrap().num_experts {
        let key = format!("entry_blocks.0.moe.experts.{e}.down_proj.weight");
        let norm: f32 = g_map[&key].iter().map(|x| x * x).sum();
        if norm > 1e-6 {
            active_expert = e;
            break;
        }
    }

    let ex_gate = format!("entry_blocks.0.moe.experts.{active_expert}.gate_proj.weight");
    let ex_up = format!("entry_blocks.0.moe.experts.{active_expert}.up_proj.weight");
    let ex_down = format!("entry_blocks.0.moe.experts.{active_expert}.down_proj.weight");

    let probes: Vec<(&str, usize)> = vec![
        ("entry_blocks.0.moe.router.weight", argmax_abs(&g_map["entry_blocks.0.moe.router.weight"])),
        (ex_gate.as_str(), argmax_abs(&g_map[&ex_gate])),
        (ex_up.as_str(), argmax_abs(&g_map[&ex_up])),
        (ex_down.as_str(), argmax_abs(&g_map[&ex_down])),
        ("entry_blocks.0.gate_proj.weight", argmax_abs(&g_map["entry_blocks.0.gate_proj.weight"])),
        ("entry_blocks.0.up_proj.weight", argmax_abs(&g_map["entry_blocks.0.up_proj.weight"])),
        ("entry_blocks.0.down_proj.weight", argmax_abs(&g_map["entry_blocks.0.down_proj.weight"])),
        ("entry_blocks.0.norm2.weight", argmax_abs(&g_map["entry_blocks.0.norm2.weight"])),
        ("core_blocks.0.moe.router.weight", argmax_abs(&g_map["core_blocks.0.moe.router.weight"])),
        ("exit_blocks.0.moe.router.weight", argmax_abs(&g_map["exit_blocks.0.moe.router.weight"])),
    ];

    assert_fd_gradcheck(&spec, core, engram, &tokens, batch, seq_len, &probes, 2e-3, 1.5e-3, 2.5e-2);
}

#[test]
fn gradcheck_moe_top_k_sparse() {
    let mut spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse);
    if let Some(m) = spec.moe.as_mut() {
        m.aux_loss_weight = 0.05;
    }

    let (batch, seq_len) = (1, 32);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 303);
    activate_control_gates(&mut core);

    // Ensure TopKSparse omits dense anchor MLP weights entirely
    assert!(!core.contains_key("entry_blocks.0.gate_proj.weight"));
    assert!(!core.contains_key("core_blocks.0.down_proj.weight"));

    let mut probe_eng = build_cpu_engine(&spec, core.clone(), engram.clone(), batch, seq_len);
    let rep = probe_eng.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert!(rep.aux_loss > 0.0);
    let g_map = probe_eng.download_gpu_grads_f32();

    let mut active_expert = 0usize;
    for e in 0..spec.moe.as_ref().unwrap().num_experts {
        let key = format!("entry_blocks.0.moe.experts.{e}.down_proj.weight");
        let norm: f32 = g_map[&key].iter().map(|x| x * x).sum();
        if norm > 1e-6 {
            active_expert = e;
            break;
        }
    }

    let ex_gate = format!("entry_blocks.0.moe.experts.{active_expert}.gate_proj.weight");
    let ex_up = format!("entry_blocks.0.moe.experts.{active_expert}.up_proj.weight");
    let ex_down = format!("entry_blocks.0.moe.experts.{active_expert}.down_proj.weight");

    let probes: Vec<(&str, usize)> = vec![
        ("entry_blocks.0.moe.router.weight", argmax_abs(&g_map["entry_blocks.0.moe.router.weight"])),
        (ex_gate.as_str(), argmax_abs(&g_map[&ex_gate])),
        (ex_up.as_str(), argmax_abs(&g_map[&ex_up])),
        (ex_down.as_str(), argmax_abs(&g_map[&ex_down])),
        ("entry_blocks.0.norm2.weight", argmax_abs(&g_map["entry_blocks.0.norm2.weight"])),
        ("core_blocks.0.moe.router.weight", argmax_abs(&g_map["core_blocks.0.moe.router.weight"])),
        ("exit_blocks.0.moe.router.weight", argmax_abs(&g_map["exit_blocks.0.moe.router.weight"])),
    ];

    assert_fd_gradcheck(&spec, core, engram, &tokens, batch, seq_len, &probes, 2e-3, 1.5e-3, 2.5e-2);
}

#[test]
fn test_moe_freeze_anchor_immutability() {
    let mut spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta);
    spec.moe.as_mut().unwrap().freeze_anchor = true;

    let (batch, seq_len) = (1, 32);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 404);
    activate_control_gates(&mut core);

    let mut engine = build_cpu_engine(&spec, core.clone(), engram, batch, seq_len);
    let before = engine.export_master_weights();

    engine.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let step_rep = engine.optimizer_step(1.0).unwrap();
    assert!(!step_rep.skipped_overflow);
    assert_eq!(step_rep.step, 1);

    let after = engine.export_master_weights();

    // Every dense anchor MLP tensor must remain bit-for-bit identical (zero grad AND zero weight decay!)
    let mut anchor_checked = 0usize;
    for (name, w_before) in &before {
        if !name.contains(".moe.")
            && (name.ends_with(".gate_proj.weight")
                || name.ends_with(".up_proj.weight")
                || name.ends_with(".down_proj.weight"))
        {
            assert_eq!(w_before, &after[name], "frozen anchor tensor '{name}' mutated!");
            anchor_checked += 1;
        }
    }
    assert!(anchor_checked > 0);

    // MoE router MUST have updated
    assert_ne!(
        before["entry_blocks.0.moe.router.weight"],
        after["entry_blocks.0.moe.router.weight"],
        "MoE router should have updated while anchor stayed frozen"
    );
}

#[test]
fn test_grad_scaler_scaling_equivalence_and_overflow_recovery() {
    let spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta);
    let (batch, seq_len) = (1, 32);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 505);
    activate_control_gates(&mut core);

    // Engine A: unscaled (`scale = 1.0`)
    let mut eng_a = build_cpu_engine(&spec, core.clone(), engram.clone(), batch, seq_len);
    eng_a.set_grad_scaler(GradScaler::disabled());

    // Engine B: scaled (`init_scale = 128.0`)
    let mut eng_b = build_cpu_engine(&spec, core, engram, batch, seq_len);
    eng_b.set_grad_scaler(GradScaler::new(GradScalerConfig {
        enabled: true,
        init_scale: 128.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        min_scale: 1.0,
        max_scale: 4096.0,
    }));

    let rep_a = eng_a.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let rep_b = eng_b.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert!((rep_a.total_loss - rep_b.total_loss).abs() < 1e-6);

    let opt_a = eng_a.optimizer_step(1.0).unwrap();
    let opt_b = eng_b.optimizer_step(1.0).unwrap();
    assert!(!opt_a.skipped_overflow);
    assert!(!opt_b.skipped_overflow);
    assert_eq!(opt_b.grad_scale, 128.0);
    assert!(
        (opt_a.grad_norm - opt_b.grad_norm).abs() / opt_a.grad_norm.max(1e-9) < 1e-4,
        "unscaled vs scaled grad_norm mismatch: {} vs {}",
        opt_a.grad_norm,
        opt_b.grad_norm
    );

    let wa = eng_a.export_master_weights();
    let wb = eng_b.export_master_weights();
    for (k, va) in &wa {
        let max_d = va
            .iter()
            .zip(wb[k].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d < 1e-5, "master weight mismatch on '{k}': {max_d}");
    }

    // Now inject an Inf overflow into Engine B and verify skip + 0.5x backoff + weight immutability!
    let pre_overflow = eng_b.export_master_weights();
    eng_b.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let mut poisoned = vec![0.0_f32; spec.hidden_size];
    poisoned[0] = f32::INFINITY;
    eng_b.inject_gpu_grad("norm.weight", &poisoned);

    let ov_rep = eng_b.optimizer_step(1.0).unwrap();
    assert!(ov_rep.skipped_overflow, "expected overflow skip");
    assert_eq!(ov_rep.step, 1, "step count must not advance on overflow");
    assert_eq!(ov_rep.grad_scale, 64.0, "expected 0.5x backoff from 128 to 64");
    assert_eq!(eng_b.export_master_weights(), pre_overflow, "weights must remain untouched on overflow");

    // Next valid step recovers cleanly and advances step count to 2
    eng_b.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let rec_rep = eng_b.optimizer_step(1.0).unwrap();
    assert!(!rec_rep.skipped_overflow);
    assert_eq!(rec_rep.step, 2);
    assert_eq!(rec_rep.grad_scale, 64.0);
}

#[test]
fn test_hf_safetensors_export_reload_equivalence() {
    let spec = ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta);
    let (batch, seq_len) = (1, 32);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (mut core, engram) = init_deterministic(&spec, 606);
    activate_control_gates(&mut core);

    let mut orig = build_cpu_engine(&spec, core, engram, batch, seq_len);
    // Run one optimizer step so weights are non-trivial post-training values
    orig.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    orig.optimizer_step(1.0).unwrap();

    let tmp_dir = std::env::temp_dir().join(format!("cg_hf_ckpt_eq_{}", std::process::id()));
    orig.save_hf_checkpoint(&tmp_dir, SaveDType::F32, true).unwrap();

    let mut reloaded = BurnComputeEngine::from_hf_checkpoint(
        spec.clone(),
        &tmp_dir,
        BackendChoice::Cpu,
        PrecisionMode::F32,
        8 * 1024 * 1024 * 1024,
        batch,
        seq_len,
    )
    .unwrap();
    reloaded.set_grad_scaler(GradScaler::disabled());

    let rep1 = orig.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let rep2 = reloaded.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert_eq!(rep1.total_loss, rep2.total_loss, "reloaded loss must match bit-for-bit");
    assert_eq!(rep1.aux_loss, rep2.aux_loss, "reloaded aux_loss must match bit-for-bit");

    let g1 = orig.download_gpu_grads_f32();
    let g2 = reloaded.download_gpu_grads_f32();
    assert_eq!(g1.len(), g2.len());
    for (k, v1) in &g1 {
        assert_eq!(v1, &g2[k], "reloaded gradient mismatch on '{k}'");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_host_grad_streaming_matches_gpu_grad_accum_across_microbatches() {
    let spec = ModelSpec::tiny_v1_7_oracle();
    let (batch, seq_len) = (1, 32);
    let tokens1 = make_tokens(spec.vocab_size, batch, seq_len);
    let tokens2: Vec<i64> = tokens1.iter().map(|&t| (t + 7) % (spec.vocab_size as i64)).collect();
    let (mut core, engram) = init_deterministic(&spec, 707);
    activate_control_gates(&mut core);

    let mut eng_gpu = build_cpu_engine(&spec, core.clone(), engram.clone(), batch, seq_len);
    eng_gpu.set_stream_grads_to_host(false);

    let mut eng_stream = build_cpu_engine(&spec, core, engram, batch, seq_len);
    eng_stream.set_stream_grads_to_host(true);
    // Force multiple batched Transaction flushes mid-backward on the tiny oracle model
    eng_stream.set_stream_flush_threshold_bytes(16 * 1024);

    // Accumulate 2 micro-batches in both modes
    let r1a = eng_gpu.forward_backward_microbatch(&tokens1, batch, seq_len).unwrap();
    let r2a = eng_gpu.forward_backward_microbatch(&tokens2, batch, seq_len).unwrap();
    let r1b = eng_stream.forward_backward_microbatch(&tokens1, batch, seq_len).unwrap();
    assert!(eng_stream.gpu_grads_is_empty(), "streamed gpu_grads should be drained after microbatch 1");
    let r2b = eng_stream.forward_backward_microbatch(&tokens2, batch, seq_len).unwrap();
    assert!(eng_stream.gpu_grads_is_empty(), "streamed gpu_grads should be drained after microbatch 2");
    assert_eq!(r1a.total_loss, r1b.total_loss);
    assert_eq!(r2a.total_loss, r2b.total_loss);

    let ga = eng_gpu.download_gpu_grads_f32();
    let gb = eng_stream.download_gpu_grads_f32();
    assert_eq!(ga.len(), gb.len());
    for (k, va) in &ga {
        let max_d = va
            .iter()
            .zip(gb[k].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d < 1e-6, "streamed grad mismatch on '{k}': {max_d}");
    }

    let opt_a = eng_gpu.optimizer_step(0.5).unwrap();
    let opt_b = eng_stream.optimizer_step(0.5).unwrap();
    assert!((opt_a.grad_norm - opt_b.grad_norm).abs() < 1e-6);
    let wa = eng_gpu.export_master_weights();
    let wb = eng_stream.export_master_weights();
    assert_eq!(wa.len(), wb.len());
    for (k, va) in &wa {
        let max_d = va
            .iter()
            .zip(wb[k].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d < 1e-6, "streamed master weight mismatch on '{k}': {max_d}");
    }
}
