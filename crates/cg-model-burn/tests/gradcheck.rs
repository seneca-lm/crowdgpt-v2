//! Pure-Rust FP64 Central Finite-Difference Gradcheck & Phase-1 Integration Test Suite.
//!
//! Verifies analytical gradients (Zero-Autodiff CubeCL kernels + MoE-FFN-Slot + Engram + MTP +
//! Loop-FiLM + Value-Residual) against independent central finite differences `(L(w+eps)-L(w-eps))/(2*eps)`
//! accumulated in FP64, plus dynamic FP16 `GradScaler` invariance/overflow recovery, Blueprint-C
//! `freeze_anchor` immutability, and HuggingFace `safetensors` checkpoint roundtrip equivalence.

use cg_engine::{BackendChoice, ComputeEngine, GradScaler, GradScalerConfig, PrecisionMode, VramBudgetPlanner};
use cg_model_burn::{
    BurnComputeEngine, SaveDType, import_python_specialist_package, load_dense_v17_into_moe_spec,
    open_device,
    safetensors_io::save_safetensors,
    weights::{init_deterministic, parameter_specs},
};
use cg_proto::{AnchorFreezePolicy, ModelSpec, MoeInitMode, MoeMode};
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

#[test]
fn test_option_a_cosine_sigmoid_per_loop_alpha_max_gate_sum_and_domain_bce_gradcheck() {
    // FP64 finite-difference gradcheck covering CosineSigmoid keys/bias, per_loop_alpha,
    // active max_gate_sum cap (>1.0 sum across Top-2 sigmoids!), mean aux-loss & Domain BCE!
    let mut spec = ModelSpec::tiny_v2_option_a_oracle();
    spec.moe.as_mut().unwrap().anchor_freeze_policy = Some(AnchorFreezePolicy::None);
    spec.moe.as_mut().unwrap().freeze_anchor = false;
    spec.moe.as_mut().unwrap().init_mode = MoeInitMode::Random; // nonzero down_proj for task grad
    spec.moe.as_mut().unwrap().max_gate_sum = Some(1.0); // triggers active cap when 2 sigmoids sum > 1!

    let (batch, seq_len) = (1, 16);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let dom_targets: Vec<f32> = (0..batch * seq_len).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let router_bce_w = 0.35_f32;
    let (mut core, engram) = init_deterministic(&spec, 808);
    activate_control_gates(&mut core);
    // Give keys distinct norms & positive biases so Top-2 sigmoids sum > 1.0 (triggers max_gate_sum cap!)
    for (k, v) in core.iter_mut() {
        if k.ends_with(".moe.router.keys") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.45 * (((i as f32) * 0.73 + 0.21).sin());
            }
        } else if k.ends_with(".moe.router.bias") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.85 + 0.25 * (i as f32);
            }
        } else if k.ends_with(".moe.alpha") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.6 + 0.2 * (i as f32);
            }
        }
    }

    let mut eng = build_cpu_engine(&spec, core.clone(), engram.clone(), batch, seq_len);
    let rep = eng
        .forward_backward_microbatch_with_domain_targets(&tokens, batch, seq_len, Some(&dom_targets), router_bce_w)
        .unwrap();
    assert!(rep.total_loss.is_finite());
    let g_map = eng.download_gpu_grads_f32();

    // Verify ZERO .moe. tensors on entry_blocks (CoreAndExit placement!)
    assert!(!core.keys().any(|k| k.starts_with("entry_blocks.") && k.contains(".moe.")));

    let argmax_abs = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let active_e = (0..4usize)
        .find(|e| {
            g_map
                .get(&format!("core_blocks.0.moe.experts.{e}.down_proj.weight"))
                .is_some_and(|v| v.iter().any(|x| x.abs() > 1e-4))
        })
        .expect("at least one active expert on core_blocks.0");
    let ex_down = format!("core_blocks.0.moe.experts.{active_e}.down_proj.weight");
    let ex_gate = format!("core_blocks.0.moe.experts.{active_e}.gate_proj.weight");

    let probes: Vec<(&str, usize)> = vec![
        ("core_blocks.0.moe.router.keys", argmax_abs(&g_map["core_blocks.0.moe.router.keys"])),
        ("core_blocks.0.moe.router.bias", argmax_abs(&g_map["core_blocks.0.moe.router.bias"])),
        ("core_blocks.0.moe.alpha", argmax_abs(&g_map["core_blocks.0.moe.alpha"])),
        (ex_down.as_str(), argmax_abs(&g_map[&ex_down])),
        (ex_gate.as_str(), argmax_abs(&g_map[&ex_gate])),
        ("exit_blocks.0.moe.router.keys", argmax_abs(&g_map["exit_blocks.0.moe.router.keys"])),
        ("exit_blocks.0.moe.alpha", argmax_abs(&g_map["exit_blocks.0.moe.alpha"])),
    ];

    let eps = 2e-3_f32;
    let mut core_mut = core.clone();
    for &(name, idx) in &probes {
        let ana = f64::from(g_map[name][idx]);
        let orig = core_mut[name][idx];
        core_mut.get_mut(name).unwrap()[idx] = orig + eps;
        let mut ep = build_cpu_engine(&spec, core_mut.clone(), engram.clone(), batch, seq_len);
        let lp = f64::from(
            ep.forward_backward_microbatch_with_domain_targets(&tokens, batch, seq_len, Some(&dom_targets), router_bce_w)
                .unwrap()
                .total_loss,
        );
        core_mut.get_mut(name).unwrap()[idx] = orig - eps;
        let mut em = build_cpu_engine(&spec, core_mut.clone(), engram.clone(), batch, seq_len);
        let lm = f64::from(
            em.forward_backward_microbatch_with_domain_targets(&tokens, batch, seq_len, Some(&dom_targets), router_bce_w)
                .unwrap()
                .total_loss,
        );
        core_mut.get_mut(name).unwrap()[idx] = orig;

        let fd = (lp - lm) / (2.0 * f64::from(eps));
        let err = (ana - fd).abs();
        let bound = 1.5e-3 + 2.5e-2 * ana.abs().max(fd.abs());
        assert!(
            err <= bound,
            "Option-A gradcheck failed on {name}[{idx}]: ana={ana:.6e} fd={fd:.6e} err={err:.3e} > bound={bound:.3e}"
        );
    }
}

#[test]
fn test_option_a_full_anchor_bitwise_freeze_including_engram_and_zero_down_step0() {
    // 1. Step-0 ZeroDown exact identity to pure dense anchor
    let dense_spec = ModelSpec::tiny_v1_7_oracle();
    let opt_a_spec = ModelSpec::tiny_v2_option_a_oracle();
    let (batch, seq_len) = (1, 16);
    let tokens = make_tokens(dense_spec.vocab_size, batch, seq_len);

    let (dense_core, dense_engram) = init_deterministic(&dense_spec, 901);
    let (mut opt_a_core, _) = init_deterministic(&opt_a_spec, 902);
    for (k, v) in &dense_core {
        opt_a_core.insert(k.clone(), v.clone());
    }

    let mut dense_eng = build_cpu_engine(&dense_spec, dense_core, dense_engram.clone(), batch, seq_len);
    let mut opt_a_eng = build_cpu_engine(&opt_a_spec, opt_a_core, dense_engram, batch, seq_len);

    let loss_dense = dense_eng.eval_loss_only(&tokens, batch, seq_len).unwrap();
    let loss_opt_a = opt_a_eng.eval_loss_only(&tokens, batch, seq_len).unwrap();
    assert!(
        (loss_dense - loss_opt_a).abs() < 1e-6,
        "ZeroDown Step-0 identity broken: dense={loss_dense} vs option_a={loss_opt_a}"
    );

    // 2. FullAnchor freeze across 2 optimizer steps (with Domain BCE driving router even at zero_down!)
    let before = opt_a_eng.export_master_weights();
    let dom_targets: Vec<f32> = (0..batch * seq_len).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    for _ in 0..2 {
        opt_a_eng.zero_grads();
        opt_a_eng
            .forward_backward_microbatch_with_domain_targets(&tokens, batch, seq_len, Some(&dom_targets), 0.35)
            .unwrap();
        let st = opt_a_eng.optimizer_step(1.0).unwrap();
        assert!(!st.skipped_overflow);
    }
    let after = opt_a_eng.export_master_weights();

    // EVERY non-MoE tensor (embeddings, attn, DeltaNet, dense FFN, norms, loop_cond, MTP, AND Host Engram!)
    // MUST remain BITWISE IDENTICAL!
    let mut frozen_count = 0usize;
    for (k, wb) in &before {
        if !k.contains(".moe.") || k.ends_with(".moe.router.load_bias") {
            assert_eq!(wb, &after[k], "FullAnchor frozen/load_bias tensor '{k}' mutated!");
            frozen_count += 1;
        }
    }
    assert!(frozen_count > 30);
    assert_eq!(before["engram.table.weight"], after["engram.table.weight"], "Host Engram drifted under FullAnchor!");
    // Router keys & down_proj MUST have updated!
    assert_ne!(before["core_blocks.0.moe.router.keys"], after["core_blocks.0.moe.router.keys"]);
    assert_ne!(before["core_blocks.0.moe.router.bias"], after["core_blocks.0.moe.router.bias"]);
}

#[test]
fn test_null_gate_exec_mode_cached_vs_recompute_vs_eval() {
    // Astra Preflight A exact contract test:
    // Single expert with nonzero down_proj and score ~0.4 (< null_threshold 0.5):
    //   - TrainCached == TrainRecompute (exact same loss & nonzero router gradient!)
    //   - Eval suppresses expert to 0.0 == exact dense anchor loss!
    let dense_spec = ModelSpec::tiny_v1_7_oracle();
    let mut spec = ModelSpec::tiny_v2_option_a_oracle();
    {
        let m = spec.moe.as_mut().unwrap();
        m.num_experts = 1;
        m.top_k = 1;
        m.init_mode = MoeInitMode::Random;
        m.null_threshold = 0.5;
        m.use_load_bias = false;
    }

    let (batch, seq_len) = (1, 16);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (dense_core, dense_engram) = init_deterministic(&dense_spec, 955);
    let (mut core, _) = init_deterministic(&spec, 956);
    for (k, v) in &dense_core {
        core.insert(k.clone(), v.clone());
    }
    // Set router keys tiny & bias = -0.4055 -> sigmoid(-0.4055) ~= 0.40 < 0.50!
    for (k, v) in core.iter_mut() {
        if k.ends_with(".moe.router.keys") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = if i == 0 { 1.0 } else { 0.0 };
            }
        } else if k.ends_with(".moe.router.bias") {
            v.fill(-0.4055_f32);
        } else if k.ends_with(".moe.experts.0.down_proj.weight") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.15 * (((i as f32) * 0.37).sin());
            }
        }
    }
    // Use tiny router temperature so cosine variation keeps all scores strictly in (0.35, 0.45) < 0.5!
    spec.moe.as_mut().unwrap().router_temperature = 0.05;

    let mut eng_dense = build_cpu_engine(&dense_spec, dense_core, dense_engram.clone(), batch, seq_len);
    let mut eng_cached = build_cpu_engine(&spec, core.clone(), dense_engram.clone(), batch, seq_len);
    let mut eng_recomp = build_cpu_engine(&spec, core, dense_engram, batch, seq_len);
    eng_cached.set_max_cached_fused_blocks(64);
    eng_recomp.set_max_cached_fused_blocks(0);

    // 1. Eval MUST suppress expert below threshold -> exact anchor loss!
    let eval_dense = eng_dense.eval_loss_only(&tokens, batch, seq_len).unwrap();
    let eval_moe = eng_cached.eval_loss_only(&tokens, batch, seq_len).unwrap();
    assert!(
        (eval_dense - eval_moe).abs() < 1e-6,
        "Eval null-gate failed to suppress score~0.4 < 0.5: dense={eval_dense} vs moe={eval_moe}"
    );

    // 2. TrainCached & TrainRecompute MUST agree identically AND have nonzero router gradient!
    let r_c = eng_cached.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let r_r = eng_recomp.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert!((r_c.total_loss - r_r.total_loss).abs() < 1e-6, "Cached vs Recompute loss diverged!");
    assert!((r_c.next_token_ce - eval_dense).abs() > 1e-4, "Training should retain smooth sigmoid below threshold!");

    let gc = eng_cached.download_gpu_grads_f32();
    let gr = eng_recomp.download_gpu_grads_f32();
    let g_bias_c = &gc["core_blocks.0.moe.router.bias"];
    let g_bias_r = &gr["core_blocks.0.moe.router.bias"];
    assert!(g_bias_c[0].abs() > 1e-5, "Expected nonzero router bias grad in train: {:?}", g_bias_c);
    assert!((g_bias_c[0] - g_bias_r[0]).abs() < 1e-6, "Cached vs Recompute router grad mismatch!");
}

#[test]
fn test_v18_gqa_output_gate_step0_identity_and_fp64_gradcheck() {
    let base_spec = ModelSpec::tiny_v1_7_oracle();
    let mut gate_spec = ModelSpec::tiny_v1_7_oracle();
    gate_spec.gqa_output_gate = true;

    let (batch, seq_len) = (1, 16);
    let tokens = make_tokens(base_spec.vocab_size, batch, seq_len);
    let (base_core, base_engram) = init_deterministic(&base_spec, 960);
    let (mut gate_core, _) = init_deterministic(&gate_spec, 961);
    for (k, v) in &base_core {
        gate_core.insert(k.clone(), v.clone());
    }
    // 1. Step-0 exact identity (`Wg == 0 -> 2*sigmoid(0) == 1.0`)
    let mut eng_b = build_cpu_engine(&base_spec, base_core, base_engram.clone(), batch, seq_len);
    let mut eng_g0 = build_cpu_engine(&gate_spec, gate_core.clone(), base_engram.clone(), batch, seq_len);
    let lb = eng_b.eval_loss_only(&tokens, batch, seq_len).unwrap();
    let lg0 = eng_g0.eval_loss_only(&tokens, batch, seq_len).unwrap();
    assert!((lb - lg0).abs() < 1e-6, "v1.8 GQA output gate Step-0 identity failed: {lb} vs {lg0}");

    // 2. Activate o_gate_proj slightly and run full FP64 FD gradcheck!
    activate_control_gates(&mut gate_core);
    for (k, v) in gate_core.iter_mut() {
        if k.ends_with(".o_gate_proj.weight") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.08 * (((i as f32) * 0.43 + 0.1).sin());
            }
        }
    }
    let mut eng_g = build_cpu_engine(&gate_spec, gate_core.clone(), base_engram.clone(), batch, seq_len);
    let rep_full = eng_g.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let g_map = eng_g.download_gpu_grads_f32();
    let argmax_abs = |v: &[f32]| -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(i, _)| i).unwrap_or(0)
    };
    let probes: Vec<(&str, usize)> = vec![
        ("entry_blocks.0.o_gate_proj.weight", argmax_abs(&g_map["entry_blocks.0.o_gate_proj.weight"])),
        ("entry_blocks.0.o_proj.weight", argmax_abs(&g_map["entry_blocks.0.o_proj.weight"])),
        ("core_blocks.3.o_gate_proj.weight", argmax_abs(&g_map["core_blocks.3.o_gate_proj.weight"])),
        ("exit_blocks.0.o_gate_proj.weight", argmax_abs(&g_map["exit_blocks.0.o_gate_proj.weight"])),
        ("exit_blocks.1.o_gate_proj.weight", argmax_abs(&g_map["exit_blocks.1.o_gate_proj.weight"])),
    ];
    assert_fd_gradcheck(&gate_spec, gate_core.clone(), base_engram.clone(), &tokens, batch, seq_len, &probes, 2e-3, 1.5e-3, 2.5e-2);

    // 3. Astra `idea_007` Live-Suffix Autodiff Falsifier (`set_ckpt_stages(14)` puts exit_blocks.1 in autodiff suffix!):
    //    Verify BOTH Wg=0 nonzero gradient AND active-gate gradient & loss parity vs full fused checkpoint path!
    let exit1_key = "exit_blocks.1.o_gate_proj.weight";
    let mut eng_suf_active = build_cpu_engine(&gate_spec, gate_core.clone(), base_engram.clone(), batch, seq_len);
    eng_suf_active.set_ckpt_stages(14);
    let rep_suf = eng_suf_active.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    assert!(
        (rep_suf.total_loss - rep_full.total_loss).abs() < 1e-5,
        "Live-suffix gated loss diverged from full fused path: suf={} full={}",
        rep_suf.total_loss,
        rep_full.total_loss
    );
    let g_suf = eng_suf_active.download_gpu_grads_f32();
    for check_key in [
        exit1_key,
        "exit_blocks.1.o_proj.weight",
        "exit_blocks.1.q_proj.weight",
    ] {
        let max_gdiff = g_map[check_key]
            .iter()
            .zip(g_suf[check_key].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_gdiff < 1e-5,
            "Live-suffix {check_key} grad diverged from full fused path: max_diff={max_gdiff:.3e}"
        );
    }
    // Also verify nonzero gate grad at Wg == 0 inside live suffix!
    let mut zero_gate_core = gate_core;
    zero_gate_core.get_mut(exit1_key).unwrap().fill(0.0);
    let mut eng_suf_z0 = build_cpu_engine(&gate_spec, zero_gate_core, base_engram, batch, seq_len);
    eng_suf_z0.set_ckpt_stages(14);
    eng_suf_z0.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    let g_z0 = eng_suf_z0.download_gpu_grads_f32();
    let max_z0 = g_z0[exit1_key].iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    assert!(max_z0 > 1e-5, "Live-suffix exit_blocks.1 o_gate_proj had zero grad at Wg=0: {max_z0:.3e}");
}

#[test]
fn test_two_stage_dense_to_moe_and_python_specialist_transpose_parity() {
    // Astra Preflight B exact test:
    // 1. Two-stage legacy flat dense load -> MoE overlay (requiring Engram table!)
    // 2. Python [E, in, out] -> Rust [out, in] transpose check on BOTH nonsymmetric square (64x64)
    //    AND rectangular (64x48) experts, verifying exact forward math (no silent transpose)!
    let tmp = std::env::temp_dir().join(format!("cg_opt_a_import_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let dense_spec = ModelSpec::tiny_v1_7_oracle();
    let (dense_core, dense_engram) = init_deterministic(&dense_spec, 970);
    let engram_vec = dense_engram.clone().unwrap();
    let mut flat = Vec::new();
    for p in parameter_specs(&dense_spec) {
        flat.extend_from_slice(&dense_core[&p.name]);
    }
    let model_blob = tmp.join("model_v17.safetensors");
    let engram_blob = tmp.join("engram_v17.safetensors");
    let flat_shape = [flat.len()];
    let eg_shape = [engram_vec.len()];
    save_safetensors(&model_blob, &[("weights", &flat_shape, flat.as_slice(), SaveDType::F32)], None).unwrap();
    save_safetensors(&engram_blob, &[("engram.table.weight", &eg_shape, engram_vec.as_slice(), SaveDType::F32)], None).unwrap();

    // Missing Engram blob MUST error when Engram is enabled!
    let opt_a_spec = ModelSpec::tiny_v2_option_a_oracle();
    assert!(load_dense_v17_into_moe_spec(&dense_spec, &opt_a_spec, &model_blob, None, 11).is_err());

    let (moe_core, loaded_eg) =
        load_dense_v17_into_moe_spec(&dense_spec, &opt_a_spec, &model_blob, Some(&engram_blob), 11).unwrap();
    assert_eq!(loaded_eg.unwrap(), engram_vec);
    assert_eq!(moe_core["embed_tokens.weight"], dense_core["embed_tokens.weight"]);
    assert!(moe_core["core_blocks.0.moe.experts.0.down_proj.weight"].iter().all(|&x| x == 0.0));

    // Test Python specialist package import for BOTH nonsymmetric square (d_e = D = 64) and rectangular (d_e = 48)!
    for de in [64usize, 48usize] {
        let mut s = ModelSpec::tiny_v2_option_a_oracle();
        s.moe.as_mut().unwrap().expert_intermediate_size = de;
        let d = s.hidden_size; // 64
        let (mut rs_core, _) = init_deterministic(&s, 971 + de as u64);

        // Build synthetic Python package [E_pkg=1, in, out] with strictly nonsymmetric entries!
        let mut py_owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (py_key, slots) in [
            ("core_0", 3usize), ("core_1", 3), ("core_2", 3), ("core_3", 3),
            ("exit_0", 1), ("exit_1", 1),
        ] {
            let g_py: Vec<f32> = (0..d * de).map(|i| { let r = i / de; let c = i % de; (r as f32) * 0.013 - (c as f32) * 0.029 }).collect();
            let u_py: Vec<f32> = (0..d * de).map(|i| { let r = i / de; let c = i % de; (r as f32) * 0.007 + (c as f32) * 0.019 }).collect();
            let d_py: Vec<f32> = (0..de * d).map(|i| { let r = i / d; let c = i % d; (r as f32) * 0.023 - (c as f32) * 0.011 }).collect();
            let k_py: Vec<f32> = (0..d).map(|c| (c as f32) * 0.03 + 0.1).collect();
            let b_py = vec![0.42_f32];
            let a_py: Vec<f32> = (0..slots).map(|lp| 0.5 + 0.3 * (lp as f32)).collect();
            py_owned.push((format!("{py_key}.gate_proj"), vec![1, d, de], g_py));
            py_owned.push((format!("{py_key}.up_proj"), vec![1, d, de], u_py));
            py_owned.push((format!("{py_key}.down_proj"), vec![1, de, d], d_py));
            py_owned.push((format!("{py_key}.router.keys"), vec![1, d], k_py));
            py_owned.push((format!("{py_key}.router.bias"), vec![1], b_py));
            py_owned.push((format!("{py_key}.alpha"), vec![slots, 1], a_py));
        }
        let pkg_path = tmp.join(format!("py_pkg_de{de}.safetensors"));
        let refs: Vec<(&str, &[usize], &[f32], SaveDType)> = py_owned
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.as_slice(), v.as_slice(), SaveDType::F32))
            .collect();
        save_safetensors(&pkg_path, &refs, None).unwrap();

        import_python_specialist_package(&pkg_path, &s, &[2], &mut rs_core).unwrap();

        // Independently verify Python x @ W_py == Rust x @ W_rs^T on a non-uniform vector x!
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() + 0.2).collect();
        let g_py = &py_owned[0].2; // [d, de]
        let g_rs = &rs_core["core_blocks.0.moe.experts.2.gate_proj.weight"]; // [de, d]
        for c in 0..de {
            let py_y: f32 = (0..d).map(|r| x[r] * g_py[r * de + c]).sum();
            let rs_y: f32 = (0..d).map(|r| x[r] * g_rs[c * d + r]).sum();
            assert!((py_y - rs_y).abs() < 1e-5, "Transpose mismatch de={de} col={c}: py={py_y} vs rs={rs_y}");
        }
        // Verify alpha slot 2 copied into expert slot 2!
        assert!((rs_core["core_blocks.0.moe.alpha"][2 * 4 + 2] - 1.1).abs() < 1e-6);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_engine_reload_weights_and_mode_switch_normuon_clean_reset() {
    // End-to-end BurnComputeEngine falsifier for Astra idea_005 & idea_008:
    // 1. Run 2 NorMuon steps -> reload_weights -> run 1 step MUST match a fresh NorMuon engine bit-for-bit!
    // 2. Switching optimizer mode AdamW -> NorMuon -> AdamW cleanly reallocates/frees `v` without panicking.
    let spec = ModelSpec::tiny_v1_7_oracle();
    let (batch, seq_len) = (2, 16);
    let tokens = make_tokens(spec.vocab_size, batch, seq_len);
    let (init_core, init_engram) = init_deterministic(&spec, 980);

    let mut eng_fresh = build_cpu_engine(&spec, init_core.clone(), init_engram.clone(), batch, seq_len);
    eng_fresh.set_optimizer_mode(cg_engine::HostOptimMode::NorMuon, Some(0.02), Some(0.01));
    eng_fresh.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    eng_fresh.optimizer_step(1.0).unwrap();
    let w_fresh = eng_fresh.export_master_weights();

    let mut eng_reloaded = build_cpu_engine(&spec, init_core.clone(), init_engram.clone(), batch, seq_len);
    // Start in AdamW, step once, switch to NorMuon (frees `v` on GPU / resets state), step twice,
    // switch back to AdamW (reallocates `v`), switch back to NorMuon, reload_weights (incl. engram!), then step once!
    eng_reloaded.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    eng_reloaded.optimizer_step(1.0).unwrap();
    eng_reloaded.set_optimizer_mode(cg_engine::HostOptimMode::NorMuon, Some(0.02), Some(0.01));
    for _ in 0..2 {
        eng_reloaded.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
        eng_reloaded.optimizer_step(1.0).unwrap();
    }
    eng_reloaded.set_optimizer_mode(cg_engine::HostOptimMode::AdamW, None, None);
    eng_reloaded.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    eng_reloaded.optimizer_step(1.0).unwrap();
    eng_reloaded.set_optimizer_mode(cg_engine::HostOptimMode::NorMuon, Some(0.02), Some(0.01));

    let mut full_reload = init_core;
    if let Some(eg) = init_engram {
        full_reload.insert("engram.table.weight".to_owned(), eg);
    }
    eng_reloaded.reload_weights(&full_reload).unwrap();
    eng_reloaded.forward_backward_microbatch(&tokens, batch, seq_len).unwrap();
    eng_reloaded.optimizer_step(1.0).unwrap();
    let w_reloaded = eng_reloaded.export_master_weights();

    for (name, vf) in &w_fresh {
        let vr = &w_reloaded[name];
        let max_diff = vf
            .iter()
            .zip(vr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "reload_weights leaked optimizer state on '{name}': max_diff={max_diff:.3e}"
        );
    }
}

#[test]
fn test_v18_sliding_window_gqa_exact_boundary_and_fp64_gradcheck() {
    use cg_model_burn::burn::tensor::{DType, Tensor, TensorData};
    use cg_model_burn::kernels::fused_attn::{
        fused_flash_attn_bwd_cubecl, fused_flash_attn_fwd_cubecl_windowed,
    };

    // 1. Direct multi-tile kernel boundary falsifier (`T=160, qt=64, W=65`, tile skipping active!):
    //    Query q=64 (d=64=W-1) MUST see key 0; query q=65 (d=65=W) MUST be blind to key 0!
    //    Also compare exact FP64 forward + backward (dQ, dK, dV) reference!
    let dev = cg_model_burn::burn::tensor::Device::default();
    let (b, nh, nk, t, hd, w) = (1usize, 4usize, 2usize, 160usize, 16usize, 65usize);
    let q_v: Vec<f32> = (0..b * nh * t * hd)
        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
        .collect();
    let k_v: Vec<f32> = (0..b * nk * t * hd)
        .map(|i| (((i * 29 + 5) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let v_v: Vec<f32> = (0..b * nk * t * hd)
        .map(|i| (((i * 41 + 7) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let do_v: Vec<f32> = (0..b * nh * t * hd)
        .map(|i| (((i * 53 + 11) % 79) as f32 - 39.0) * 0.03)
        .collect();

    let q_t = Tensor::<3>::from_data(TensorData::new(q_v.clone(), [b * nh, t, hd]), &dev);
    let k_t = Tensor::<3>::from_data(TensorData::new(k_v.clone(), [b * nk, t, hd]), &dev);
    let v_t = Tensor::<3>::from_data(TensorData::new(v_v.clone(), [b * nk, t, hd]), &dev);
    let do_t = Tensor::<3>::from_data(TensorData::new(do_v.clone(), [b * nh, t, hd]), &dev);

    let (o1, s1) = fused_flash_attn_fwd_cubecl_windowed(
        q_t.clone(),
        k_t.clone(),
        v_t.clone(),
        nh,
        nk,
        64,
        DType::F32,
        true,
        w,
    );
    let o1_v: Vec<f32> = o1.into_data().try_into_vec::<f32>().unwrap();
    let (dq1, dk1, dv1) = fused_flash_attn_bwd_cubecl(do_t, s1.unwrap(), 1.0);
    let dq1_v: Vec<f32> = dq1.into_data().try_into_vec::<f32>().unwrap();
    let dk1_v: Vec<f32> = dk1.into_data().try_into_vec::<f32>().unwrap();
    let dv1_v: Vec<f32> = dv1.into_data().try_into_vec::<f32>().unwrap();

    // Perturb key/value at position 0 strongly -> query 64 (d=64=W-1) changes, query 65 (d=65=W) is unchanged!
    let mut v_pert = v_v.clone();
    for h in 0..nk {
        for d in 0..hd {
            v_pert[h * t * hd + 0 * hd + d] += 5.0;
        }
    }
    let vp_t = Tensor::<3>::from_data(TensorData::new(v_pert, [b * nk, t, hd]), &dev);
    let (op, _) = fused_flash_attn_fwd_cubecl_windowed(q_t, k_t, vp_t, nh, nk, 64, DType::F32, false, w);
    let op_v: Vec<f32> = op.into_data().try_into_vec::<f32>().unwrap();

    let diff_at_q = |q_pos: usize| -> f32 {
        let mut mx = 0.0_f32;
        for h in 0..nh {
            for d in 0..hd {
                let idx = h * t * hd + q_pos * hd + d;
                mx = mx.max((o1_v[idx] - op_v[idx]).abs());
            }
        }
        mx
    };
    let d_in = diff_at_q(w - 1); // d = 64 (included!)
    let d_out = diff_at_q(w); // d = 65 (excluded!)
    assert!(d_in > 1e-3, "Sliding window W={w} MUST include d=W-1: diff={d_in:.3e}");
    assert!(d_out < 1e-7, "Sliding window W={w} MUST exclude d=W: diff={d_out:.3e}");

    // Exact FP64 reference forward + backward check over all tokens & heads
    let group = nh / nk;
    let scale = 1.0_f64 / (hd as f64).sqrt();
    let mut o_ref = vec![0.0_f64; b * nh * t * hd];
    let mut dq_ref = vec![0.0_f64; b * nh * t * hd];
    let mut dk_ref = vec![0.0_f64; b * nk * t * hd];
    let mut dv_ref = vec![0.0_f64; b * nk * t * hd];
    for h in 0..nh {
        let kh = h / group;
        for qi in 0..t {
            let lo = (qi + 1).saturating_sub(w);
            let mut logits = vec![0.0_f64; qi + 1 - lo];
            let mut mx = f64::NEG_INFINITY;
            for ki in lo..=qi {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q_v[h * t * hd + qi * hd + d])
                        * f64::from(k_v[kh * t * hd + ki * hd + d]);
                }
                let s = dot * scale;
                logits[ki - lo] = s;
                mx = mx.max(s);
            }
            let mut sum_e = 0.0_f64;
            let mut probs = vec![0.0_f64; logits.len()];
            for (idx, &s) in logits.iter().enumerate() {
                let e = (s - mx).exp();
                probs[idx] = e;
                sum_e += e;
            }
            for p in &mut probs {
                *p /= sum_e;
            }
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for ki in lo..=qi {
                    acc += probs[ki - lo] * f64::from(v_v[kh * t * hd + ki * hd + d]);
                }
                o_ref[h * t * hd + qi * hd + d] = acc;
            }
            let mut d_dot = 0.0_f64;
            for d in 0..hd {
                d_dot += f64::from(do_v[h * t * hd + qi * hd + d]) * o_ref[h * t * hd + qi * hd + d];
            }
            for ki in lo..=qi {
                let p = probs[ki - lo];
                let mut dp = 0.0_f64;
                for d in 0..hd {
                    let dov = f64::from(do_v[h * t * hd + qi * hd + d]);
                    dp += dov * f64::from(v_v[kh * t * hd + ki * hd + d]);
                    dv_ref[kh * t * hd + ki * hd + d] += p * dov;
                }
                let ds = p * (dp - d_dot) * scale;
                for d in 0..hd {
                    dq_ref[h * t * hd + qi * hd + d] += ds * f64::from(k_v[kh * t * hd + ki * hd + d]);
                    dk_ref[kh * t * hd + ki * hd + d] += ds * f64::from(q_v[h * t * hd + qi * hd + d]);
                }
            }
        }
    }
    let max_err = |got: &[f32], want: &[f64]| -> f64 {
        got.iter()
            .zip(want.iter())
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
    };
    assert!(max_err(&o1_v, &o_ref) < 1e-5, "Windowed attn O err={:.3e}", max_err(&o1_v, &o_ref));
    assert!(max_err(&dq1_v, &dq_ref) < 1e-5, "Windowed attn dQ err={:.3e}", max_err(&dq1_v, &dq_ref));
    assert!(max_err(&dk1_v, &dk_ref) < 1e-5, "Windowed attn dK err={:.3e}", max_err(&dk1_v, &dk_ref));
    assert!(max_err(&dv1_v, &dv_ref) < 1e-5, "Windowed attn dV err={:.3e}", max_err(&dv1_v, &dv_ref));

    // 2. End-to-end model FP64 FD gradcheck + live-suffix parity with BOTH `core_gqa_layers` AND `core_gqa_window_by_loop`!
    let mut win_spec = ModelSpec::tiny_v1_7_oracle();
    win_spec.gqa_output_gate = true;
    win_spec.core_gqa_layers = Some(vec![2, 4]); // 1-indexed Core blocks 2 & 4 -> 0-indexed 1 & 3
    win_spec.core_gqa_window_by_loop = Some(vec![4, 0]); // Loop 0 W=4, Loop 1 full causal

    let (mb, sl) = (1, 16);
    let tokens = make_tokens(win_spec.vocab_size, mb, sl);
    let (mut core_w, engram_w) = init_deterministic(&win_spec, 985);
    activate_control_gates(&mut core_w);
    for (k, v) in core_w.iter_mut() {
        if k.ends_with(".o_gate_proj.weight") {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 0.06 * (((i as f32) * 0.37).cos());
            }
        }
    }
    let mut eng_full = build_cpu_engine(&win_spec, core_w.clone(), engram_w.clone(), mb, sl);
    let rep_full = eng_full.forward_backward_microbatch(&tokens, mb, sl).unwrap();
    let g_full = eng_full.download_gpu_grads_f32();
    let argmax_abs = |v: &[f32]| -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(i, _)| i).unwrap_or(0)
    };
    let probes: Vec<(&str, usize)> = vec![
        ("core_blocks.1.q_proj.weight", argmax_abs(&g_full["core_blocks.1.q_proj.weight"])),
        ("core_blocks.1.k_proj.weight", argmax_abs(&g_full["core_blocks.1.k_proj.weight"])),
        ("core_blocks.1.o_gate_proj.weight", argmax_abs(&g_full["core_blocks.1.o_gate_proj.weight"])),
        ("core_blocks.3.v_proj.weight", argmax_abs(&g_full["core_blocks.3.v_proj.weight"])),
    ];
    assert_fd_gradcheck(&win_spec, core_w.clone(), engram_w.clone(), &tokens, mb, sl, &probes, 2e-3, 1.5e-3, 2.5e-2);

    // Live-suffix autodiff parity (ckpt_stages = 4 places Core Loop 0 block 1 + Loop 1 into live autodiff suffix!)
    let mut eng_suf = build_cpu_engine(&win_spec, core_w, engram_w, mb, sl);
    eng_suf.set_ckpt_stages(4);
    let rep_suf = eng_suf.forward_backward_microbatch(&tokens, mb, sl).unwrap();
    assert!(
        (rep_suf.total_loss - rep_full.total_loss).abs() < 1e-5,
        "Windowed live-suffix loss diverged: suf={} full={}",
        rep_suf.total_loss,
        rep_full.total_loss
    );
    let g_suf = eng_suf.download_gpu_grads_f32();
    for check_k in [
        "core_blocks.1.q_proj.weight",
        "core_blocks.1.k_proj.weight",
        "core_blocks.3.v_proj.weight",
    ] {
        let md = g_full[check_k]
            .iter()
            .zip(g_suf[check_k].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(md < 1e-5, "Windowed live-suffix grad mismatch on {check_k}: {md:.3e}");
    }
}
