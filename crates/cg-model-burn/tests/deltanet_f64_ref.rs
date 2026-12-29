//! Independent True-`f64` Sequential Gated DeltaNet Reference & Directional-Derivative Verifier.
//!
//! Zero shared code with `fused_deltanet.rs` (no WY decomposition, no chunking, no CubeCL):
//! directly executes the textbook step-by-step recurrence in `f64`:
//!   S_t = exp(log_a_t) * S_{t-1}
//!   pred_t = S_t^T @ k_t
//!   S_t = S_t + beta_t * (k_t outer (v_t - pred_t))
//!   y_t = S_t^T @ q_t
//!
//! Verifies `fused_chunkwise_wy_fwd` + `fused_chunkwise_wy_bwd` across:
//! - Production `hd = 96`, `cs = 64`
//! - Boundary sequence lengths `T = 63, 64, 65, 129` (non-multiple, exact chunk, chunk+1, 2 chunks+1!)
//! - Both moderate decay (`non-saturation`) and aggressive decay (`near-saturation`) regimes
//! - Individual & joint `f64` central-difference directional derivatives for `(q, k, v, log_a, beta)`!

use burn::tensor::{DType, Tensor, TensorData};
use cg_engine::{BackendChoice, PrecisionMode};
use cg_model_burn::{
    cache::download_f32,
    kernels::fused_deltanet::{fused_chunkwise_wy_bwd, fused_chunkwise_wy_fwd},
    open_device,
};

struct XorRng(u64);
impl XorRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

/// Independent textbook `f64` sequential Gated DeltaNet forward pass.
/// Inputs:
/// - `q, k, v`: `[bh, t, hd]`
/// - `log_a, beta`: `[bh, t]`
/// Returns `y [bh, t, hd]` in `f64`.
fn sequential_deltanet_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    log_a: &[f64],
    beta: &[f64],
    bh: usize,
    t: usize,
    hd: usize,
) -> Vec<f64> {
    let mut y = vec![0.0_f64; bh * t * hd];
    let mut state = vec![0.0_f64; hd * hd];
    let mut pred = vec![0.0_f64; hd];

    for b in 0..bh {
        state.fill(0.0);
        for step in 0..t {
            let base = (b * t + step) * hd;
            let qt = &q[base..base + hd];
            let kt = &k[base..base + hd];
            let vt = &v[base..base + hd];
            let alpha = log_a[b * t + step].exp();
            let bt = beta[b * t + step];

            // 1. S = alpha * S
            for s in &mut state {
                *s *= alpha;
            }
            // 2. pred[j] = sum_i S[i, j] * k[i]
            pred.fill(0.0);
            for i in 0..hd {
                let ki = kt[i];
                let row = &state[i * hd..(i + 1) * hd];
                for j in 0..hd {
                    pred[j] += row[j] * ki;
                }
            }
            // 3. S[i, j] += beta * k[i] * (v[j] - pred[j])
            for i in 0..hd {
                let bki = bt * kt[i];
                let row = &mut state[i * hd..(i + 1) * hd];
                for j in 0..hd {
                    row[j] += bki * (vt[j] - pred[j]);
                }
            }
            // 4. y[j] = sum_i S[i, j] * q[i]
            let yt = &mut y[base..base + hd];
            for i in 0..hd {
                let qi = qt[i];
                let row = &state[i * hd..(i + 1) * hd];
                for j in 0..hd {
                    yt[j] += row[j] * qi;
                }
            }
        }
    }
    y
}

fn scalar_objective_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    log_a: &[f64],
    beta: &[f64],
    dy: &[f64],
    bh: usize,
    t: usize,
    hd: usize,
) -> f64 {
    let y = sequential_deltanet_f64(q, k, v, log_a, beta, bh, t, hd);
    y.iter().zip(dy.iter()).map(|(a, b)| a * b).sum()
}

fn normalize_rows_f64(buf: &mut [f64], rows: usize, hd: usize) {
    for r in 0..rows {
        let row = &mut buf[r * hd..(r + 1) * hd];
        let n = row.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in row {
            *x /= n;
        }
    }
}

fn verify_case(t: usize, hd: usize, cs: usize, seed: u64, log_a_lo: f64, log_a_hi: f64, beta_hi: f64) {
    let bh = 2usize;
    let mut rng = XorRng(seed);

    let mut q_f64: Vec<f64> = (0..bh * t * hd).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut k_f64: Vec<f64> = (0..bh * t * hd).map(|_| rng.uniform(-1.0, 1.0)).collect();
    normalize_rows_f64(&mut q_f64, bh * t, hd);
    normalize_rows_f64(&mut k_f64, bh * t, hd);
    let v_f64: Vec<f64> = (0..bh * t * hd).map(|_| rng.uniform(-0.8, 0.8)).collect();
    let la_f64: Vec<f64> = (0..bh * t).map(|_| rng.uniform(log_a_lo, log_a_hi)).collect();
    let bt_f64: Vec<f64> = (0..bh * t).map(|_| rng.uniform(0.05, beta_hi)).collect();
    let dy_f64: Vec<f64> = (0..bh * t * hd).map(|_| rng.uniform(-0.5, 0.5)).collect();

    // Round inputs to f32 first so both reference and fused implementation evaluate IDENTICAL f32 points!
    let q_f32: Vec<f32> = q_f64.iter().map(|&x| x as f32).collect();
    let k_f32: Vec<f32> = k_f64.iter().map(|&x| x as f32).collect();
    let v_f32: Vec<f32> = v_f64.iter().map(|&x| x as f32).collect();
    let la_f32: Vec<f32> = la_f64.iter().map(|&x| x as f32).collect();
    let bt_f32: Vec<f32> = bt_f64.iter().map(|&x| x as f32).collect();
    let dy_f32: Vec<f32> = dy_f64.iter().map(|&x| x as f32).collect();

    let q_ref_in: Vec<f64> = q_f32.iter().map(|&x| f64::from(x)).collect();
    let k_ref_in: Vec<f64> = k_f32.iter().map(|&x| f64::from(x)).collect();
    let v_ref_in: Vec<f64> = v_f32.iter().map(|&x| f64::from(x)).collect();
    let la_ref_in: Vec<f64> = la_f32.iter().map(|&x| f64::from(x)).collect();
    let bt_ref_in: Vec<f64> = bt_f32.iter().map(|&x| f64::from(x)).collect();
    let dy_ref_in: Vec<f64> = dy_f32.iter().map(|&x| f64::from(x)).collect();

    let y_ref = sequential_deltanet_f64(&q_ref_in, &k_ref_in, &v_ref_in, &la_ref_in, &bt_ref_in, bh, t, hd);

    let (dev, _) = open_device(BackendChoice::Cpu, PrecisionMode::F32, None).expect("cpu device");
    let q_t = Tensor::<3>::from_data(TensorData::new(q_f32, [bh, t, hd]), &dev);
    let k_t = Tensor::<3>::from_data(TensorData::new(k_f32, [bh, t, hd]), &dev);
    let v_t = Tensor::<3>::from_data(TensorData::new(v_f32, [bh, t, hd]), &dev);
    let la_t = Tensor::<3>::from_data(TensorData::new(la_f32, [bh, t, 1]), &dev);
    let bt_t = Tensor::<3>::from_data(TensorData::new(bt_f32, [bh, t, 1]), &dev);
    let dy_t = Tensor::<3>::from_data(TensorData::new(dy_f32, [bh, t, hd]), &dev);

    let (y_got_t, saved) = fused_chunkwise_wy_fwd(q_t, k_t, v_t, la_t, bt_t, cs, DType::F32, true);
    let y_got = download_f32(y_got_t.reshape([bh * t * hd]));

    let mut fwd_err_sq = 0.0_f64;
    let mut fwd_ref_sq = 0.0_f64;
    let mut fwd_max_abs = 0.0_f64;
    for (&g, &r) in y_got.iter().zip(y_ref.iter()) {
        let d = (f64::from(g) - r).abs();
        fwd_max_abs = fwd_max_abs.max(d);
        fwd_err_sq += d * d;
        fwd_ref_sq += r * r;
    }
    let fwd_rel = (fwd_err_sq / fwd_ref_sq.max(1e-18)).sqrt();
    assert!(
        fwd_rel < 2e-5 && fwd_max_abs < 2e-4,
        "DeltaNet f64 forward mismatch (T={t}, hd={hd}, cs={cs}): rel={fwd_rel:.3e}, max_abs={fwd_max_abs:.3e}"
    );

    // Analytical fused backward
    let (dq_t, dk_t, dv_t, dla_t, dbt_t) = fused_chunkwise_wy_bwd(dy_t, saved.expect("saved"), 1.0);
    let dq = download_f32(dq_t.reshape([bh * t * hd]));
    let dk = download_f32(dk_t.reshape([bh * t * hd]));
    let dv = download_f32(dv_t.reshape([bh * t * hd]));
    let dla = download_f32(dla_t.reshape([bh * t]));
    let dbt = download_f32(dbt_t.reshape([bh * t]));

    // Random unit-norm perturbation directions for true f64 directional derivative checks!
    let make_dir = |len: usize, r: &mut XorRng| -> Vec<f64> {
        let mut d: Vec<f64> = (0..len).map(|_| r.uniform(-1.0, 1.0)).collect();
        let n = d.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut d {
            *x /= n;
        }
        d
    };
    let dir_q = make_dir(bh * t * hd, &mut rng);
    let dir_k = make_dir(bh * t * hd, &mut rng);
    let dir_v = make_dir(bh * t * hd, &mut rng);
    let dir_la = make_dir(bh * t, &mut rng);
    let dir_bt = make_dir(bh * t, &mut rng);

    let dot = |g: &[f32], dir: &[f64]| -> f64 {
        g.iter().zip(dir.iter()).map(|(&a, &b)| f64::from(a) * b).sum()
    };
    let eps = 1e-6_f64;

    let check_dir = |label: &str, ana_dd: f64, lp: f64, lm: f64| {
        let fd_dd = (lp - lm) / (2.0 * eps);
        let abs_e = (ana_dd - fd_dd).abs();
        let rel_e = abs_e / ana_dd.abs().max(fd_dd.abs()).max(1e-6);
        assert!(
            rel_e < 2e-4 || abs_e < 2e-5,
            "DeltaNet f64 directional derivative mismatch [{label}] (T={t}, hd={hd}, cs={cs}): ana={ana_dd:.8e} fd={fd_dd:.8e} rel={rel_e:.3e}"
        );
    };

    let perturb = |base: &[f64], dir: &[f64], s: f64| -> Vec<f64> {
        base.iter().zip(dir.iter()).map(|(&b, &d)| b + s * d).collect()
    };

    // Individual directional derivative checks for ALL 5 inputs!
    check_dir(
        "q",
        dot(&dq, &dir_q),
        scalar_objective_f64(&perturb(&q_ref_in, &dir_q, eps), &k_ref_in, &v_ref_in, &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
        scalar_objective_f64(&perturb(&q_ref_in, &dir_q, -eps), &k_ref_in, &v_ref_in, &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
    );
    check_dir(
        "k",
        dot(&dk, &dir_k),
        scalar_objective_f64(&q_ref_in, &perturb(&k_ref_in, &dir_k, eps), &v_ref_in, &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
        scalar_objective_f64(&q_ref_in, &perturb(&k_ref_in, &dir_k, -eps), &v_ref_in, &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
    );
    check_dir(
        "v",
        dot(&dv, &dir_v),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &perturb(&v_ref_in, &dir_v, eps), &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &perturb(&v_ref_in, &dir_v, -eps), &la_ref_in, &bt_ref_in, &dy_ref_in, bh, t, hd),
    );
    check_dir(
        "log_a",
        dot(&dla, &dir_la),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &v_ref_in, &perturb(&la_ref_in, &dir_la, eps), &bt_ref_in, &dy_ref_in, bh, t, hd),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &v_ref_in, &perturb(&la_ref_in, &dir_la, -eps), &bt_ref_in, &dy_ref_in, bh, t, hd),
    );
    check_dir(
        "beta",
        dot(&dbt, &dir_bt),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &v_ref_in, &la_ref_in, &perturb(&bt_ref_in, &dir_bt, eps), &dy_ref_in, bh, t, hd),
        scalar_objective_f64(&q_ref_in, &k_ref_in, &v_ref_in, &la_ref_in, &perturb(&bt_ref_in, &dir_bt, -eps), &dy_ref_in, bh, t, hd),
    );

    // Joint directional derivative across ALL 5 inputs simultaneously!
    let ana_joint = dot(&dq, &dir_q) + dot(&dk, &dir_k) + dot(&dv, &dir_v) + dot(&dla, &dir_la) + dot(&dbt, &dir_bt);
    let lp_joint = scalar_objective_f64(
        &perturb(&q_ref_in, &dir_q, eps),
        &perturb(&k_ref_in, &dir_k, eps),
        &perturb(&v_ref_in, &dir_v, eps),
        &perturb(&la_ref_in, &dir_la, eps),
        &perturb(&bt_ref_in, &dir_bt, eps),
        &dy_ref_in, bh, t, hd,
    );
    let lm_joint = scalar_objective_f64(
        &perturb(&q_ref_in, &dir_q, -eps),
        &perturb(&k_ref_in, &dir_k, -eps),
        &perturb(&v_ref_in, &dir_v, -eps),
        &perturb(&la_ref_in, &dir_la, -eps),
        &perturb(&bt_ref_in, &dir_bt, -eps),
        &dy_ref_in, bh, t, hd,
    );
    check_dir("joint_all5", ana_joint, lp_joint, lm_joint);
    eprintln!("[deltanet-f64-ref PASS] T={t:3} hd={hd} cs={cs} log_a=[{log_a_lo},{log_a_hi}] | fwd_rel={fwd_rel:.2e} max_abs={fwd_max_abs:.2e}");
}

#[test]
fn deltanet_f64_reference_boundary_lengths_and_regimes() {
    // Non-saturation moderate-decay regime across ALL 4 boundary lengths at production hd=96, cs=64!
    for (i, &t) in [63usize, 64, 65, 129].iter().enumerate() {
        verify_case(t, 96, 64, 1001 + i as u64, -0.25, -0.02, 0.85);
    }
    // Strong-decay / high-beta stress regime (approaching chunk decay floor without clamping discontinuity!)
    for (i, &t) in [63usize, 65, 129].iter().enumerate() {
        verify_case(t, 96, 64, 2001 + i as u64, -0.30, -0.15, 0.98);
    }
}
