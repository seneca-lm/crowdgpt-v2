/// Causal 2-gram + 3-gram Engram hashing and host-RAM table lookup/scatter.
/// Keeps the 350M-parameter Engram table completely off consumer 8 GB GPUs.
pub struct HostEngramTable {
    pub buckets: usize,
    pub dim: usize,
    pub weights: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub grad_rows: Vec<(usize, Vec<f32>)>,
}

impl HostEngramTable {
    pub fn new(buckets: usize, dim: usize, weights: Vec<f32>) -> Self {
        assert_eq!(weights.len(), buckets * dim);
        Self {
            buckets,
            dim,
            m: vec![0.0; buckets * dim],
            v: vec![0.0; buckets * dim],
            weights,
            grad_rows: Vec::new(),
        }
    }

    /// Computes `[h2_rows, h3_rows]` identically to Crowd-v1.7 `CompactEngramTable`.
    pub fn hashes(tokens: &[i64], batch: usize, seq_len: usize, buckets: usize) -> [Vec<usize>; 2] {
        let mut h2 = Vec::with_capacity(batch * seq_len);
        let mut h3 = Vec::with_capacity(batch * seq_len);
        let m = buckets as i64;
        for row in tokens.chunks_exact(seq_len) {
            let (mut prev1, mut prev2) = (0_i64, 0_i64);
            for &id in row {
                let pair = (id.wrapping_mul(1_000_003)) ^ (prev1.wrapping_mul(2_654_435_761));
                let b2 = pair.rem_euclid(m) as usize;
                let b3 = (pair ^ (prev2.wrapping_mul(1_597_334_677))).rem_euclid(m) as usize;
                h2.push(b2);
                h3.push(b3);
                prev2 = prev1;
                prev1 = id;
            }
        }
        [h2, h3]
    }

    /// Gathers `0.5 * (table[h2] + table[h3])` directly in host RAM -> flat `[B * T * engram_dim]`.
    pub fn lookup(&self, h2: &[usize], h3: &[usize]) -> Vec<f32> {
        let n = h2.len();
        let d = self.dim;
        let mut out = vec![0.0_f32; n * d];
        for i in 0..n {
            let r2 = &self.weights[h2[i] * d..(h2[i] + 1) * d];
            let r3 = &self.weights[h3[i] * d..(h3[i] + 1) * d];
            let dst = &mut out[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] = 0.5 * (r2[j] + r3[j]);
            }
        }
        out
    }

    /// Accumulates sparse row gradients from GPU `d_engram` (`[B * T * engram_dim]`).
    pub fn scatter_grad(&mut self, h2: &[usize], h3: &[usize], d_engram: &[f32]) {
        let d = self.dim;
        for i in 0..h2.len() {
            let g_slice = &d_engram[i * d..(i + 1) * d];
            let half_g: Vec<f32> = g_slice.iter().map(|&x| 0.5 * x).collect();
            self.grad_rows.push((h2[i], half_g.clone()));
            self.grad_rows.push((h3[i], half_g));
        }
    }

    pub fn zero_grads(&mut self) {
        self.grad_rows.clear();
    }

    pub fn has_non_finite_grads(&self) -> bool {
        self.grad_rows
            .iter()
            .any(|(_, g)| g.iter().any(|x| !x.is_finite()))
    }

    /// Sparse AdamW update ONLY over rows touched in this optimizer window (microseconds instead of scanning 350M!).
    pub fn apply_sparse_adamw(
        &mut self,
        step: u64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        grad_scale: f32,
    ) {
        if self.grad_rows.is_empty() {
            return;
        }
        use std::collections::HashMap;
        let d = self.dim;
        let mut merged: HashMap<usize, Vec<f32>> = HashMap::new();
        for (row, g) in self.grad_rows.drain(..) {
            let entry = merged.entry(row).or_insert_with(|| vec![0.0; d]);
            for j in 0..d {
                entry[j] += g[j] * grad_scale;
            }
        }
        let t = step as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let step_size = lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();

        for (row, g) in merged {
            let base = row * d;
            for j in 0..d {
                let idx = base + j;
                let gj = g[j];
                let m = beta1 * self.m[idx] + (1.0 - beta1) * gj;
                let v = beta2 * self.v[idx] + (1.0 - beta2) * gj * gj;
                self.m[idx] = m;
                self.v[idx] = v;
                self.weights[idx] -= step_size * (m / (v.sqrt() * inv_sqrt_bc2 + eps));
            }
        }
    }
}
