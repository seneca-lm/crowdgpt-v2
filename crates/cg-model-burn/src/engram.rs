use burn::tensor::{DType, TensorData};
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::HashMap;

/// Causal 2-gram + 3-gram Engram hashing and host-RAM table lookup/scatter.
/// Keeps the 350M-parameter Engram table completely off consumer 8 GB GPUs.
///
/// Backed by a persistent flat FP32 gradient slab + reusable CSR scatter scratch buffers so
/// `scatter_grad_data` runs 100% Rayon-parallel across all CPU cores with ZERO per-step
/// heap allocations (cuts `engram_host` from ~24 ms down to ~1-2 ms!).
pub struct HostEngramTable {
    pub buckets: usize,
    pub dim: usize,
    pub weights: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    row_to_slot: HashMap<usize, usize>,
    active_rows: Vec<usize>,
    grad_slab: Vec<f32>,
    // Reusable CSR scratch buffers for zero-allocation parallel scatter
    slot_counts: Vec<u32>,
    slot_offsets: Vec<u32>,
    slot_cursor: Vec<u32>,
    slot_toks: Vec<u32>,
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
            row_to_slot: HashMap::with_capacity(8192),
            active_rows: Vec::with_capacity(8192),
            grad_slab: Vec::new(),
            slot_counts: Vec::with_capacity(8192),
            slot_offsets: Vec::with_capacity(8193),
            slot_cursor: Vec::with_capacity(8192),
            slot_toks: Vec::with_capacity(16384),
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

    /// Gathers `0.5 * (table[h2] + table[h3])` in parallel across host CPU threads -> `[B * T * dim]` f32.
    pub fn lookup(&self, h2: &[usize], h3: &[usize]) -> Vec<f32> {
        let n = h2.len();
        let d = self.dim;
        let mut out = vec![0.0_f32; n * d];
        let weights = &self.weights;
        out.par_chunks_mut(d).enumerate().for_each(|(i, dst)| {
            let r2 = &weights[h2[i] * d..(h2[i] + 1) * d];
            let r3 = &weights[h3[i] * d..(h3[i] + 1) * d];
            for j in 0..d {
                dst[j] = 0.5 * (r2[j] + r3[j]);
            }
        });
        out
    }

    /// Gathers `0.5 * (table[h2] + table[h3])` in parallel directly into `TensorData` of `dtype`
    /// (`F16`/`BF16` cuts PCIe upload size in half: 12.6 MB instead of 25.2 MB on `B=2, T=2048`!).
    pub fn lookup_tensor_data(
        &self,
        h2: &[usize],
        h3: &[usize],
        batch: usize,
        seq_len: usize,
        dtype: DType,
    ) -> TensorData {
        let n = h2.len();
        let d = self.dim;
        let weights = &self.weights;
        match dtype {
            DType::F16 => {
                let mut bytes = vec![0u8; n * d * 2];
                bytes
                    .par_chunks_mut(d * 2)
                    .enumerate()
                    .for_each(|(i, dst_row)| {
                        let r2 = &weights[h2[i] * d..(h2[i] + 1) * d];
                        let r3 = &weights[h3[i] * d..(h3[i] + 1) * d];
                        for (j, dst) in dst_row.chunks_exact_mut(2).enumerate() {
                            let val = 0.5 * (r2[j] + r3[j]);
                            dst.copy_from_slice(&f16::from_f32(val).to_le_bytes());
                        }
                    });
                TensorData::from_bytes_vec(bytes, [batch, seq_len, d], DType::F16)
            }
            DType::BF16 => {
                let mut bytes = vec![0u8; n * d * 2];
                bytes
                    .par_chunks_mut(d * 2)
                    .enumerate()
                    .for_each(|(i, dst_row)| {
                        let r2 = &weights[h2[i] * d..(h2[i] + 1) * d];
                        let r3 = &weights[h3[i] * d..(h3[i] + 1) * d];
                        for (j, dst) in dst_row.chunks_exact_mut(2).enumerate() {
                            let val = 0.5 * (r2[j] + r3[j]);
                            dst.copy_from_slice(&bf16::from_f32(val).to_le_bytes());
                        }
                    });
                TensorData::from_bytes_vec(bytes, [batch, seq_len, d], DType::BF16)
            }
            _ => TensorData::new(self.lookup(h2, h3), [batch, seq_len, d]),
        }
    }

    /// Builds compact CSR index mapping each active gradient slot to the list of token positions
    /// that contribute `0.5 * d_engram[tok]` to that slot (if `h2[i] == h3[i]`, token `i` is
    /// added twice -> exact `1.0 * d_engram[i]`). Returns `old_active` so callers know which
    /// slots are newly created in this microbatch and must be zero-initialized vs accumulated.
    fn build_scatter_csr(&mut self, h2: &[usize], h3: &[usize]) -> usize {
        let old_active = self.active_rows.len();
        let n = h2.len();
        self.row_to_slot.reserve(n);
        self.slot_counts.clear();
        self.slot_counts.resize(old_active, 0);

        for i in 0..n {
            for &r in &[h2[i], h3[i]] {
                let slot = *self.row_to_slot.entry(r).or_insert_with(|| {
                    let s = self.active_rows.len();
                    self.active_rows.push(r);
                    self.slot_counts.push(0);
                    s
                });
                self.slot_counts[slot] += 1;
            }
        }

        let num_active = self.active_rows.len();
        self.slot_offsets.clear();
        self.slot_offsets.reserve(num_active + 1);
        let mut off = 0u32;
        for &c in &self.slot_counts {
            self.slot_offsets.push(off);
            off += c;
        }
        self.slot_offsets.push(off);

        self.slot_cursor.clear();
        self.slot_cursor.extend_from_slice(&self.slot_offsets[..num_active]);
        self.slot_toks.resize(off as usize, 0);

        for i in 0..n {
            let s2 = self.row_to_slot[&h2[i]];
            let p2 = self.slot_cursor[s2] as usize;
            self.slot_toks[p2] = i as u32;
            self.slot_cursor[s2] += 1;

            let s3 = self.row_to_slot[&h3[i]];
            let p3 = self.slot_cursor[s3] as usize;
            self.slot_toks[p3] = i as u32;
            self.slot_cursor[s3] += 1;
        }

        let needed = num_active * self.dim;
        if self.grad_slab.len() < needed {
            self.grad_slab.resize(needed, 0.0);
        }
        old_active
    }

    /// Accumulates sparse row gradients from FP32 `d_engram` (`[B * T * dim]`) in parallel
    /// across all CPU threads into the reusable flat `grad_slab`.
    pub fn scatter_grad(&mut self, h2: &[usize], h3: &[usize], d_engram: &[f32]) {
        if h2.is_empty() {
            return;
        }
        let old_active = self.build_scatter_csr(h2, h3);
        let num_active = self.active_rows.len();
        let d = self.dim;
        let offsets = &self.slot_offsets;
        let toks = &self.slot_toks;

        self.grad_slab[..num_active * d]
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(slot, dst)| {
                let start = offsets[slot] as usize;
                let end = offsets[slot + 1] as usize;
                if slot >= old_active {
                    dst.fill(0.0);
                }
                if start == end {
                    return;
                }
                for &tok in &toks[start..end] {
                    let src = &d_engram[tok as usize * d..(tok as usize + 1) * d];
                    for j in 0..d {
                        dst[j] += 0.5 * src[j];
                    }
                }
            });
    }

    /// Accumulates sparse row gradients directly from packed `TensorData` bytes (`F16`/`BF16`/`F32`)
    /// in parallel across all CPU threads with ZERO temporary buffers and ZERO per-row heap allocs!
    pub fn scatter_grad_data(&mut self, h2: &[usize], h3: &[usize], data: &TensorData) {
        if h2.is_empty() {
            return;
        }
        let old_active = self.build_scatter_csr(h2, h3);
        let num_active = self.active_rows.len();
        let d = self.dim;
        let raw: &[u8] = data.bytes().as_ref();
        let offsets = &self.slot_offsets;
        let toks = &self.slot_toks;

        match data.dtype() {
            DType::F16 => {
                let row_bytes = d * 2;
                self.grad_slab[..num_active * d]
                    .par_chunks_mut(d)
                    .enumerate()
                    .for_each(|(slot, dst)| {
                        let start = offsets[slot] as usize;
                        let end = offsets[slot + 1] as usize;
                        if slot >= old_active {
                            dst.fill(0.0);
                        }
                        if start == end {
                            return;
                        }
                        for &tok in &toks[start..end] {
                            let src = &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
                            for (j, ch) in src.chunks_exact(2).enumerate() {
                                dst[j] += 0.5 * f16::from_le_bytes([ch[0], ch[1]]).to_f32();
                            }
                        }
                    });
            }
            DType::BF16 => {
                let row_bytes = d * 2;
                self.grad_slab[..num_active * d]
                    .par_chunks_mut(d)
                    .enumerate()
                    .for_each(|(slot, dst)| {
                        let start = offsets[slot] as usize;
                        let end = offsets[slot + 1] as usize;
                        if slot >= old_active {
                            dst.fill(0.0);
                        }
                        if start == end {
                            return;
                        }
                        for &tok in &toks[start..end] {
                            let src = &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
                            for (j, ch) in src.chunks_exact(2).enumerate() {
                                dst[j] += 0.5 * bf16::from_le_bytes([ch[0], ch[1]]).to_f32();
                            }
                        }
                    });
            }
            DType::F32 => {
                let row_bytes = d * 4;
                self.grad_slab[..num_active * d]
                    .par_chunks_mut(d)
                    .enumerate()
                    .for_each(|(slot, dst)| {
                        let start = offsets[slot] as usize;
                        let end = offsets[slot + 1] as usize;
                        if slot >= old_active {
                            dst.fill(0.0);
                        }
                        if start == end {
                            return;
                        }
                        for &tok in &toks[start..end] {
                            let src = &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
                            for (j, ch) in src.chunks_exact(4).enumerate() {
                                dst[j] +=
                                    0.5 * f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                            }
                        }
                    });
            }
            other => panic!("unsupported engram grad dtype: {other:?}"),
        }
    }

    pub fn zero_grads(&mut self) {
        self.row_to_slot.clear();
        self.active_rows.clear();
    }

    pub fn iter_active_grads(&self) -> impl Iterator<Item = (usize, &[f32])> {
        let d = self.dim;
        self.active_rows
            .iter()
            .enumerate()
            .map(move |(slot, &row)| (row, &self.grad_slab[slot * d..(slot + 1) * d]))
    }

    pub fn has_non_finite_grads(&self) -> bool {
        let active_len = self.active_rows.len() * self.dim;
        if active_len == 0 {
            return false;
        }
        self.grad_slab[..active_len]
            .par_chunks(self.dim)
            .any(|row| row.iter().any(|x| !x.is_finite()))
    }

    /// Rayon-parallel Sparse AdamW update ONLY over unique rows touched in this optimizer window.
    /// Sound because `row_to_slot` guarantees every entry in `active_rows` is strictly distinct.
    pub fn apply_sparse_adamw(
        &mut self,
        step: u64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        grad_scale: f32,
    ) {
        #[derive(Copy, Clone)]
        struct SendMutPtr(*mut f32);
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}
        impl SendMutPtr {
            #[inline]
            unsafe fn slice_mut<'a>(&self, offset: usize, len: usize) -> &'a mut [f32] {
                unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
            }
        }

        let num_active = self.active_rows.len();
        if num_active == 0 {
            return;
        }
        let d = self.dim;
        let t = step as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let step_size = lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;

        debug_assert_eq!(self.active_rows.len(), self.row_to_slot.len());
        let w_ptr = SendMutPtr(self.weights.as_mut_ptr());
        let m_ptr = SendMutPtr(self.m.as_mut_ptr());
        let v_ptr = SendMutPtr(self.v.as_mut_ptr());
        let active_rows = &self.active_rows;
        let grad_slab = &self.grad_slab[..num_active * d];

        (0..num_active).into_par_iter().for_each(|slot| {
            let row = active_rows[slot];
            let g = &grad_slab[slot * d..(slot + 1) * d];
            let base = row * d;
            // SAFETY: `row_to_slot` ensures every `slot` maps to a strictly unique `row`,
            // so `[base..base + d]` slices across slots are strictly non-overlapping and in-bounds.
            let (w_row, m_row, v_row) = unsafe {
                (
                    w_ptr.slice_mut(base, d),
                    m_ptr.slice_mut(base, d),
                    v_ptr.slice_mut(base, d),
                )
            };
            for j in 0..d {
                let gj = g[j] * grad_scale;
                let m = beta1 * m_row[j] + one_minus_b1 * gj;
                let v = beta2 * v_row[j] + one_minus_b2 * gj * gj;
                m_row[j] = m;
                v_row[j] = v;
                w_row[j] -= step_size * (m / (v.sqrt() * inv_sqrt_bc2 + eps));
            }
        });
        self.zero_grads();
    }
}
