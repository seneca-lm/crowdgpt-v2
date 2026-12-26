use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use cg_proto::ModelSpec;
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::HashMap;

/// Precomputed GPU-resident RoPE tables, tiled causal attention masks, and DeltaNet WY masks.
/// Eliminates all per-block and per-chunk CPU mask allocations & PCIe uploads inside the hot loop.
pub struct StepCache {
    pub seq_len: usize,
    pub attn_tile: usize,
    pub rope_cos: Tensor<4>,
    pub rope_sin: Tensor<4>,
    pub rope_cos_2d: Tensor<2>,
    pub rope_sin_2d: Tensor<2>,
    /// Causal additive masks `[1, tile_rows, end_cols]` per query tile (`0.0` visible, `-1e9` masked).
    pub attn_masks: Vec<(usize, usize, Tensor<3>)>,
    /// Precomputed DeltaNet WY lower-triangular masks keyed by chunk size `n`.
    pub dn_masks: HashMap<usize, DeltaNetMasks>,
}

pub struct DeltaNetMasks {
    pub causal: Tensor<3>,
    pub strict: Tensor<3>,
    pub eye: Tensor<3>,
    /// Dyadic block-inversion link masks for `width = 1, 2, 4, ..., < n`.
    pub link_masks: Vec<(usize, Tensor<3>)>,
}

impl StepCache {
    pub fn new(spec: &ModelSpec, seq_len: usize, attn_tile: usize, device: &Device) -> Self {
        let hd = spec.head_dim;
        let half = hd / 2;

        // RoPE cos/sin in FP32: shape [1, seq_len, head_dim / 2, 1]
        let mut cos = Vec::with_capacity(seq_len * half);
        let mut sin = Vec::with_capacity(seq_len * half);
        for pos in 0..seq_len {
            for j in 0..half {
                let inv_freq = 1.0_f32 / spec.rope_theta.powf((2 * j) as f32 / hd as f32);
                let angle = pos as f32 * inv_freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let rope_cos_2d = Tensor::<2>::from_data(TensorData::new(cos, [seq_len, half]), device);
        let rope_sin_2d = Tensor::<2>::from_data(TensorData::new(sin, [seq_len, half]), device);
        let rope_cos = rope_cos_2d.clone().reshape([1, seq_len, half, 1]);
        let rope_sin = rope_sin_2d.clone().reshape([1, seq_len, half, 1]);

        // Precompute tiled causal attention masks
        let mut attn_masks = Vec::new();
        for start in (0..seq_len).step_by(attn_tile) {
            let n = attn_tile.min(seq_len - start);
            let end = start + n;
            let mask: Vec<f32> = (0..n * end)
                .map(|idx| {
                    let row = start + idx / end;
                    let col = idx % end;
                    if row >= col { 0.0 } else { -1.0e9 }
                })
                .collect();
            let t = Tensor::<3>::from_data(TensorData::new(mask, [1, n, end]), device);
            attn_masks.push((start, n, t));
        }

        // Precompute DeltaNet chunk masks for full chunk_size and any tail remainder
        let mut dn_masks = HashMap::new();
        if spec.use_deltanet {
            let cs = spec.deltanet_chunk_size.max(16).min(seq_len);
            dn_masks.insert(cs, DeltaNetMasks::build(cs, device));
            let rem = seq_len % cs;
            if rem > 0 {
                dn_masks.entry(rem).or_insert_with(|| DeltaNetMasks::build(rem, device));
            }
        }

        Self {
            seq_len,
            attn_tile,
            rope_cos,
            rope_sin,
            rope_cos_2d,
            rope_sin_2d,
            attn_masks,
            dn_masks,
        }
    }
}

impl DeltaNetMasks {
    pub fn build(n: usize, device: &Device) -> Self {
        let mut causal_v = vec![0.0_f32; n * n];
        let mut strict_v = vec![0.0_f32; n * n];
        let mut eye_v = vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let idx = r * n + c;
                if r >= c {
                    causal_v[idx] = 1.0;
                }
                if r > c {
                    strict_v[idx] = 1.0;
                }
                if r == c {
                    eye_v[idx] = 1.0;
                }
            }
        }
        let causal = Tensor::<3>::from_data(TensorData::new(causal_v, [1, n, n]), device);
        let strict = Tensor::<3>::from_data(TensorData::new(strict_v, [1, n, n]), device);
        let eye = Tensor::<3>::from_data(TensorData::new(eye_v, [1, n, n]), device);

        let mut link_masks = Vec::new();
        let mut width = 1;
        while width < n {
            let links: Vec<f32> = (0..n * n)
                .map(|i| {
                    let r = (i / n) / width;
                    let c = (i % n) / width;
                    if r % 2 == 1 && c + 1 == r { 1.0 } else { 0.0 }
                })
                .collect();
            let t = Tensor::<3>::from_data(TensorData::new(links, [1, n, n]), device);
            link_masks.push((width, t));
            width *= 2;
        }

        Self {
            causal,
            strict,
            eye,
            link_masks,
        }
    }
}

pub fn upload_f32_1d(values: &[f32], device: &Device, dtype: DType) -> Tensor<1> {
    const PAR_CHUNK: usize = 65_536;
    match dtype {
        DType::F32 => {
            Tensor::<1>::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
        }
        DType::F16 => {
            let mut bytes = vec![0u8; values.len() * 2];
            if values.len() >= PAR_CHUNK * 2 {
                bytes
                    .par_chunks_mut(PAR_CHUNK * 2)
                    .zip(values.par_chunks(PAR_CHUNK))
                    .for_each(|(dst_c, src_c)| {
                        for (dst, &v) in dst_c.chunks_exact_mut(2).zip(src_c.iter()) {
                            dst.copy_from_slice(&f16::from_f32(v).to_le_bytes());
                        }
                    });
            } else {
                for (dst, &v) in bytes.chunks_exact_mut(2).zip(values.iter()) {
                    dst.copy_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            let t = Tensor::<1>::from_data(
                TensorData::from_bytes_vec(bytes, [values.len()], DType::F16),
                (device, DType::F16),
            );
            debug_assert_eq!(t.dtype(), DType::F16);
            t
        }
        DType::BF16 => {
            let mut bytes = vec![0u8; values.len() * 2];
            if values.len() >= PAR_CHUNK * 2 {
                bytes
                    .par_chunks_mut(PAR_CHUNK * 2)
                    .zip(values.par_chunks(PAR_CHUNK))
                    .for_each(|(dst_c, src_c)| {
                        for (dst, &v) in dst_c.chunks_exact_mut(2).zip(src_c.iter()) {
                            dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                        }
                    });
            } else {
                for (dst, &v) in bytes.chunks_exact_mut(2).zip(values.iter()) {
                    dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            let t = Tensor::<1>::from_data(
                TensorData::from_bytes_vec(bytes, [values.len()], DType::BF16),
                (device, DType::BF16),
            );
            debug_assert_eq!(t.dtype(), DType::BF16);
            t
        }
        other => {
            let t = Tensor::<1>::from_data(TensorData::new(values.to_vec(), [values.len()]), device);
            t.cast(other)
        }
    }
}

pub fn download_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    let t = if tensor.dtype() == DType::F32 {
        tensor
    } else {
        tensor.cast(DType::F32)
    };
    t.into_data()
        .try_into_vec::<f32>()
        .expect("f32 tensor download")
}

pub fn upload_ids_2d(data: Vec<i64>, b: usize, t: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(data, [b, t]), device)
}
