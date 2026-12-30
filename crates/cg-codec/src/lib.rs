//! `CGPT2` Wire Format & Checkpoint-Diff Engine for CrowdGPT v2.
//!
//! Container format (`MAGIC = b"CGPT2\0\0\1"`):
//! - Fixed 104-byte header with `base_step`, `target_step`, `model_spec_sha256`, `flags`,
//!   `tensor_count`, `payload_len`, and `payload_sha256` (verified BEFORE decompression!).
//! - Per-tensor hybrid encoding:
//!   - `Tag 0x01` (`LosslessF32`): 1D control tensors (RMSNorm, Loop-FiLM, Biases, Gates, Router)
//!     stored losslessly in FP32 (0% quantization error, < 1% of payload).
//!   - `Tag 0x02` (`BlockInt4G32Zstd`): 2D weight matrices quantized in 32-element groups with a
//!     per-tensor FP32 global scale + per-block FP16 normalized scale (eliminating FP16 scale
//!     underflow on small DiLoCo pseudo-gradients!) + packed 4-bit symmetric nibbles + parallel
//!     chunked Zstd across all CPU cores (< 300ms pack/unpack on 661M params).
//!   - `Tag 0x03` (`BlockSparseTopKInt4Zstd`): optional top-k block-sparsity (keeps highest-energy
//!     32-element blocks) + INT4 + parallel Zstd for slow home uplinks (< 100-150 MB on 1B-3B).

use anyhow::{Context, Result, bail};
use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

pub mod spk3;

pub const CGPT2_MAGIC: &[u8; 8] = b"CGPT2\0\0\x01";
pub const CGPT2_HEADER_LEN: usize = 108;

pub const FLAG_IS_CHECKPOINT_DIFF: u32 = 1 << 0;
pub const FLAG_SPARSE_TOPK: u32 = 1 << 1;

pub const TAG_LOSSLESS_F32: u8 = 0x01;
pub const TAG_BLOCK_INT4_G32_ZSTD: u8 = 0x02;
pub const TAG_BLOCK_SPARSE_TOPK_INT4_ZSTD: u8 = 0x03;
/// Blockwise signed INT8 (`q in [-127, +127]`, g=32) + parallel Zstd used for chained
/// server->volunteer `Checkpoint-Diffs` (`18x` lower per-hop drift than INT4 while keeping
/// frozen anchor slices near-zero bytes under Zstd!).
pub const TAG_BLOCK_INT8_G32_ZSTD: u8 = 0x04;

pub const GROUP_SIZE: usize = 32;
/// 65,536 blocks = 2,097,152 floats (~1.18 MiB raw INT4) per parallel Zstd chunk.
/// Saturates all CPU cores evenly even on huge tensors like `embed_tokens.weight` (100M params).
const ZSTD_CHUNK_BLOCKS: usize = 65_536;
const BYTES_PER_DENSE_BLOCK: usize = 2 + GROUP_SIZE / 2; // 18 bytes
const BYTES_PER_INT8_BLOCK: usize = 2 + GROUP_SIZE; // 34 bytes
const BYTES_PER_SPARSE_BLOCK: usize = 4 + 2 + GROUP_SIZE / 2; // 22 bytes

#[derive(Debug, Clone, Copy)]
pub struct Cgpt2EncodeConfig {
    pub zstd_level: i32,
    /// Optional top-k block keep ratio in `(0.0, 1.0)` (e.g. `Some(0.20)` keeps top 20% energy blocks).
    pub sparse_keep_ratio: Option<f32>,
    pub is_checkpoint_diff: bool,
}

impl Default for Cgpt2EncodeConfig {
    fn default() -> Self {
        Self {
            zstd_level: 1,
            sparse_keep_ratio: None,
            is_checkpoint_diff: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cgpt2Header {
    pub flags: u32,
    pub base_step: u64,
    pub target_step: u64,
    pub model_spec_sha256: String,
    pub tensor_count: u32,
    pub zstd_level: i32,
    pub payload_len: u64,
    pub payload_sha256: String,
}

#[derive(Debug, Clone)]
pub struct DecodedCgpt2 {
    pub header: Cgpt2Header,
    pub tensors: BTreeMap<String, Vec<f32>>,
}

/// Returns true if a parameter should be stored losslessly in FP32 (1D control tensors, biases,
/// norms, loop FiLM, gates, router weights/keys/load_bias, per-loop alpha, GQA output gates).
pub fn is_lossless_control_tensor(name: &str, len: usize) -> bool {
    len < 256
        || name.ends_with(".bias")
        || name.contains("norm")
        || name.contains("loop_film")
        || name.contains("loop_cond")
        || name.ends_with("v_res_alpha")
        || name.ends_with("engram.gate")
        || name.ends_with(".moe.router.weight")
        || name.ends_with(".moe.router.keys")
        || name.ends_with(".moe.router.load_bias")
        || name.ends_with(".moe.alpha")
        || name.ends_with(".o_gate_proj.weight")
        || name.contains("alpha_proj")
        || name.contains("beta_proj")
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn parse_sha256_bytes(hex_str: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(hex_str.trim()).context("decode model_spec_sha256 hex")?;
    raw.try_into()
        .map_err(|_| anyhow::anyhow!("model_spec_sha256 must be 32 bytes (64 hex chars)"))
}

#[inline]
fn quantize_block_into(block: &[f32], inv_tensor_scale_7: f32, dst: &mut [u8]) {
    let mut bmax = 0.0_f32;
    for &v in block {
        let a = v.abs();
        if a > bmax {
            bmax = a;
        }
    }
    if bmax == 0.0 || !bmax.is_finite() || inv_tensor_scale_7 == 0.0 {
        dst[..BYTES_PER_DENSE_BLOCK].fill(0);
        return;
    }
    // Astra `idea_020`: `inv_tensor_scale_7 = 7.0 / max_abs`, so local relative block scale is
    // `bmax / max_abs = (bmax * inv_tensor_scale_7) / 7.0` (NOT `* 7.0` which saturated `rel=1`!).
    let rel_f16 = f16::from_f32((bmax * inv_tensor_scale_7 / 7.0).clamp(0.0, 1.0));
    let rel = rel_f16.to_f32();
    dst[0..2].copy_from_slice(&rel_f16.to_le_bytes());

    if rel == 0.0 {
        dst[2..BYTES_PER_DENSE_BLOCK].fill(0);
        return;
    }
    // eff_scale = (tensor_max / 7.0) * rel -> inv_eff = (7.0 / tensor_max) / rel
    let inv_eff = inv_tensor_scale_7 / rel;
    let packed = &mut dst[2..BYTES_PER_DENSE_BLOCK];
    packed.fill(0);
    for (idx, &v) in block.iter().enumerate() {
        let q = (v * inv_eff).round().clamp(-7.0, 7.0) as i8;
        let nib = (q + 7) as u8;
        let byte_i = idx >> 1;
        if (idx & 1) == 0 {
            packed[byte_i] = nib;
        } else {
            packed[byte_i] |= nib << 4;
        }
    }
}

#[inline]
fn dequantize_block_into(src: &[u8], tensor_scale: f32, dst: &mut [f32]) {
    let rel = f16::from_le_bytes([src[0], src[1]]).to_f32();
    let eff = tensor_scale * rel;
    if eff == 0.0 {
        dst.fill(0.0);
        return;
    }
    let packed = &src[2..BYTES_PER_DENSE_BLOCK];
    for (idx, out) in dst.iter_mut().enumerate() {
        let byte = packed[idx >> 1];
        let nib = if (idx & 1) == 0 { byte & 0x0F } else { byte >> 4 };
        let q = (nib as i8) - 7;
        *out = f32::from(q) * eff;
    }
}

fn encode_dense_int4_zstd(data: &[f32], zstd_level: i32) -> Result<Vec<u8>> {
    let numel = data.len();
    let n_blocks = numel.div_ceil(GROUP_SIZE);
    let max_abs = data
        .par_iter()
        .fold(|| 0.0_f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc })
        .reduce(|| 0.0_f32, f32::max);
    let tensor_scale = max_abs / 7.0;
    let inv_tensor_scale_7 = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };

    let num_chunks = n_blocks.div_ceil(ZSTD_CHUNK_BLOCKS).max(1);
    let compressed_chunks: Vec<Result<Vec<u8>>> = (0..num_chunks)
        .into_par_iter()
        .map(|ci| {
            let b_start = ci * ZSTD_CHUNK_BLOCKS;
            let b_end = (b_start + ZSTD_CHUNK_BLOCKS).min(n_blocks);
            let count = b_end - b_start;
            let mut raw = vec![0u8; count * BYTES_PER_DENSE_BLOCK];
            for local_b in 0..count {
                let g_start = (b_start + local_b) * GROUP_SIZE;
                let g_end = (g_start + GROUP_SIZE).min(numel);
                quantize_block_into(
                    &data[g_start..g_end],
                    inv_tensor_scale_7,
                    &mut raw[local_b * BYTES_PER_DENSE_BLOCK..(local_b + 1) * BYTES_PER_DENSE_BLOCK],
                );
            }
            zstd::bulk::compress(&raw, zstd_level).context("zstd compress dense INT4 chunk")
        })
        .collect();

    let mut out = Vec::new();
    out.extend_from_slice(&tensor_scale.to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    for res in compressed_chunks {
        let c = res?;
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(&c);
    }
    Ok(out)
}

fn decode_dense_int4_zstd(frame: &[u8], numel: usize) -> Result<Vec<f32>> {
    if frame.len() < 8 {
        bail!("truncated dense INT4 frame");
    }
    let tensor_scale = f32::from_le_bytes(frame[0..4].try_into().unwrap());
    let num_chunks = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    let n_blocks = numel.div_ceil(GROUP_SIZE);

    let mut slices: Vec<(usize, usize, &[u8])> = Vec::with_capacity(num_chunks);
    let mut cursor = 8usize;
    for ci in 0..num_chunks {
        if cursor + 4 > frame.len() {
            bail!("truncated dense INT4 chunk header");
        }
        let clen = u32::from_le_bytes(frame[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + clen > frame.len() {
            bail!("truncated dense INT4 chunk payload");
        }
        let b_start = ci * ZSTD_CHUNK_BLOCKS;
        let b_end = (b_start + ZSTD_CHUNK_BLOCKS).min(n_blocks);
        slices.push((b_start, b_end, &frame[cursor..cursor + clen]));
        cursor += clen;
    }

    let decoded_chunks: Vec<Result<Vec<f32>>> = slices
        .into_par_iter()
        .map(|(b_start, b_end, cbytes)| {
            let count = b_end - b_start;
            let raw_cap = count * BYTES_PER_DENSE_BLOCK;
            let raw = zstd::bulk::decompress(cbytes, raw_cap)
                .context("zstd decompress dense INT4 chunk")?;
            if raw.len() != raw_cap {
                bail!("dense INT4 chunk decompressed {} bytes, expected {raw_cap}", raw.len());
            }
            let elem_start = b_start * GROUP_SIZE;
            let elem_end = (b_end * GROUP_SIZE).min(numel);
            let mut out = vec![0.0_f32; elem_end - elem_start];
            for local_b in 0..count {
                let off = local_b * GROUP_SIZE;
                let end = (off + GROUP_SIZE).min(out.len());
                dequantize_block_into(
                    &raw[local_b * BYTES_PER_DENSE_BLOCK..(local_b + 1) * BYTES_PER_DENSE_BLOCK],
                    tensor_scale,
                    &mut out[off..end],
                );
            }
            Ok(out)
        })
        .collect();

    let mut full = Vec::with_capacity(numel);
    for c in decoded_chunks {
        full.extend_from_slice(&c?);
    }
    full.truncate(numel);
    Ok(full)
}

#[inline]
fn quantize_int8_block_into(block: &[f32], inv_tensor_scale_127: f32, dst: &mut [u8]) {
    let mut bmax = 0.0_f32;
    for &v in block {
        let a = v.abs();
        if a > bmax {
            bmax = a;
        }
    }
    if bmax == 0.0 || !bmax.is_finite() || inv_tensor_scale_127 == 0.0 {
        dst[..BYTES_PER_INT8_BLOCK].fill(0);
        return;
    }
    // Astra `idea_020`: `inv_tensor_scale_127 = 127.0 / max_abs`, so local relative block scale is
    // `bmax / max_abs = (bmax * inv_tensor_scale_127) / 127.0` (NOT `* 127.0`!).
    let rel_f16 = f16::from_f32((bmax * inv_tensor_scale_127 / 127.0).clamp(0.0, 1.0));
    let rel = rel_f16.to_f32();
    dst[0..2].copy_from_slice(&rel_f16.to_le_bytes());
    if rel == 0.0 {
        dst[2..BYTES_PER_INT8_BLOCK].fill(0);
        return;
    }
    let inv_eff = inv_tensor_scale_127 / rel;
    let payload = &mut dst[2..BYTES_PER_INT8_BLOCK];
    payload.fill(0);
    for (idx, &v) in block.iter().enumerate() {
        let q = (v * inv_eff).round().clamp(-127.0, 127.0) as i8;
        payload[idx] = q as u8;
    }
}

#[inline]
fn dequantize_int8_block_into(src: &[u8], tensor_scale: f32, dst: &mut [f32]) {
    let rel = f16::from_le_bytes([src[0], src[1]]).to_f32();
    let eff = tensor_scale * rel;
    if eff == 0.0 {
        dst.fill(0.0);
        return;
    }
    let payload = &src[2..BYTES_PER_INT8_BLOCK];
    for (idx, out) in dst.iter_mut().enumerate() {
        let q = payload[idx] as i8;
        *out = f32::from(q) * eff;
    }
}

fn encode_dense_int8_zstd(data: &[f32], zstd_level: i32) -> Result<Vec<u8>> {
    let numel = data.len();
    let n_blocks = numel.div_ceil(GROUP_SIZE);
    let max_abs = data
        .par_iter()
        .fold(
            || 0.0_f32,
            |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc },
        )
        .reduce(|| 0.0_f32, f32::max);
    let tensor_scale = max_abs / 127.0;
    let inv_tensor_scale_127 = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };

    let num_chunks = n_blocks.div_ceil(ZSTD_CHUNK_BLOCKS).max(1);
    let compressed_chunks: Vec<Result<Vec<u8>>> = (0..num_chunks)
        .into_par_iter()
        .map(|ci| {
            let b_start = ci * ZSTD_CHUNK_BLOCKS;
            let b_end = (b_start + ZSTD_CHUNK_BLOCKS).min(n_blocks);
            let count = b_end - b_start;
            let mut raw = vec![0u8; count * BYTES_PER_INT8_BLOCK];
            for local_b in 0..count {
                let g_start = (b_start + local_b) * GROUP_SIZE;
                let g_end = (g_start + GROUP_SIZE).min(numel);
                quantize_int8_block_into(
                    &data[g_start..g_end],
                    inv_tensor_scale_127,
                    &mut raw[local_b * BYTES_PER_INT8_BLOCK..(local_b + 1) * BYTES_PER_INT8_BLOCK],
                );
            }
            zstd::bulk::compress(&raw, zstd_level).context("zstd compress dense INT8 chunk")
        })
        .collect();

    let mut out = Vec::new();
    out.extend_from_slice(&tensor_scale.to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    for res in compressed_chunks {
        let c = res?;
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(&c);
    }
    Ok(out)
}

fn decode_dense_int8_zstd(frame: &[u8], numel: usize) -> Result<Vec<f32>> {
    if frame.len() < 8 {
        bail!("truncated dense INT8 frame");
    }
    let tensor_scale = f32::from_le_bytes(frame[0..4].try_into().unwrap());
    let num_chunks = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    let n_blocks = numel.div_ceil(GROUP_SIZE);

    let mut slices: Vec<(usize, usize, &[u8])> = Vec::with_capacity(num_chunks);
    let mut cursor = 8usize;
    for ci in 0..num_chunks {
        if cursor + 4 > frame.len() {
            bail!("truncated dense INT8 chunk header");
        }
        let clen = u32::from_le_bytes(frame[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + clen > frame.len() {
            bail!("truncated dense INT8 chunk payload");
        }
        let b_start = ci * ZSTD_CHUNK_BLOCKS;
        let b_end = (b_start + ZSTD_CHUNK_BLOCKS).min(n_blocks);
        slices.push((b_start, b_end, &frame[cursor..cursor + clen]));
        cursor += clen;
    }

    let decoded_chunks: Vec<Result<Vec<f32>>> = slices
        .into_par_iter()
        .map(|(b_start, b_end, cbytes)| {
            let count = b_end - b_start;
            let raw_cap = count * BYTES_PER_INT8_BLOCK;
            let raw = zstd::bulk::decompress(cbytes, raw_cap)
                .context("zstd decompress dense INT8 chunk")?;
            if raw.len() != raw_cap {
                bail!("dense INT8 chunk decompressed {} bytes, expected {raw_cap}", raw.len());
            }
            let elem_start = b_start * GROUP_SIZE;
            let elem_end = (b_end * GROUP_SIZE).min(numel);
            let mut out = vec![0.0_f32; elem_end - elem_start];
            for local_b in 0..count {
                let off = local_b * GROUP_SIZE;
                let end = (off + GROUP_SIZE).min(out.len());
                dequantize_int8_block_into(
                    &raw[local_b * BYTES_PER_INT8_BLOCK..(local_b + 1) * BYTES_PER_INT8_BLOCK],
                    tensor_scale,
                    &mut out[off..end],
                );
            }
            Ok(out)
        })
        .collect();

    let mut full = Vec::with_capacity(numel);
    for c in decoded_chunks {
        full.extend_from_slice(&c?);
    }
    full.truncate(numel);
    Ok(full)
}

fn encode_sparse_topk_int4_zstd(data: &[f32], keep_ratio: f32, zstd_level: i32) -> Result<Vec<u8>> {
    let numel = data.len();
    let n_blocks = numel.div_ceil(GROUP_SIZE);
    let keep_k = ((n_blocks as f64) * f64::from(keep_ratio.clamp(0.01, 1.0)))
        .ceil()
        .clamp(1.0, n_blocks as f64) as usize;

    let mut energies: Vec<(u32, f32)> = (0..n_blocks)
        .into_par_iter()
        .map(|bi| {
            let s = bi * GROUP_SIZE;
            let e = (s + GROUP_SIZE).min(numel);
            let mut sq = 0.0_f32;
            for &v in &data[s..e] {
                if v.is_finite() {
                    sq += v * v;
                }
            }
            (bi as u32, sq)
        })
        .collect();

    if keep_k < n_blocks {
        energies.select_nth_unstable_by(keep_k - 1, |a, b| b.1.total_cmp(&a.1));
        energies.truncate(keep_k);
    }
    // Sort kept block indices for clean sequential decompression & Zstd compressibility
    energies.sort_unstable_by_key(|&(bi, _)| bi);

    let max_abs = energies
        .par_iter()
        .map(|&(bi, _)| {
            let s = (bi as usize) * GROUP_SIZE;
            let e = (s + GROUP_SIZE).min(numel);
            let mut m = 0.0_f32;
            for &v in &data[s..e] {
                if v.is_finite() {
                    m = m.max(v.abs());
                }
            }
            m
        })
        .reduce(|| 0.0_f32, f32::max);

    let tensor_scale = max_abs / 7.0;
    let inv_tensor_scale_7 = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };

    let mut raw = vec![0u8; energies.len() * BYTES_PER_SPARSE_BLOCK];
    raw.par_chunks_exact_mut(BYTES_PER_SPARSE_BLOCK)
        .zip(energies.par_iter())
        .for_each(|(dst, &(bi, _))| {
            dst[0..4].copy_from_slice(&bi.to_le_bytes());
            let s = (bi as usize) * GROUP_SIZE;
            let e = (s + GROUP_SIZE).min(numel);
            quantize_block_into(&data[s..e], inv_tensor_scale_7, &mut dst[4..]);
        });

    let compressed = zstd::bulk::compress(&raw, zstd_level)
        .context("zstd compress sparse Top-K INT4 tensor")?;

    let mut out = Vec::with_capacity(8 + compressed.len());
    out.extend_from_slice(&tensor_scale.to_le_bytes());
    out.extend_from_slice(&(energies.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

fn decode_sparse_topk_int4_zstd(frame: &[u8], numel: usize) -> Result<Vec<f32>> {
    if frame.len() < 8 {
        bail!("truncated sparse INT4 frame");
    }
    let tensor_scale = f32::from_le_bytes(frame[0..4].try_into().unwrap());
    let kept = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    let expected_raw = kept * BYTES_PER_SPARSE_BLOCK;
    let raw = zstd::bulk::decompress(&frame[8..], expected_raw)
        .context("zstd decompress sparse INT4 frame")?;
    if raw.len() != expected_raw {
        bail!("sparse INT4 decompressed {} bytes, expected {expected_raw}", raw.len());
    }

    let mut out = vec![0.0_f32; numel];
    let n_blocks = numel.div_ceil(GROUP_SIZE);
    for rec in raw.chunks_exact(BYTES_PER_SPARSE_BLOCK) {
        let bi = u32::from_le_bytes(rec[0..4].try_into().unwrap()) as usize;
        if bi >= n_blocks {
            bail!("sparse INT4 block index {bi} out of bounds (n_blocks={n_blocks})");
        }
        let s = bi * GROUP_SIZE;
        let e = (s + GROUP_SIZE).min(numel);
        dequantize_block_into(&rec[4..], tensor_scale, &mut out[s..e]);
    }
    Ok(out)
}

/// Encodes a map of FP32 tensors (pseudo-gradient delta or checkpoint diff) into a `CGPT2` blob.
pub fn encode_cgpt2(
    tensors: &BTreeMap<String, Vec<f32>>,
    base_step: u64,
    target_step: u64,
    model_spec_sha256: &str,
    cfg: Cgpt2EncodeConfig,
) -> Result<Vec<u8>> {
    let spec_hash = parse_sha256_bytes(model_spec_sha256)?;
    let entries: Vec<(&String, &Vec<f32>)> = tensors.iter().collect();

    // Encode all tensors in parallel across CPU cores!
    let encoded_frames: Vec<Result<Vec<u8>>> = entries
        .par_iter()
        .map(|&(name, data)| {
            let lossless = is_lossless_control_tensor(name, data.len());
            let (tag, body) = if lossless {
                let mut raw = vec![0u8; data.len() * 4];
                for (dst, &v) in raw.chunks_exact_mut(4).zip(data.iter()) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
                (TAG_LOSSLESS_F32, raw)
            } else if let Some(ratio) = cfg.sparse_keep_ratio {
                (
                    TAG_BLOCK_SPARSE_TOPK_INT4_ZSTD,
                    encode_sparse_topk_int4_zstd(data, ratio, cfg.zstd_level)?,
                )
            } else if cfg.is_checkpoint_diff {
                (
                    TAG_BLOCK_INT8_G32_ZSTD,
                    encode_dense_int8_zstd(data, cfg.zstd_level)?,
                )
            } else {
                (
                    TAG_BLOCK_INT4_G32_ZSTD,
                    encode_dense_int4_zstd(data, cfg.zstd_level)?,
                )
            };

            let name_bytes = name.as_bytes();
            if name_bytes.len() > u16::MAX as usize {
                bail!("tensor name too long: '{name}'");
            }
            let mut frame = Vec::with_capacity(2 + name_bytes.len() + 1 + 8 + 4 + body.len());
            frame.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            frame.extend_from_slice(name_bytes);
            frame.push(tag);
            frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
            frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
            frame.extend_from_slice(&body);
            Ok(frame)
        })
        .collect();

    let mut payload_len = 0usize;
    let mut frames = Vec::with_capacity(encoded_frames.len());
    for res in encoded_frames {
        let f = res?;
        payload_len += f.len();
        frames.push(f);
    }

    let mut hasher = Sha256::new();
    for f in &frames {
        hasher.update(f);
    }
    let payload_sha256: [u8; 32] = hasher.finalize().into();

    let mut flags = 0u32;
    if cfg.is_checkpoint_diff {
        flags |= FLAG_IS_CHECKPOINT_DIFF;
    }
    if cfg.sparse_keep_ratio.is_some() {
        flags |= FLAG_SPARSE_TOPK;
    }

    let mut out = Vec::with_capacity(CGPT2_HEADER_LEN + payload_len);
    out.extend_from_slice(CGPT2_MAGIC);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&base_step.to_le_bytes());
    out.extend_from_slice(&target_step.to_le_bytes());
    out.extend_from_slice(&spec_hash);
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&cfg.zstd_level.to_le_bytes());
    out.extend_from_slice(&(payload_len as u64).to_le_bytes());
    out.extend_from_slice(&payload_sha256);
    debug_assert_eq!(out.len(), CGPT2_HEADER_LEN);

    for f in frames {
        out.extend_from_slice(&f);
    }
    Ok(out)
}

/// Parses and validates only the `CGPT2` header + SHA-256 payload digest (fast Layer-1 gate!).
pub fn inspect_cgpt2_header(bytes: &[u8]) -> Result<Cgpt2Header> {
    if bytes.len() < CGPT2_HEADER_LEN {
        bail!("CGPT2 buffer too short: {} < {CGPT2_HEADER_LEN}", bytes.len());
    }
    if &bytes[0..8] != CGPT2_MAGIC {
        bail!("invalid CGPT2 magic bytes");
    }
    let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let base_step = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    let target_step = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
    let model_spec_sha256 = hex::encode(&bytes[28..60]);
    let tensor_count = u32::from_le_bytes(bytes[60..64].try_into().unwrap());
    let zstd_level = i32::from_le_bytes(bytes[64..68].try_into().unwrap());
    let payload_len = u64::from_le_bytes(bytes[68..76].try_into().unwrap());
    let expected_sha = &bytes[76..108];

    let actual_payload = &bytes[CGPT2_HEADER_LEN..];
    if actual_payload.len() as u64 != payload_len {
        bail!(
            "CGPT2 payload length mismatch: header={payload_len}, actual={}",
            actual_payload.len()
        );
    }
    let actual_sha: [u8; 32] = Sha256::digest(actual_payload).into();
    if actual_sha.as_slice() != expected_sha {
        bail!("CGPT2 payload SHA-256 integrity check failed (corrupted or tampered blob)");
    }

    Ok(Cgpt2Header {
        flags,
        base_step,
        target_step,
        model_spec_sha256,
        tensor_count,
        zstd_level,
        payload_len,
        payload_sha256: hex::encode(actual_sha),
    })
}

/// Decodes and verifies a `CGPT2` binary blob in parallel across all CPU cores.
pub fn decode_cgpt2(bytes: &[u8]) -> Result<DecodedCgpt2> {
    let header = inspect_cgpt2_header(bytes)?;
    let payload = &bytes[CGPT2_HEADER_LEN..];

    // Parse frame boundaries sequentially (zero-copy slices), then decode all tensors in parallel!
    let mut raw_frames: Vec<(String, u8, usize, &[u8])> =
        Vec::with_capacity(header.tensor_count as usize);
    let mut cursor = 0usize;
    let mut seen = BTreeSet::new();

    for i in 0..header.tensor_count {
        if cursor + 2 > payload.len() {
            bail!("truncated CGPT2 frame {i} name length");
        }
        let nlen = u16::from_le_bytes(payload[cursor..cursor + 2].try_into().unwrap()) as usize;
        cursor += 2;
        if cursor + nlen + 1 + 8 + 4 > payload.len() {
            bail!("truncated CGPT2 frame {i} metadata");
        }
        let name = std::str::from_utf8(&payload[cursor..cursor + nlen])
            .context("invalid UTF-8 tensor name in CGPT2")?
            .to_owned();
        cursor += nlen;
        if !seen.insert(name.clone()) {
            bail!("duplicate tensor '{name}' in CGPT2 payload");
        }
        let tag = payload[cursor];
        cursor += 1;
        let numel = u64::from_le_bytes(payload[cursor..cursor + 8].try_into().unwrap()) as usize;
        cursor += 8;
        let blen = u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + blen > payload.len() {
            bail!("truncated CGPT2 frame '{name}' body");
        }
        raw_frames.push((name, tag, numel, &payload[cursor..cursor + blen]));
        cursor += blen;
    }
    if cursor != payload.len() {
        bail!("trailing {} bytes in CGPT2 payload", payload.len() - cursor);
    }

    let decoded: Vec<Result<(String, Vec<f32>)>> = raw_frames
        .into_par_iter()
        .map(|(name, tag, numel, body)| {
            let values = match tag {
                TAG_LOSSLESS_F32 => {
                    if body.len() != numel * 4 {
                        bail!("lossless F32 tensor '{name}' byte len {} != {}", body.len(), numel * 4);
                    }
                    let mut v = Vec::with_capacity(numel);
                    for c in body.chunks_exact(4) {
                        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    v
                }
                TAG_BLOCK_INT4_G32_ZSTD => decode_dense_int4_zstd(body, numel)
                    .with_context(|| format!("decode dense INT4 tensor '{name}'"))?,
                TAG_BLOCK_INT8_G32_ZSTD => decode_dense_int8_zstd(body, numel)
                    .with_context(|| format!("decode dense INT8 tensor '{name}'"))?,
                TAG_BLOCK_SPARSE_TOPK_INT4_ZSTD => decode_sparse_topk_int4_zstd(body, numel)
                    .with_context(|| format!("decode sparse INT4 tensor '{name}'"))?,
                other => bail!("unsupported CGPT2 tensor codec tag 0x{other:02x} on '{name}'"),
            };
            Ok((name, values))
        })
        .collect();

    let mut tensors = BTreeMap::new();
    for res in decoded {
        let (name, values) = res?;
        tensors.insert(name, values);
    }
    Ok(DecodedCgpt2 { header, tensors })
}

/// Computes DiLoCo pseudo-gradient `delta = theta_start - theta_end` (parallelized).
/// Accepts either `&BTreeMap<String, Vec<f32>>` or zero-copy `&BTreeMap<String, Arc<Vec<f32>>>`.
pub fn compute_pseudo_gradient<V1, V2>(
    start_weights: &BTreeMap<String, V1>,
    end_weights: &BTreeMap<String, V2>,
) -> Result<BTreeMap<String, Vec<f32>>>
where
    V1: Borrow<Vec<f32>> + Sync,
    V2: Borrow<Vec<f32>> + Sync,
{
    let keys: Vec<&String> = start_weights.keys().collect();
    let pairs: Vec<Result<(String, Vec<f32>)>> = keys
        .par_iter()
        .map(|&k| {
            let a: &[f32] = start_weights[k].borrow();
            let b: &[f32] = end_weights
                .get(k)
                .with_context(|| format!("missing tensor '{k}' in end_weights"))?
                .borrow();
            if a.len() != b.len() {
                bail!("shape mismatch on '{k}': {} vs {}", a.len(), b.len());
            }
            let diff: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect();
            Ok((k.clone(), diff))
        })
        .collect();

    let mut out = BTreeMap::new();
    for res in pairs {
        let (k, v) = res?;
        out.insert(k, v);
    }
    Ok(out)
}

/// Generates an incremental `CGPT2` Checkpoint-Diff (`new - old`) from `from_step -> to_step`.
/// Accepts either `Vec<f32>` or `Arc<Vec<f32>>` maps for zero-copy server diffing.
pub fn encode_checkpoint_diff<V1, V2>(
    old_weights: &BTreeMap<String, V1>,
    new_weights: &BTreeMap<String, V2>,
    from_step: u64,
    to_step: u64,
    model_spec_sha256: &str,
    zstd_level: i32,
) -> Result<Vec<u8>>
where
    V1: Borrow<Vec<f32>> + Sync,
    V2: Borrow<Vec<f32>> + Sync,
{
    let keys: Vec<&String> = new_weights.keys().collect();
    let diffs: Vec<Result<(String, Vec<f32>)>> = keys
        .par_iter()
        .map(|&k| {
            let nw: &[f32] = new_weights[k].borrow();
            let ow: &[f32] = old_weights
                .get(k)
                .with_context(|| format!("missing tensor '{k}' in old_weights for diff"))?
                .borrow();
            if nw.len() != ow.len() {
                bail!("diff length mismatch on '{k}': {} vs {}", nw.len(), ow.len());
            }
            let d: Vec<f32> = nw.iter().zip(ow.iter()).map(|(&n, &o)| n - o).collect();
            Ok((k.clone(), d))
        })
        .collect();

    let mut diff_map = BTreeMap::new();
    for res in diffs {
        let (k, v) = res?;
        diff_map.insert(k, v);
    }

    encode_cgpt2(
        &diff_map,
        from_step,
        to_step,
        model_spec_sha256,
        Cgpt2EncodeConfig {
            zstd_level,
            sparse_keep_ratio: None,
            is_checkpoint_diff: true,
        },
    )
}

/// Applies an incremental `CGPT2` Checkpoint-Diff onto `base_weights` in-place (`w += diff`).
pub fn apply_checkpoint_diff(
    base_weights: &mut BTreeMap<String, Vec<f32>>,
    diff_bytes: &[u8],
    expected_from_step: u64,
    expected_spec_sha256: &str,
) -> Result<u64> {
    let decoded = decode_cgpt2(diff_bytes)?;
    if (decoded.header.flags & FLAG_IS_CHECKPOINT_DIFF) == 0 {
        bail!("CGPT2 blob is not flagged as a checkpoint diff");
    }
    if decoded.header.base_step != expected_from_step {
        bail!(
            "checkpoint diff base_step={} does not match local cached_step={expected_from_step}",
            decoded.header.base_step
        );
    }
    if decoded.header.model_spec_sha256 != expected_spec_sha256 {
        bail!("checkpoint diff model_spec_sha256 mismatch");
    }

    // Validate complete keys, exact shapes, and finiteness BEFORE mutating `base_weights`
    // (Astra `#012` Sec 1: late shape/NaN error must leave cached weights completely intact!).
    for (k, delta) in &decoded.tensors {
        let dst = base_weights
            .get(k)
            .with_context(|| format!("missing tensor '{k}' in local base weights"))?;
        if dst.len() != delta.len() {
            bail!("checkpoint diff len mismatch on '{k}': {} vs {}", dst.len(), delta.len());
        }
        if delta.iter().any(|x| !x.is_finite()) {
            bail!("checkpoint diff contains non-finite value on '{k}'");
        }
    }

    for (k, delta) in &decoded.tensors {
        let dst = base_weights.get_mut(k).expect("validated key");
        dst.par_iter_mut()
            .zip(delta.par_iter())
            .for_each(|(w, &d)| *w += d);
    }
    Ok(decoded.header.target_step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cg_proto::ModelSpec;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn cgpt2_dense_int4_lossless_1d_and_small_delta_roundtrip() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let spec_hash = spec.spec_sha256();

        // Simulate realistic small DiLoCo pseudo-gradients (~1e-4 magnitude)
        let mut delta = BTreeMap::new();
        let norm_g: Vec<f32> = (0..64).map(|i| (i as f32) * 1.23e-4 - 3e-3).collect();
        let mat_g: Vec<f32> = (0..65_536)
            .map(|i| (((i as f32) * 0.173).sin() + 0.5 * ((i as f32) * 0.037).cos()) * 1.5e-4)
            .collect();
        delta.insert("entry_blocks.0.norm1.weight".into(), norm_g.clone());
        delta.insert("entry_blocks.0.gate_proj.weight".into(), mat_g.clone());

        let blob = encode_cgpt2(&delta, 10, 10, &spec_hash, Cgpt2EncodeConfig::default()).unwrap();
        let raw_bf16_bytes = (norm_g.len() + mat_g.len()) * 2;
        assert!(
            blob.len() * 3 < raw_bf16_bytes,
            "expected >3x compression vs BF16: blob={} vs bf16={raw_bf16_bytes}",
            blob.len()
        );

        let dec = decode_cgpt2(&blob).unwrap();
        assert_eq!(dec.header.base_step, 10);
        assert_eq!(dec.header.model_spec_sha256, spec_hash);
        // 1D control tensor must be bit-for-bit lossless!
        assert_eq!(dec.tensors["entry_blocks.0.norm1.weight"], norm_g);
        // 2D INT4 matrix must preserve > 0.995 cosine similarity even at 1e-4 delta scale!
        let cos = cosine_sim(&dec.tensors["entry_blocks.0.gate_proj.weight"], &mat_g);
        assert!(cos > 0.995, "INT4 cosine too low: {cos:.6}");

        // Bit-flip tamper detection
        let mut tampered = blob.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x55;
        assert!(decode_cgpt2(&tampered).is_err());
    }

    #[test]
    fn cgpt2_sparse_topk_and_checkpoint_diff_patching() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let spec_hash = spec.spec_sha256();

        let mut old_w = BTreeMap::new();
        let mut new_w = BTreeMap::new();
        let base_mat: Vec<f32> = (0..16_384).map(|i| ((i as f32) * 0.013).sin() * 0.05).collect();
        let mut upd_mat = base_mat.clone();
        for (i, w) in upd_mat.iter_mut().enumerate() {
            if (i / 32) % 5 == 0 {
                *w += ((i as f32) * 0.29).cos() * 2e-3;
            }
        }
        old_w.insert("norm.weight".into(), vec![1.0; 64]);
        new_w.insert("norm.weight".into(), vec![1.002; 64]);
        old_w.insert("entry_blocks.0.q_proj.weight".into(), base_mat);
        new_w.insert("entry_blocks.0.q_proj.weight".into(), upd_mat);

        // 1. Sparse Top-25% delta test
        let delta = compute_pseudo_gradient(&old_w, &new_w).unwrap();
        let sparse_blob = encode_cgpt2(
            &delta,
            5,
            5,
            &spec_hash,
            Cgpt2EncodeConfig {
                zstd_level: 1,
                sparse_keep_ratio: Some(0.25),
                is_checkpoint_diff: false,
            },
        )
        .unwrap();
        let dec_sparse = decode_cgpt2(&sparse_blob).unwrap();
        let cos = cosine_sim(
            &dec_sparse.tensors["entry_blocks.0.q_proj.weight"],
            &delta["entry_blocks.0.q_proj.weight"],
        );
        assert!(cos > 0.995, "sparse top-k cosine too low: {cos:.6}");

        // 2. Checkpoint-Diff patch test
        let diff = encode_checkpoint_diff(&old_w, &new_w, 5, 6, &spec_hash, 1).unwrap();
        let mut patched = old_w.clone();
        let new_step = apply_checkpoint_diff(&mut patched, &diff, 5, &spec_hash).unwrap();
        assert_eq!(new_step, 6);
        assert_eq!(patched["norm.weight"], new_w["norm.weight"]);
        let cos_w = cosine_sim(
            &patched["entry_blocks.0.q_proj.weight"],
            &new_w["entry_blocks.0.q_proj.weight"],
        );
        assert!(cos_w > 0.9999, "patched weights cosine too low: {cos_w:.6}");
    }

    #[test]
    fn cgpt2_moe_controls_stay_lossless_fp32_across_boundary_lengths() {
        // Astra Preflight C: lengths 255/256/270/2160 MUST stay TAG_LOSSLESS_F32 (never fall through to INT4!)
        let spec_hash = ModelSpec::tiny_v2_option_a_oracle().spec_sha256();
        let cases: [(&str, usize); 6] = [
            ("core_blocks.0.moe.alpha", 255),
            ("core_blocks.1.moe.alpha", 256),
            ("core_blocks.2.moe.alpha", 270),
            ("core_blocks.3.moe.router.load_bias", 256),
            ("core_blocks.4.moe.router.keys", 2160),
            ("core_blocks.3.o_gate_proj.weight", 256),
        ];
        let mut tensors = BTreeMap::new();
        for &(name, len) in &cases {
            assert!(
                is_lossless_control_tensor(name, len),
                "control tensor {name} (len={len}) misclassified as lossy!"
            );
            let vals: Vec<f32> = (0..len)
                .map(|i| (((i as f32) * 0.713 + 0.11).sin() * 1.37e-2) + (i as f32) * 1e-6)
                .collect();
            tensors.insert(name.to_owned(), vals);
        }

        for sparse in [None, Some(0.20_f32)] {
            let blob = encode_cgpt2(
                &tensors,
                1,
                2,
                &spec_hash,
                Cgpt2EncodeConfig {
                    zstd_level: 1,
                    sparse_keep_ratio: sparse,
                    is_checkpoint_diff: false,
                },
            )
            .unwrap();
            let dec = decode_cgpt2(&blob).unwrap();
            for &(name, _) in &cases {
                assert_eq!(
                    dec.tensors[name], tensors[name],
                    "control tensor {name} lost precision (sparse={sparse:?})!"
                );
            }
        }
    }

    #[test]
    fn cgpt2_int8_checkpoint_diff_eliminates_multi_hop_drift_vs_int4() {
        let spec_hash = ModelSpec::tiny_v1_7_oracle().spec_sha256();
        let n = 4096usize;
        let mut cur = BTreeMap::new();
        cur.insert(
            "core_blocks.0.down_proj.weight".to_owned(),
            (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.05).collect::<Vec<f32>>(),
        );
        let mut patched = cur.clone();
        for step in 0..8u64 {
            let mut next = cur.clone();
            for (i, w) in next.get_mut("core_blocks.0.down_proj.weight").unwrap().iter_mut().enumerate() {
                *w += (((i as u64 + step * 37) % 101) as f32 - 50.0) * 1.5e-4;
            }
            let diff = encode_checkpoint_diff(&cur, &next, step, step + 1, &spec_hash, 1).unwrap();
            let landed = apply_checkpoint_diff(&mut patched, &diff, step, &spec_hash).unwrap();
            assert_eq!(landed, step + 1);
            cur = next;
        }
        let cos8 = cosine_sim(
            &patched["core_blocks.0.down_proj.weight"],
            &cur["core_blocks.0.down_proj.weight"],
        );
        assert!(
            cos8 > 0.99999,
            "8-hop INT8 checkpoint-diff chain should achieve cos > 0.99999, got {cos8:.8}"
        );
    }

    #[test]
    fn idea020_block_scale_does_not_saturate_on_heterogeneous_int4_and_int8_blocks() {
        let spec_sha = ModelSpec::tiny_v1_7_oracle().spec_sha256();
        let key = "core_blocks.0.down_proj.weight";

        // Astra `idea_020` exact falsifier: len=256 (plus odd tail len=261), block 0 at ±1.0,
        // block 1 exact zero, blocks 2..7 & tail at alternating ±b!
        for &(is_diff, b, label) in &[
            (true, 1.0_f32 / 512.0, "int8_diff_b_1_512"),
            (false, 1.0_f32 / 32.0, "int4_upload_b_1_32"),
        ] {
            for len in [256usize, 261usize] {
                let mut v = vec![0.0_f32; len];
                for i in 0..32 {
                    v[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
                }
                for i in 64..len {
                    v[i] = if i % 2 == 0 { b } else { -b };
                }
                let mut map = BTreeMap::new();
                map.insert(key.to_owned(), v.clone());
                let blob = encode_cgpt2(
                    &map,
                    0,
                    1,
                    &spec_sha,
                    Cgpt2EncodeConfig {
                        zstd_level: 1,
                        sparse_keep_ratio: None,
                        is_checkpoint_diff: is_diff,
                    },
                )
                .unwrap();
                let dec = decode_cgpt2(&blob).unwrap();
                let got = &dec.tensors[key];
                assert_eq!(got.len(), len);
                assert!(got.iter().all(|x| x.is_finite()), "{label} non-finite");
                assert!(
                    got[32..64].iter().all(|&x| x == 0.0),
                    "{label} len={len}: exact-zero block 1 leaked nonzero values"
                );
                let weak_peak = got[64..len].iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                assert!(
                    (weak_peak - b).abs() <= 1e-6,
                    "{label} len={len}: weak-block peak={weak_peak} expected {b}"
                );
                for i in 64..len {
                    assert!(
                        (got[i] - v[i]).abs() <= 1e-6,
                        "{label} len={len} idx={i}: got {} want {}",
                        got[i],
                        v[i]
                    );
                }
            }
        }

        // Sparse Top-K INT4 preserves weak kept block at ±1/32
        let b = 1.0_f32 / 32.0;
        let mut sv = vec![0.0_f32; 256];
        for i in 0..32 {
            sv[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        for i in 32..64 {
            sv[i] = if i % 2 == 0 { b } else { -b };
        }
        let mut smap = BTreeMap::new();
        smap.insert(key.to_owned(), sv);
        let sblob = encode_cgpt2(
            &smap,
            0,
            1,
            &spec_sha,
            Cgpt2EncodeConfig {
                zstd_level: 1,
                sparse_keep_ratio: Some(0.25),
                is_checkpoint_diff: false,
            },
        )
        .unwrap();
        let sgot = &decode_cgpt2(&sblob).unwrap().tensors[key];
        let s_weak_peak = sgot[32..64].iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(
            (s_weak_peak - b).abs() <= 1e-6,
            "sparse INT4 weak kept block peak={s_weak_peak} want {b}"
        );

        // Atomic `apply_checkpoint_diff`: late shape error on "b" leaves "a" completely untouched!
        let mut base = BTreeMap::new();
        base.insert("a.weight".to_owned(), vec![1.0_f32; 32]);
        base.insert("b.weight".to_owned(), vec![2.0_f32; 32]);
        let mut bad_diff = BTreeMap::new();
        bad_diff.insert("a.weight".to_owned(), vec![0.5_f32; 32]);
        bad_diff.insert("b.weight".to_owned(), vec![0.5_f32; 64]);
        let bad_blob = encode_cgpt2(
            &bad_diff,
            0,
            1,
            &spec_sha,
            Cgpt2EncodeConfig {
                zstd_level: 1,
                sparse_keep_ratio: None,
                is_checkpoint_diff: true,
            },
        )
        .unwrap();
        assert!(apply_checkpoint_diff(&mut base, &bad_blob, 0, &spec_sha).is_err());
        assert_eq!(base["a.weight"], vec![1.0_f32; 32]);
        assert_eq!(base["b.weight"], vec![2.0_f32; 32]);
    }
}

