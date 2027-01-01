//! Bit-exact CrowdGPT v1.7 `SPK3` + `SPK2` SparseLoCo Wire Codec (Rayon-parallel).
//!
//! Wire format matches `crowdgpt/client/transfer/spk3.py` and `spk2.py` byte-for-byte:
//! - **`SPK3` envelope (`MAGIC = b"SPK3"`):**
//!   - `magic` (`4B = b"SPK3"`) + `scale` (`f32`, LE, `1.0`)
//!   - `124` control spans `(start: u32, size: u32)` (`992B`), strictly verified against
//!     SHA-256 `4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab`
//!   - `151,441` exact FP32 control coordinates (`605,764B`)
//!   - Followed immediately by an **`SPK2`** payload over the remaining `660,897,792` coordinates.
//! - **`SPK2` SparseLoCo container (`MAGIC = b"SPK2"`):**
//!   - `24B` header: `b"SPK2"` + `(chunk=4096, n_chunks, total, m_full, m_last): 5 x u32` (LE)
//!   - Per 4096-element chunk:
//!     - `m` ascending `u16` local offsets (top-`m` by `|delta + residual|`)
//!     - `(m + 3) / 4` bytes of 2-bit codes (low bits first)
//!     - `4 x f16` (`8B`) centroids (per-sign 3-iter Lloyd-Max for two-signed chunks,
//!       or `[-6 sigma, +6 sigma]` statistical binning for one-signed chunks)
//!   - Optional FP16 error-feedback residual buffer (`e = clamp_f16(e + d - dequantized)`).

use anyhow::{Result, bail};
use half::{bf16, f16};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

pub const SPK3_MAGIC: &[u8; 4] = b"SPK3";
pub const SPK2_MAGIC: &[u8; 4] = b"SPK2";
pub const SPK1_MAGIC: &[u8; 4] = b"SPK1";

pub const SPK3_MODEL_PARAMS: usize = 661_049_233;
pub const SPK3_CONTROL_PARAMS: usize = 151_441;
pub const SPK3_COMPACT_PARAMS: usize = SPK3_MODEL_PARAMS - SPK3_CONTROL_PARAMS;
pub const SPK3_CONTROL_SPANS: usize = 124;
pub const SPK3_MAX_CONTROL_SIZE: usize = 6144;
pub const SPK3_LAYOUT_SHA256: &str =
    "4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab";

pub const SPK2_CHUNK: usize = 4096;
pub const SPK2_LEVELS: usize = 4;
pub const SPK2_SIGMA: f32 = 6.0;
pub const SPK2_LLOYD_ITERS: usize = 3;
pub const SPK2_HEADER_LEN: usize = 24;

#[derive(Debug, Clone)]
pub struct Spk2Stats {
    pub n_chunks: usize,
    pub entries: usize,
    pub quant_error: f64,
}

#[derive(Debug, Clone)]
pub struct DecodedSpk2 {
    pub total: usize,
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecodedSpk3 {
    pub scale: f32,
    pub control_ranges: Vec<(u32, u32)>,
    pub controls: Vec<f32>,
    pub compact: DecodedSpk2,
}

#[inline]
pub fn spk2_chunk_entries(chunk_len: usize, frac: f32) -> usize {
    let m = (f64::from(frac) * (chunk_len as f64)).round() as isize;
    m.clamp(1, chunk_len as isize) as usize
}

/// Validates and serializes the 124 `(start, size)` SPK3 control spans against the canonical
/// Crowd-v1.7 SHA-256 layout digest.
pub fn encode_spk3_layout(ranges: &[(u32, u32)]) -> Result<Vec<u8>> {
    if ranges.len() != SPK3_CONTROL_SPANS {
        bail!(
            "SPK3 layout expects {} control spans, got {}",
            SPK3_CONTROL_SPANS,
            ranges.len()
        );
    }
    let mut raw = Vec::with_capacity(SPK3_CONTROL_SPANS * 8);
    for &(start, size) in ranges {
        raw.extend_from_slice(&start.to_le_bytes());
        raw.extend_from_slice(&size.to_le_bytes());
    }
    let digest = hex::encode(Sha256::digest(&raw));
    if digest != SPK3_LAYOUT_SHA256 {
        bail!(
            "unrecognized SPK3 control layout sha256={digest}, expected {SPK3_LAYOUT_SHA256}"
        );
    }
    Ok(raw)
}

/// Computes the exact Crowd-v1.7 SPK3 control ranges from an ordered `(name, numel)` parameter list.
pub fn spk3_control_ranges_from_sizes(sizes: &[usize]) -> Vec<(u32, u32)> {
    let mut pos: u32 = 0;
    let mut ranges = Vec::new();
    for &sz in sizes {
        let n = sz as u32;
        if sz <= SPK3_MAX_CONTROL_SIZE {
            ranges.push((pos, n));
        }
        pos = pos.saturating_add(n);
    }
    ranges
}

fn split_magnitudes(mags: &[f32]) -> (Vec<bool>, f32, f32) {
    let n = mags.len();
    let total: f64 = mags.iter().map(|&x| f64::from(x)).sum();
    let mut t = (total / n as f64) as f32;
    for _ in 0..SPK2_LLOYD_ITERS {
        let mut nb = 0usize;
        let mut s_big = 0.0_f64;
        for &x in mags {
            if x >= t {
                nb += 1;
                s_big += f64::from(x);
            }
        }
        if nb == 0 || nb == n {
            break;
        }
        t = (0.5 * ((total - s_big) / ((n - nb) as f64) + s_big / (nb as f64))) as f32;
    }
    let mut big = vec![false; n];
    let mut nb = 0usize;
    let mut s_big = 0.0_f64;
    for (i, &x) in mags.iter().enumerate() {
        if x >= t {
            big[i] = true;
            nb += 1;
            s_big += f64::from(x);
        }
    }
    if nb == 0 || nb == n {
        let m = (total / n as f64) as f32;
        return (vec![true; n], m, m);
    }
    (
        big,
        ((total - s_big) / ((n - nb) as f64)) as f32,
        (s_big / (nb as f64)) as f32,
    )
}

fn quantise_2bit_stat(vals: &[f32]) -> (Vec<u8>, [f32; SPK2_LEVELS]) {
    if vals.is_empty() {
        return (Vec::new(), [0.0; SPK2_LEVELS]);
    }
    let n = vals.len() as f64;
    let mu = (vals.iter().map(|&x| f64::from(x)).sum::<f64>() / n) as f32;
    let var = vals
        .iter()
        .map(|&x| {
            let d = f64::from(x - mu);
            d * d
        })
        .sum::<f64>()
        / n;
    let sd_raw = var.sqrt() as f32;
    let sd = if sd_raw == 0.0 { 1.0 } else { sd_raw };

    let lo = mu - SPK2_SIGMA * sd;
    let hi = mu + SPK2_SIGMA * sd;
    let step = (hi - lo) / (SPK2_LEVELS as f32);
    let e1 = lo + step;
    let e2 = lo + 2.0 * step;
    let e3 = lo + 3.0 * step;

    let mut codes = Vec::with_capacity(vals.len());
    let mut sums = [0.0_f64; SPK2_LEVELS];
    let mut cnts = [0usize; SPK2_LEVELS];
    for &v in vals {
        // Matches numpy.digitize(v, [e1, e2, e3]) (bins are [left, right))
        let c: usize = if v < e1 {
            0
        } else if v < e2 {
            1
        } else if v < e3 {
            2
        } else {
            3
        };
        codes.push(c as u8);
        sums[c] += f64::from(v);
        cnts[c] += 1;
    }
    let mut cents = [0.0_f32; SPK2_LEVELS];
    for j in 0..SPK2_LEVELS {
        if cnts[j] > 0 {
            cents[j] = (sums[j] / (cnts[j] as f64)) as f32;
        } else {
            cents[j] = lo + (j as f32 + 0.5) * step;
        }
    }
    (codes, cents)
}

pub fn quantise_2bit(vals: &[f32]) -> (Vec<u8>, [f32; SPK2_LEVELS]) {
    let n_neg = vals.iter().filter(|&&x| x < 0.0).count();
    if n_neg == 0 || n_neg == vals.len() {
        return quantise_2bit_stat(vals);
    }
    let mut neg_mags = Vec::with_capacity(n_neg);
    let mut pos_mags = Vec::with_capacity(vals.len() - n_neg);
    for &v in vals {
        if v < 0.0 {
            neg_mags.push(-v);
        } else {
            pos_mags.push(v);
        }
    }
    let (big_n, n_small, n_big) = split_magnitudes(&neg_mags);
    let (big_p, p_small, p_big) = split_magnitudes(&pos_mags);

    let mut codes = Vec::with_capacity(vals.len());
    let mut ni = 0usize;
    let mut pi = 0usize;
    for &v in vals {
        if v < 0.0 {
            codes.push(if big_n[ni] { 0u8 } else { 1u8 });
            ni += 1;
        } else {
            codes.push(if big_p[pi] { 3u8 } else { 2u8 });
            pi += 1;
        }
    }
    (codes, [-n_big, -n_small, p_small, p_big])
}

#[inline]
fn pack_2bit(codes: &[u8], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i < codes.len() {
        let c0 = codes[i] & 0b11;
        let c1 = if i + 1 < codes.len() { codes[i + 1] & 0b11 } else { 0 };
        let c2 = if i + 2 < codes.len() { codes[i + 2] & 0b11 } else { 0 };
        let c3 = if i + 3 < codes.len() { codes[i + 3] & 0b11 } else { 0 };
        out.push(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        i += 4;
    }
}

#[inline]
fn unpack_2bit(raw: &[u8], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count);
    for &b in raw {
        if out.len() < count {
            out.push(b & 0b11);
        }
        if out.len() < count {
            out.push((b >> 2) & 0b11);
        }
        if out.len() < count {
            out.push((b >> 4) & 0b11);
        }
        if out.len() < count {
            out.push((b >> 6) & 0b11);
        }
    }
    out
}

/// Encodes a flat FP32 compact delta vector into an exact CrowdGPT v1.7 `SPK2` container
/// in parallel across all CPU cores (with optional FP16 error-feedback residual update).
pub fn encode_spk2(
    compact: &[f32],
    frac: f32,
    mut residual: Option<&mut [f16]>,
) -> Result<(Vec<u8>, Spk2Stats)> {
    let total = compact.len();
    if total == 0 {
        bail!("cannot encode empty SPK2 vector");
    }
    if let Some(res) = residual.as_ref() {
        if res.len() != total {
            bail!(
                "SPK2 residual len {} does not match compact len {}",
                res.len(),
                total
            );
        }
    }
    let chunk = SPK2_CHUNK;
    let n_chunks = total.div_ceil(chunk);
    let m_full = spk2_chunk_entries(chunk.min(total), frac);
    let last_len = total - (n_chunks - 1) * chunk;
    let m_last = spk2_chunk_entries(last_len, frac);

    let encode_chunk = |c_vals: &[f32], c_res: Option<&mut [f16]>| -> (Vec<u8>, usize, f64, f64) {
        let n = c_vals.len();
        let mut d = c_vals.to_vec();
        if let Some(r) = c_res.as_ref() {
            for (dst, &rv) in d.iter_mut().zip(r.iter()) {
                *dst += rv.to_f32();
            }
        }
        let m = spk2_chunk_entries(n, frac);
        let mut idx: Vec<u16> = if m >= n {
            (0..n as u16).collect()
        } else {
            let mut order: Vec<u16> = (0..n as u16).collect();
            // Select top-m by |value| in O(n) via quickselect
            order.select_nth_unstable_by(m - 1, |&a, &b| {
                let va = d[a as usize].abs();
                let vb = d[b as usize].abs();
                vb.total_cmp(&va)
            });
            order.truncate(m);
            order.sort_unstable();
            order
        };
        if m >= n {
            idx.sort_unstable();
        }
        let sel: Vec<f32> = idx.iter().map(|&i| d[i as usize]).collect();
        let (codes, cents_f32) = quantise_2bit(&sel);
        let cents_f16: [f16; SPK2_LEVELS] = [
            f16::from_f32(cents_f32[0]),
            f16::from_f32(cents_f32[1]),
            f16::from_f32(cents_f32[2]),
            f16::from_f32(cents_f32[3]),
        ];
        let cents_deq: [f32; SPK2_LEVELS] = [
            cents_f16[0].to_f32(),
            cents_f16[1].to_f32(),
            cents_f16[2].to_f32(),
            cents_f16[3].to_f32(),
        ];
        let mut sq_sel = 0.0_f64;
        let mut sq_err = 0.0_f64;
        for (k, &pos) in idx.iter().enumerate() {
            let sv = sel[k];
            let dv = cents_deq[codes[k] as usize];
            let err = sv - dv;
            sq_sel += f64::from(sv) * f64::from(sv);
            sq_err += f64::from(err) * f64::from(err);
            d[pos as usize] -= dv;
        }
        if let Some(r) = c_res {
            for (dst, &val) in r.iter_mut().zip(d.iter()) {
                let clean = if val.is_finite() {
                    val.clamp(-65504.0, 65504.0)
                } else {
                    0.0
                };
                *dst = f16::from_f32(clean);
            }
        }
        let mut buf = Vec::with_capacity(m * 2 + m.div_ceil(4) + SPK2_LEVELS * 2);
        for &pos in &idx {
            buf.extend_from_slice(&pos.to_le_bytes());
        }
        pack_2bit(&codes, &mut buf);
        for &c in &cents_f16 {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        (buf, m, sq_sel, sq_err)
    };

    let chunk_results: Vec<(Vec<u8>, usize, f64, f64)> = if let Some(res) = residual.as_deref_mut()
    {
        compact
            .par_chunks(chunk)
            .zip(res.par_chunks_mut(chunk))
            .map(|(c_vals, c_res)| encode_chunk(c_vals, Some(c_res)))
            .collect()
    } else {
        compact
            .par_chunks(chunk)
            .map(|c_vals| encode_chunk(c_vals, None))
            .collect()
    };

    let body_bytes: usize = chunk_results.iter().map(|(b, _, _, _)| b.len()).sum();
    let mut out = Vec::with_capacity(SPK2_HEADER_LEN + body_bytes);
    out.extend_from_slice(SPK2_MAGIC);
    out.extend_from_slice(&(chunk as u32).to_le_bytes());
    out.extend_from_slice(&(n_chunks as u32).to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(m_full as u32).to_le_bytes());
    out.extend_from_slice(&(m_last as u32).to_le_bytes());

    let mut entries = 0usize;
    let mut sq_sel = 0.0_f64;
    let mut sq_err = 0.0_f64;
    for (b, m, ss, se) in chunk_results {
        out.extend_from_slice(&b);
        entries += m;
        sq_sel += ss;
        sq_err += se;
    }
    let quant_error = if sq_sel > 0.0 {
        (sq_err / sq_sel).sqrt()
    } else {
        0.0
    };
    Ok((
        out,
        Spk2Stats {
            n_chunks,
            entries,
            quant_error,
        },
    ))
}

/// Decodes a wire `SPK2` container back into `(global_indices, dequantized_values)`.
pub fn decode_spk2(raw: &[u8], expected_total: usize) -> Result<DecodedSpk2> {
    if raw.len() < SPK2_HEADER_LEN || &raw[0..4] != SPK2_MAGIC {
        bail!("invalid SPK2 magic or truncated header");
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };
    let chunk = u32_at(4) as usize;
    let n_chunks = u32_at(8) as usize;
    let total = u32_at(12) as usize;
    let m_full = u32_at(16) as usize;
    let m_last = u32_at(20) as usize;
    if total != expected_total {
        bail!("SPK2 total {total} does not match expected {expected_total}");
    }
    if chunk == 0 || n_chunks == 0 || total.div_ceil(chunk) != n_chunks {
        bail!("SPK2 invalid chunk geometry: chunk={chunk} n_chunks={n_chunks} total={total}");
    }
    let full_bytes = m_full * 2 + m_full.div_ceil(4) + SPK2_LEVELS * 2;
    let last_bytes = m_last * 2 + m_last.div_ceil(4) + SPK2_LEVELS * 2;
    let need_total = SPK2_HEADER_LEN + (n_chunks - 1) * full_bytes + last_bytes;
    if raw.len() < need_total {
        bail!("short SPK2 block: {} bytes, need {need_total}", raw.len());
    }
    let n_entries = (n_chunks - 1) * m_full + m_last;
    let mut indices = Vec::with_capacity(n_entries);
    let mut values = Vec::with_capacity(n_entries);
    let mut pos = SPK2_HEADER_LEN;

    for c in 0..n_chunks {
        let start = c * chunk;
        let clen = chunk.min(total - start);
        let m = if c == n_chunks - 1 { m_last } else { m_full };
        if m == 0 || m > clen {
            bail!("SPK2 chunk {c}: m={m} out of range for clen={clen}");
        }
        let off_bytes = m * 2;
        let code_bytes = m.div_ceil(4);
        let cent_bytes = SPK2_LEVELS * 2;
        let codes = unpack_2bit(&raw[pos + off_bytes..pos + off_bytes + code_bytes], m);
        let mut cents = [0.0_f32; SPK2_LEVELS];
        for j in 0..SPK2_LEVELS {
            let co = pos + off_bytes + code_bytes + j * 2;
            cents[j] = f16::from_le_bytes([raw[co], raw[co + 1]]).to_f32();
        }
        let mut prev_off: Option<u16> = None;
        for k in 0..m {
            let oo = pos + k * 2;
            let off = u16::from_le_bytes([raw[oo], raw[oo + 1]]);
            if let Some(p) = prev_off {
                if off <= p {
                    bail!("SPK2 chunk {c}: offsets are not strictly ascending");
                }
            }
            if usize::from(off) >= clen {
                bail!("SPK2 chunk {c}: offset {off} outside clen={clen}");
            }
            prev_off = Some(off);
            indices.push((start + usize::from(off)) as u32);
            values.push(cents[codes[k] as usize]);
        }
        pos += off_bytes + code_bytes + cent_bytes;
    }

    Ok(DecodedSpk2 {
        total,
        indices,
        values,
    })
}

/// Encodes a full flat Crowd-v1.7 model delta (`661,049,233` floats in canonical order) into
/// a wire-compatible `SPK3` container (FP32 controls + `SPK2` 1/16 2-bit Lloyd-Max compact body).
pub fn encode_spk3_flat(
    full_delta: &[f32],
    control_ranges: &[(u32, u32)],
    frac: f32,
    residual: Option<&mut [f16]>,
) -> Result<(Vec<u8>, Spk2Stats)> {
    if full_delta.len() != SPK3_MODEL_PARAMS {
        bail!(
            "SPK3 expects {} params, got {}",
            SPK3_MODEL_PARAMS,
            full_delta.len()
        );
    }
    let spans = encode_spk3_layout(control_ranges)?;
    let mut controls = Vec::with_capacity(SPK3_CONTROL_PARAMS);
    let mut compact = Vec::with_capacity(SPK3_COMPACT_PARAMS);

    let mut pos = 0usize;
    for &(start_u, size_u) in control_ranges {
        let start = start_u as usize;
        let size = size_u as usize;
        if start > pos {
            compact.extend_from_slice(&full_delta[pos..start]);
        }
        let slice = &full_delta[start..start + size];
        if slice.iter().any(|x| !x.is_finite()) {
            bail!("non-finite SPK3 control value at offset {start}");
        }
        controls.extend_from_slice(slice);
        pos = start + size;
    }
    if pos < full_delta.len() {
        compact.extend_from_slice(&full_delta[pos..]);
    }
    if controls.len() != SPK3_CONTROL_PARAMS || compact.len() != SPK3_COMPACT_PARAMS {
        bail!(
            "SPK3 split mismatch: controls={} compact={}",
            controls.len(),
            compact.len()
        );
    }

    let (spk2_bytes, stats) = encode_spk2(&compact, frac, residual)?;
    let mut out = Vec::with_capacity(8 + spans.len() + controls.len() * 4 + spk2_bytes.len());
    out.extend_from_slice(SPK3_MAGIC);
    out.extend_from_slice(&1.0_f32.to_le_bytes());
    out.extend_from_slice(&spans);
    for &c in &controls {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&spk2_bytes);
    Ok((out, stats))
}

/// Decodes a wire `SPK3` container and validates its magic, scale, layout SHA-256, and `SPK2` body.
pub fn decode_spk3(raw: &[u8]) -> Result<DecodedSpk3> {
    let prefix = 8 + SPK3_CONTROL_SPANS * 8 + SPK3_CONTROL_PARAMS * 4;
    if raw.len() < prefix || &raw[0..4] != SPK3_MAGIC {
        bail!("invalid SPK3 magic or truncated prefix");
    }
    let scale = f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if !scale.is_finite() || !(scale > 0.0 && scale <= 1.0) {
        bail!("invalid SPK3 scale {scale}");
    }
    let spans_raw = &raw[8..8 + SPK3_CONTROL_SPANS * 8];
    let digest = hex::encode(Sha256::digest(spans_raw));
    if digest != SPK3_LAYOUT_SHA256 {
        bail!("SPK3 layout digest mismatch: {digest}");
    }
    let mut control_ranges = Vec::with_capacity(SPK3_CONTROL_SPANS);
    for i in 0..SPK3_CONTROL_SPANS {
        let o = i * 8;
        let start = u32::from_le_bytes([
            spans_raw[o],
            spans_raw[o + 1],
            spans_raw[o + 2],
            spans_raw[o + 3],
        ]);
        let size = u32::from_le_bytes([
            spans_raw[o + 4],
            spans_raw[o + 5],
            spans_raw[o + 6],
            spans_raw[o + 7],
        ]);
        control_ranges.push((start, size));
    }
    let ctrl_off = 8 + SPK3_CONTROL_SPANS * 8;
    let mut controls = Vec::with_capacity(SPK3_CONTROL_PARAMS);
    for i in 0..SPK3_CONTROL_PARAMS {
        let o = ctrl_off + i * 4;
        let v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        if !v.is_finite() {
            bail!("non-finite SPK3 control value at index {i}");
        }
        controls.push(v);
    }
    let compact = decode_spk2(&raw[prefix..], SPK3_COMPACT_PARAMS)?;
    Ok(DecodedSpk3 {
        scale,
        control_ranges,
        controls,
        compact,
    })
}

/// Expands a parsed `DecodedSpk3` into strictly ascending full-model `(indices, values)`
/// pairs (with `scale` applied). Factored out so unit tests can exercise arbitrary
/// interleaved control layouts without allocating a 661M-parameter buffer.
pub fn expand_spk3_flat(dec: &DecodedSpk3, expected_model_size: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    let total_entries = dec.controls.len() + dec.compact.indices.len();
    let mut out_idx = Vec::with_capacity(total_entries);
    let mut out_val = Vec::with_capacity(total_entries);

    let c_idx = &dec.compact.indices;
    let c_val = &dec.compact.values;
    let mut pos: u32 = 0;
    let mut removed: u32 = 0;
    for &(start, size) in &dec.control_ranges {
        if start > pos {
            let seg_len = start - pos;
            let src_lo = pos - removed;
            let src_hi = src_lo + seg_len;
            let lo = c_idx.partition_point(|&x| x < src_lo);
            let hi = c_idx.partition_point(|&x| x < src_hi);
            let shift = pos - src_lo;
            for k in lo..hi {
                out_idx.push(c_idx[k] + shift);
                out_val.push(c_val[k]);
            }
        }
        let ctrl_lo = removed as usize;
        let ctrl_hi = ctrl_lo + size as usize;
        if ctrl_hi > dec.controls.len() {
            bail!(
                "SPK3 control span overflow: {ctrl_hi} > {}",
                dec.controls.len()
            );
        }
        for (j, &v) in dec.controls[ctrl_lo..ctrl_hi].iter().enumerate() {
            out_idx.push(start + j as u32);
            out_val.push(v);
        }
        removed += size;
        pos = start + size;
    }
    if (pos as usize) < expected_model_size {
        let src_lo = pos - removed;
        let lo = c_idx.partition_point(|&x| x < src_lo);
        let shift = pos - src_lo;
        for k in lo..c_idx.len() {
            out_idx.push(c_idx[k] + shift);
            out_val.push(c_val[k]);
        }
    }
    if out_idx.len() != total_entries {
        bail!(
            "SPK3 flat unpack length mismatch: {} != {total_entries}",
            out_idx.len()
        );
    }
    if (dec.scale - 1.0).abs() > f32::EPSILON {
        for v in &mut out_val {
            *v *= dec.scale;
        }
    }
    if out_val.iter().any(|v| !v.is_finite()) {
        bail!("non-finite value in decoded SPK3 delta");
    }
    Ok((out_idx, out_val))
}

/// Decodes a wire `SPK3` container directly into strictly ascending full-model
/// `(indices, values)` pairs matching `krum_stream.py::_parse_spk3` (with `scale` applied).
pub fn decode_spk3_flat(raw: &[u8]) -> Result<(Vec<u32>, Vec<f32>)> {
    let dec = decode_spk3(raw)?;
    expand_spk3_flat(&dec, SPK3_MODEL_PARAMS)
}

/// Decodes a wire `SPK1` sparse delta container into ascending `(indices, values)`.
pub fn decode_spk1(raw: &[u8], expected_model_size: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    if raw.len() < 12 || &raw[0..4] != SPK1_MAGIC {
        bail!("invalid SPK1 magic or truncated header");
    }
    let count = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let total = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    if total != expected_model_size {
        bail!("SPK1 covers {total} params, expected {expected_model_size}");
    }
    let need = 12 + count * 6;
    if raw.len() < need {
        bail!("short SPK1 payload: {} < {need}", raw.len());
    }
    let idx_bytes = &raw[12..12 + count * 4];
    let val_bytes = &raw[12 + count * 4..need];
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(count);
    for i in 0..count {
        let io = i * 4;
        let idx = u32::from_le_bytes([
            idx_bytes[io],
            idx_bytes[io + 1],
            idx_bytes[io + 2],
            idx_bytes[io + 3],
        ]);
        if (idx as usize) >= total {
            bail!("SPK1 index {idx} out of bounds for {total}");
        }
        let vo = i * 2;
        let v = bf16::from_le_bytes([val_bytes[vo], val_bytes[vo + 1]]).to_f32();
        if !v.is_finite() {
            bail!("non-finite SPK1 value at entry {i}");
        }
        pairs.push((idx, v));
    }
    pairs.sort_unstable_by_key(|&(i, _)| i);
    let mut indices = Vec::with_capacity(count);
    let mut values = Vec::with_capacity(count);
    for (i, v) in pairs {
        indices.push(i);
        values.push(v);
    }
    Ok((indices, values))
}

/// Decodes the coordinator's on-disk / BVD1 `bf16` engram tail:
/// `<u32 n_rows> + <u32[n_rows] row_indices> + <bf16[n_rows, dim] row_values>`.
pub fn decode_engram_bf16_tail(tail: &[u8], dim: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    if tail.len() < 4 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_rows = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;
    if n_rows == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if dim == 0 {
        bail!("engram tail has {n_rows} rows but dim=0");
    }
    let idx_end = 4 + n_rows * 4;
    let val_end = idx_end + n_rows * dim * 2;
    if tail.len() < val_end {
        bail!("truncated engram tail: {} < {val_end}", tail.len());
    }
    let mut rows = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let o = 4 + i * 4;
        rows.push(u32::from_le_bytes([
            tail[o],
            tail[o + 1],
            tail[o + 2],
            tail[o + 3],
        ]));
    }
    let mut vals = Vec::with_capacity(n_rows * dim);
    for chunk in tail[idx_end..val_end].chunks_exact(2) {
        let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        if !v.is_finite() {
            bail!("non-finite engram tail value");
        }
        vals.push(v);
    }
    Ok((rows, vals))
}

// ============================================================================
// CrowdGPT v1.7 Engram Sparse Row Delta Codec (`bf16` and `q4` per-128-block)
// Matches `crowdgpt/client/transfer/engram_delta.py` byte-for-byte!
// ============================================================================

pub const ENGRAM_Q4_BLOCK: usize = 128;
pub const ENGRAM_Q4_LEVELS: i32 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramDeltaCodec {
    Bf16,
    Q4,
}

impl EngramDeltaCodec {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q4 => "q4",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodedEngramDelta {
    pub codec: EngramDeltaCodec,
    pub row_indices: Vec<u32>,
    pub row_values_bytes: Vec<u8>,
    pub covered_mass_frac: f64,
}

#[inline]
pub fn engram_q4_row_bytes(dim: usize) -> usize {
    let n_blocks = dim.div_ceil(ENGRAM_Q4_BLOCK);
    n_blocks * 2 + dim.div_ceil(2)
}

/// Encodes one row of length `dim` using CrowdGPT v1.7 `q4` per-128-block symmetric 4-bit + f16 scales.
pub fn encode_engram_q4_row(delta_row: &[f32], out: &mut [u8]) {
    let dim = delta_row.len();
    let n_blocks = dim.div_ceil(ENGRAM_Q4_BLOCK);
    let scale_len = n_blocks * 2;
    let packed_len = dim.div_ceil(2);
    debug_assert_eq!(out.len(), scale_len + packed_len);

    let (scale_bytes, packed) = out.split_at_mut(scale_len);
    packed.fill(0);

    for b in 0..n_blocks {
        let start = b * ENGRAM_Q4_BLOCK;
        let end = (start + ENGRAM_Q4_BLOCK).min(dim);
        let mut max_abs = 0.0_f32;
        for &v in &delta_row[start..end] {
            let a = v.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
            }
        }
        let s_f16 = f16::from_f32(max_abs / (ENGRAM_Q4_LEVELS as f32));
        scale_bytes[b * 2..b * 2 + 2].copy_from_slice(&s_f16.to_le_bytes());
        let s_eff = s_f16.to_f32();
        let inv = if s_eff > 1e-30 { 1.0 / s_eff } else { 0.0 };

        for i in start..end {
            let v = delta_row[i];
            let q = if v.is_finite() {
                (v * inv).round().clamp(-7.0, 7.0) as i32
            } else {
                0
            };
            let u = (q + 8) as u8;
            let byte_i = i >> 1;
            if (i & 1) == 0 {
                packed[byte_i] = u;
            } else {
                packed[byte_i] |= u << 4;
            }
        }
        if end == dim && dim % 2 == 1 {
            packed[dim >> 1] |= 8u8 << 4;
        }
    }
}

/// Decodes one `q4` encoded Engram row back into FP32 (for unit tests & verification).
pub fn decode_engram_q4_row(raw: &[u8], dim: usize) -> Vec<f32> {
    let n_blocks = dim.div_ceil(ENGRAM_Q4_BLOCK);
    let scale_len = n_blocks * 2;
    let (scale_bytes, packed) = raw.split_at(scale_len);
    let mut scales = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        scales.push(f16::from_le_bytes([scale_bytes[b * 2], scale_bytes[b * 2 + 1]]).to_f32());
    }
    let mut out = vec![0.0_f32; dim];
    for i in 0..dim {
        let byte = packed[i >> 1];
        let u = if (i & 1) == 0 { byte & 0x0F } else { byte >> 4 };
        let q = (u as i32) - 8;
        out[i] = (q as f32) * scales[i / ENGRAM_Q4_BLOCK];
    }
    out
}

/// Selects touched Engram rows covering `mass_frac` (default `0.995`) of total L1 update mass
/// capped at `max_frac` (default `0.10`), and encodes them as `bf16` or `q4` wire bytes.
pub fn encode_engram_sparse_delta(
    current: &[f32],
    initial: &[f32],
    dim: usize,
    codec: EngramDeltaCodec,
    mass_frac: f64,
    max_frac: f64,
) -> Result<EncodedEngramDelta> {
    if current.len() != initial.len() || dim == 0 || current.len() % dim != 0 {
        bail!(
            "engram sparse delta shape mismatch: cur={} init={} dim={dim}",
            current.len(),
            initial.len()
        );
    }
    let n_rows = current.len() / dim;
    let mut row_masses: Vec<(u32, f64)> = (0..n_rows)
        .into_par_iter()
        .filter_map(|r| {
            let base = r * dim;
            let mut l1 = 0.0_f64;
            for j in 0..dim {
                let d = current[base + j] - initial[base + j];
                if d != 0.0 && d.is_finite() {
                    l1 += f64::from(d.abs());
                }
            }
            if l1 > 0.0 { Some((r as u32, l1)) } else { None }
        })
        .collect();

    if row_masses.is_empty() {
        return Ok(EncodedEngramDelta {
            codec,
            row_indices: Vec::new(),
            row_values_bytes: Vec::new(),
            covered_mass_frac: 1.0,
        });
    }

    row_masses.par_sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let total_mass: f64 = row_masses.iter().map(|(_, m)| *m).sum();
    let max_rows = ((n_rows as f64) * max_frac.clamp(0.0, 1.0)).floor() as usize;
    let cap = max_rows.max(1).min(row_masses.len());
    let target_mass = total_mass * mass_frac.clamp(0.0, 1.0);

    let mut kept = 0usize;
    let mut acc = 0.0_f64;
    for &(_, m) in row_masses.iter().take(cap) {
        kept += 1;
        acc += m;
        if acc >= target_mass {
            break;
        }
    }
    row_masses.truncate(kept);
    // Keep ascending row indices for clean deterministic server scatter
    row_masses.sort_unstable_by_key(|&(r, _)| r);
    let row_indices: Vec<u32> = row_masses.iter().map(|&(r, _)| r).collect();

    let row_bytes = match codec {
        EngramDeltaCodec::Bf16 => dim * 2,
        EngramDeltaCodec::Q4 => engram_q4_row_bytes(dim),
    };
    let mut row_values_bytes = vec![0u8; kept * row_bytes];
    row_values_bytes
        .par_chunks_exact_mut(row_bytes)
        .zip(row_indices.par_iter())
        .for_each(|(dst, &row_u32)| {
            let base = (row_u32 as usize) * dim;
            match codec {
                EngramDeltaCodec::Bf16 => {
                    for (j, slot) in dst.chunks_exact_mut(2).enumerate() {
                        let d = current[base + j] - initial[base + j];
                        slot.copy_from_slice(&bf16::from_f32(d).to_le_bytes());
                    }
                }
                EngramDeltaCodec::Q4 => {
                    let delta_row: Vec<f32> = (0..dim)
                        .map(|j| current[base + j] - initial[base + j])
                        .collect();
                    encode_engram_q4_row(&delta_row, dst);
                }
            }
        });

    Ok(EncodedEngramDelta {
        codec,
        row_indices,
        row_values_bytes,
        covered_mass_frac: if total_mass > 0.0 { acc / total_mass } else { 1.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spk2_roundtrip_with_error_feedback() {
        let n = 8192 + 513;
        let delta: Vec<f32> = (0..n)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                s * (((i * 7919) % 1000) as f32 / 1000.0) * 0.05
            })
            .collect();
        let mut residual = vec![f16::from_f32(0.0); n];
        let (blob, stats) = encode_spk2(&delta, 1.0 / 16.0, Some(&mut residual)).unwrap();
        assert_eq!(stats.n_chunks, 3);
        assert!(stats.quant_error < 0.25, "quant_error={}", stats.quant_error);

        let dec = decode_spk2(&blob, n).unwrap();
        assert_eq!(dec.total, n);
        assert_eq!(dec.indices.len(), stats.entries);
        // Verify exact conservation: transmitted + residual ~= original delta
        let mut recon = vec![0.0_f32; n];
        for (&idx, &v) in dec.indices.iter().zip(dec.values.iter()) {
            recon[idx as usize] = v;
        }
        let mut max_err = 0.0_f32;
        for i in 0..n {
            let sum = recon[i] + residual[i].to_f32();
            max_err = max_err.max((sum - delta[i]).abs());
        }
        assert!(max_err < 1e-4, "error-feedback conservation drift: {max_err}");
    }

    #[test]
    fn spk2_one_signed_statistical_path() {
        let delta: Vec<f32> = (0..4096).map(|i| 0.01 + (i as f32) * 1e-5).collect();
        let (blob, _stats) = encode_spk2(&delta, 1.0 / 16.0, None).unwrap();
        let dec = decode_spk2(&blob, 4096).unwrap();
        assert_eq!(dec.indices.len(), 256);
        assert!(dec.values.iter().all(|&v| v > 0.0));
    }

    #[test]
    fn engram_q4_sparse_delta_roundtrip() {
        let n_rows = 64usize;
        let dim = 1536usize;
        let init = vec![0.1_f32; n_rows * dim];
        let mut cur = init.clone();
        // Modify 3 rows
        for &r in &[2usize, 19, 51] {
            for j in 0..dim {
                cur[r * dim + j] += (((j as f32) * 0.13 + r as f32).sin()) * 0.02;
            }
        }
        let enc = encode_engram_sparse_delta(&cur, &init, dim, EngramDeltaCodec::Q4, 0.995, 0.10)
            .unwrap();
        assert_eq!(enc.row_indices, vec![2, 19, 51]);
        assert_eq!(enc.row_values_bytes.len(), 3 * engram_q4_row_bytes(dim));
        assert_eq!(engram_q4_row_bytes(1536), 792);
        // Verify cosine fidelity > 0.99 on decoded Q4 row
        let dec0 = decode_engram_q4_row(&enc.row_values_bytes[0..792], dim);
        let orig0: Vec<f32> = (0..dim).map(|j| cur[2 * dim + j] - init[2 * dim + j]).collect();
        let dot: f64 = dec0.iter().zip(orig0.iter()).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
        let na: f64 = dec0.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = orig0.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(cos > 0.99, "engram Q4 cosine too low: {cos}");
    }

    #[test]
    fn spk1_and_engram_bf16_tail_decode_roundtrip() {
        let mut raw = Vec::new();
        raw.extend_from_slice(SPK1_MAGIC);
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&16u32.to_le_bytes());
        // Deliberately unsorted indices to test canonical sorting
        raw.extend_from_slice(&10u32.to_le_bytes());
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&bf16::from_f32(-0.25).to_le_bytes());
        raw.extend_from_slice(&bf16::from_f32(0.5).to_le_bytes());
        let (idx, vals) = decode_spk1(&raw, 16).unwrap();
        assert_eq!(idx, vec![3, 10]);
        assert!((vals[0] - 0.5).abs() < 1e-2);
        assert!((vals[1] + 0.25).abs() < 1e-2);

        let mut tail = Vec::new();
        tail.extend_from_slice(&2u32.to_le_bytes());
        tail.extend_from_slice(&1u32.to_le_bytes());
        tail.extend_from_slice(&4u32.to_le_bytes());
        for &v in &[0.125_f32, -0.5, 0.25, 0.75, -0.125, 0.5, -0.25, -0.75] {
            tail.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let (rows, ev) = decode_engram_bf16_tail(&tail, 4).unwrap();
        assert_eq!(rows, vec![1, 4]);
        assert_eq!(ev.len(), 8);
        assert!((ev[0] - 0.125).abs() < 1e-2);
        assert!((ev[7] + 0.75).abs() < 1e-2);
    }

    #[test]
    fn spk3_flat_expansion_preserves_fp32_controls_order_and_scale() {
        // Model layout: [0..8192) matrix A, [8192..8193) gate (-1.25e-8),
        // [8193..8197) norm (0,1,2,3), [8197..16389) matrix B (all 2.0).
        let compact_len = 16384usize;
        let mut compact_delta = vec![1.0_f32; compact_len];
        for v in &mut compact_delta[8192..] {
            *v = 2.0;
        }
        let (spk2_raw, _) = encode_spk2(&compact_delta, 1.0 / 16.0, None).unwrap();
        let compact = decode_spk2(&spk2_raw, compact_len).unwrap();
        let dec = DecodedSpk3 {
            scale: 0.5,
            control_ranges: vec![(8192, 1), (8193, 4)],
            controls: vec![-1.25e-8_f32, 0.0, 1.0, 2.0, 3.0],
            compact,
        };
        let (idx, vals) = expand_spk3_flat(&dec, 16389).unwrap();

        // Must be strictly ascending and within [0, 16389)
        assert_eq!(idx.len(), dec.controls.len() + dec.compact.indices.len());
        assert!(idx.windows(2).all(|w| w[0] < w[1]));
        assert!(*idx.last().unwrap() < 16389);

        // First gap [0..8192) must NOT be shifted past 8192!
        let left_cnt = idx.iter().filter(|&&i| i < 8192).count();
        assert_eq!(left_cnt, 512, "expected 512 compact entries in [0..8192), got {left_cnt}");
        for (&i, &v) in idx.iter().zip(vals.iter()).filter(|&(&i, _)| i < 8192) {
            assert!((v - 0.5).abs() < 1e-2, "left matrix coord {i} scaled wrong: {v}");
        }

        // Controls at 8192..8197 preserved losslessly in FP32 and scaled by 0.5
        let gate_pos = idx.binary_search(&8192).expect("missing gate control 8192");
        assert!((vals[gate_pos] - (-1.25e-8_f32 * 0.5)).abs() < 1e-13);
        for k in 0..4u32 {
            let p = idx.binary_search(&(8193 + k)).expect("missing norm control");
            assert!((vals[p] - (k as f32) * 0.5).abs() < 1e-6);
        }

        // Trailing gap [8197..16389) shifted by +5 (removed controls) and scaled to 1.0
        let right_cnt = idx.iter().filter(|&&i| i >= 8197).count();
        assert_eq!(right_cnt, 512, "expected 512 compact entries in [8197..16389), got {right_cnt}");
        for (&i, &v) in idx.iter().zip(vals.iter()).filter(|&(&i, _)| i >= 8197) {
            assert!((v - 1.0).abs() < 1e-2, "right matrix coord {i} scaled wrong: {v}");
        }

        // Wire-level decode_spk3_flat rejects bad magic / truncated payloads cleanly
        assert!(decode_spk3_flat(b"BAD!").is_err());
    }
}
