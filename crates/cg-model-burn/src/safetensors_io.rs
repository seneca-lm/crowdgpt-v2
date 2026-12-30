//! Native, zero-dependency HuggingFace `safetensors` Import & Export for CrowdGPT v2.
//!
//! Supports:
//! - Standard HuggingFace `model.safetensors` (single file) and sharded
//!   `model.safetensors.index.json` directories with `F32`, `BF16`, and `F16` tensors.
//! - Automatic `"model."` prefix stripping & `config.json` serialization.
//! - Direct CrowdGPT v1.7 flat-packed blob import (`model__*.safetensors` +
//!   `engram__*.safetensors`) for seamless warm-start & production checkpoint verification.
//! - Parallel `rayon` encoding/decoding across all CPU cores.

use crate::weights::{init_deterministic, parameter_specs};
use anyhow::{Context, Result, bail};
use cg_proto::{ModelSpec, MoeRouterMode};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveDType {
    F32,
    Bf16,
    F16,
}

impl SaveDType {
    fn tag(self) -> &'static str {
        match self {
            SaveDType::F32 => "F32",
            SaveDType::Bf16 => "BF16",
            SaveDType::F16 => "F16",
        }
    }

    fn byte_width(self) -> usize {
        match self {
            SaveDType::F32 => 4,
            SaveDType::Bf16 | SaveDType::F16 => 2,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct ShardedIndex {
    weight_map: BTreeMap<String, String>,
}

fn decode_bytes_to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            if raw.len() % 4 != 0 {
                bail!("invalid F32 tensor byte length {}", raw.len());
            }
            let out: Vec<f32> = raw
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(out)
        }
        "BF16" => {
            if raw.len() % 2 != 0 {
                bail!("invalid BF16 tensor byte length {}", raw.len());
            }
            let out: Vec<f32> = raw
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            Ok(out)
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                bail!("invalid F16 tensor byte length {}", raw.len());
            }
            let out: Vec<f32> = raw
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype '{other}' (expected F32, BF16, or F16)"),
    }
}

fn encode_f32_to_bytes(values: &[f32], dtype: SaveDType) -> Vec<u8> {
    match dtype {
        SaveDType::F32 => {
            let mut out = vec![0u8; values.len() * 4];
            out.par_chunks_exact_mut(4)
                .zip(values.par_iter())
                .for_each(|(dst, &v)| dst.copy_from_slice(&v.to_le_bytes()));
            out
        }
        SaveDType::Bf16 => {
            let mut out = vec![0u8; values.len() * 2];
            out.par_chunks_exact_mut(2)
                .zip(values.par_iter())
                .for_each(|(dst, &v)| dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes()));
            out
        }
        SaveDType::F16 => {
            let mut out = vec![0u8; values.len() * 2];
            out.par_chunks_exact_mut(2)
                .zip(values.par_iter())
                .for_each(|(dst, &v)| dst.copy_from_slice(&f16::from_f32(v).to_le_bytes()));
            out
        }
    }
}

/// Writes a spec-compliant HuggingFace `.safetensors` file (8-byte aligned JSON header).
pub fn save_safetensors(
    path: &Path,
    tensors: &[(&str, &[usize], &[f32], SaveDType)],
    metadata: Option<BTreeMap<String, String>>,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k, serde_json::Value::String(v));
        }
        header_map.insert("__metadata__".into(), serde_json::Value::Object(m));
    }

    let mut offset: usize = 0;
    for &(name, shape, data, dtype) in tensors {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            bail!(
                "safetensors export shape mismatch for '{name}': shape {shape:?} ({expected}) != data len {}",
                data.len()
            );
        }
        let nbytes = data.len() * dtype.byte_width();
        let entry = TensorHeaderEntry {
            dtype: dtype.tag().into(),
            shape: shape.to_vec(),
            data_offsets: [offset, offset + nbytes],
        };
        header_map.insert(name.into(), serde_json::to_value(entry)?);
        offset += nbytes;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    // Pad header with ASCII spaces to an 8-byte boundary (HuggingFace alignment convention)
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let file = File::create(path)
        .with_context(|| format!("failed to create safetensors file '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
    writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&header_bytes)?;

    for &(_name, _shape, data, dtype) in tensors {
        let encoded = encode_f32_to_bytes(data, dtype);
        writer.write_all(&encoded)?;
    }
    writer.flush()?;
    Ok(())
}

/// Reads all tensors from a single `.safetensors` file as `(shape, Vec<f32>)`.
pub fn load_safetensors_file(path: &Path) -> Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open safetensors file '{}'", path.display()))?;
    let file_len = file.metadata()?.len() as usize;
    if file_len < 8 {
        bail!("safetensors file '{}' is truncated (< 8 bytes)", path.display());
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .context("safetensors header length overflow")?;
    if data_start > file_len || header_len > 100 * 1024 * 1024 {
        bail!(
            "invalid safetensors header_len={header_len} for file size {file_len}"
        );
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)?;
    let root: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header_bytes).context("invalid safetensors JSON header")?;

    let mut entries: Vec<(String, TensorHeaderEntry)> = Vec::new();
    for (k, v) in root {
        if k == "__metadata__" {
            continue;
        }
        let entry: TensorHeaderEntry =
            serde_json::from_value(v).with_context(|| format!("invalid header entry for '{k}'"))?;
        let [start, end] = entry.data_offsets;
        if end < start || data_start.saturating_add(end) > file_len {
            bail!(
                "out-of-bounds data_offsets [{start}, {end}] for tensor '{k}' (file_len={file_len})"
            );
        }
        entries.push((k, entry));
    }

    // Sort by file offset for sequential disk I/O
    entries.sort_by_key(|(_, e)| e.data_offsets[0]);

    let mut out = BTreeMap::new();
    for (name, entry) in entries {
        let [start, end] = entry.data_offsets;
        let len = end - start;
        file.seek(SeekFrom::Start((data_start + start) as u64))?;
        let mut raw = vec![0u8; len];
        file.read_exact(&mut raw)?;
        let vals = decode_bytes_to_f32(&entry.dtype, &raw)
            .with_context(|| format!("failed to decode tensor '{name}'"))?;
        let expected: usize = entry.shape.iter().product();
        if vals.len() != expected {
            bail!(
                "tensor '{name}' decoded {} floats, shape {:?} expects {expected}",
                vals.len(),
                entry.shape
            );
        }
        out.insert(name, (entry.shape, vals));
    }

    Ok(out)
}

/// Exports a full HuggingFace-compatible checkpoint directory (`config.json` + `model.safetensors`).
/// Keeps 1D control tensors in FP32 when saving `BF16`/`F16` if `keep_controls_f32` is true,
/// or saves everything uniformly in `dtype`.
pub fn save_hf_checkpoint(
    dir: &Path,
    spec: &ModelSpec,
    core_weights: &BTreeMap<String, Vec<f32>>,
    engram_table: Option<&[f32]>,
    dtype: SaveDType,
    keep_controls_f32: bool,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let cfg_path = dir.join("config.json");
    fs::write(&cfg_path, serde_json::to_string_pretty(spec)?)?;

    let specs = parameter_specs(spec);
    let mut tensor_refs: Vec<(&str, Vec<usize>, &[f32], SaveDType)> = Vec::with_capacity(specs.len() + 1);
    for p in &specs {
        let data = core_weights
            .get(&p.name)
            .with_context(|| format!("missing weight '{}' during HF checkpoint export", p.name))?;
        let save_dt = if keep_controls_f32 && p.is_1d_control {
            SaveDType::F32
        } else {
            dtype
        };
        tensor_refs.push((p.name.as_str(), p.shape.clone(), data.as_slice(), save_dt));
    }

    if let (Some(eg), Some(tbl)) = (&spec.engram, engram_table) {
        tensor_refs.push(("engram.table.weight", vec![eg.buckets, eg.dim], tbl, dtype));
    }

    let borrowed: Vec<(&str, &[usize], &[f32], SaveDType)> = tensor_refs
        .iter()
        .map(|(n, s, d, dt)| (*n, s.as_slice(), *d, *dt))
        .collect();

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    meta.insert("crowdgpt_v2_model".into(), spec.name.clone());
    meta.insert("crowdgpt_v2_spec_sha256".into(), spec.spec_sha256());

    save_safetensors(&dir.join("model.safetensors"), &borrowed, Some(meta))?;
    Ok(())
}

/// Encodes a full HuggingFace `model.safetensors` payload directly into an in-memory `Vec<u8>`
/// (for zero-temp-file presigned HTTP/S3/R2 uploads in `cg-agg`). Accepts `Vec<f32>` or `Arc<Vec<f32>>`.
pub fn encode_hf_safetensors_bytes<V: Borrow<Vec<f32>>>(
    spec: &ModelSpec,
    weights: &BTreeMap<String, V>,
    dtype: SaveDType,
    keep_controls_f32: bool,
) -> Result<Vec<u8>> {
    let specs = parameter_specs(spec);
    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), serde_json::Value::String("pt".into()));
    meta.insert("crowdgpt_v2_model".into(), serde_json::Value::String(spec.name.clone()));
    meta.insert(
        "crowdgpt_v2_spec_sha256".into(),
        serde_json::Value::String(spec.spec_sha256()),
    );
    header_map.insert("__metadata__".into(), serde_json::Value::Object(meta));

    let mut ordered: Vec<(&[f32], SaveDType)> = Vec::with_capacity(specs.len() + 1);
    let mut offset = 0usize;
    for p in &specs {
        let data: &[f32] = weights
            .get(&p.name)
            .with_context(|| format!("missing weight '{}' during HF byte export", p.name))?
            .borrow();
        let save_dt = if keep_controls_f32 && p.is_1d_control {
            SaveDType::F32
        } else {
            dtype
        };
        let nbytes = data.len() * save_dt.byte_width();
        let entry = TensorHeaderEntry {
            dtype: save_dt.tag().into(),
            shape: p.shape.clone(),
            data_offsets: [offset, offset + nbytes],
        };
        header_map.insert(p.name.clone(), serde_json::to_value(entry)?);
        ordered.push((data, save_dt));
        offset += nbytes;
    }
    if let (Some(eg), Some(tbl_v)) = (&spec.engram, weights.get("engram.table.weight")) {
        let tbl: &[f32] = tbl_v.borrow();
        let nbytes = tbl.len() * dtype.byte_width();
        let entry = TensorHeaderEntry {
            dtype: dtype.tag().into(),
            shape: vec![eg.buckets, eg.dim],
            data_offsets: [offset, offset + nbytes],
        };
        header_map.insert("engram.table.weight".into(), serde_json::to_value(entry)?);
        ordered.push((tbl, dtype));
        offset += nbytes;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (data, dt) in ordered {
        out.extend_from_slice(&encode_f32_to_bytes(data, dt));
    }
    Ok(out)
}

/// Decodes a HuggingFace `model.safetensors` byte buffer into a flat `BTreeMap<String, Vec<f32>>`
/// (including optional `engram.table.weight`) and validates all tensor sizes against `spec`.
pub fn decode_hf_safetensors_bytes(
    bytes: &[u8],
    spec: &ModelSpec,
) -> Result<BTreeMap<String, Vec<f32>>> {
    if bytes.len() < 8 {
        bail!("safetensors buffer truncated (< 8 bytes)");
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .context("safetensors header_len overflow")?;
    if data_start > bytes.len() || header_len > 100 * 1024 * 1024 {
        bail!("invalid safetensors header_len={header_len} for buf size {}", bytes.len());
    }
    let root: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..data_start]).context("invalid safetensors JSON header")?;

    let mut entries: Vec<(String, TensorHeaderEntry)> = Vec::new();
    for (k, v) in root {
        if k == "__metadata__" {
            // Validate declared distributed spec identity when present (Astra `idea_013`);
            // external/generic HF checkpoints without `crowdgpt_v2_spec_sha256` remain supported.
            if let Some(declared_sha) = v.get("crowdgpt_v2_spec_sha256").and_then(|s| s.as_str()) {
                let expected_sha = spec.spec_sha256();
                if declared_sha != expected_sha {
                    bail!(
                        "checkpoint spec_sha256 mismatch: file declares '{declared_sha}', expected '{expected_sha}' for model '{}'",
                        spec.name
                    );
                }
            }
            continue;
        }
        let clean = k.strip_prefix("model.").unwrap_or(&k).to_owned();
        let entry: TensorHeaderEntry = serde_json::from_value(v)?;
        entries.push((clean, entry));
    }

    let decoded: Vec<Result<(String, Vec<usize>, Vec<f32>)>> = entries
        .into_par_iter()
        .map(|(name, entry)| {
            let [s, e] = entry.data_offsets;
            if e < s || data_start.saturating_add(e) > bytes.len() {
                bail!("out-of-bounds data_offsets [{s}, {e}] on '{name}'");
            }
            let vals = decode_bytes_to_f32(&entry.dtype, &bytes[data_start + s..data_start + e])?;
            let expected: usize = entry.shape.iter().product();
            if vals.len() != expected {
                bail!("tensor '{name}' decoded {} floats, expected {expected}", vals.len());
            }
            Ok((name, entry.shape, vals))
        })
        .collect();

    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut map = BTreeMap::new();
    for r in decoded {
        let (k, sh, v) = r?;
        shapes.insert(k.clone(), sh);
        map.insert(k, v);
    }

    // Validate all required spec tensors exist with EXACT true shape (catches silent transpose bugs!)
    for p in parameter_specs(spec) {
        let got = map
            .get(&p.name)
            .with_context(|| format!("missing tensor '{}' in safetensors buffer", p.name))?;
        let got_shape = &shapes[&p.name];
        if got.len() != p.numel() || got_shape != &p.shape {
            bail!(
                "tensor '{}' shape {:?} (len {}) != expected {:?} (len {})",
                p.name,
                got_shape,
                got.len(),
                p.shape,
                p.numel()
            );
        }
    }
    if let Some(eg) = &spec.engram {
        if let Some(tbl) = map.get("engram.table.weight") {
            let got_shape = &shapes["engram.table.weight"];
            if tbl.len() != eg.buckets * eg.dim || got_shape != &vec![eg.buckets, eg.dim] {
                bail!(
                    "engram.table.weight shape {:?} (len {}) != expected [{}, {}]",
                    got_shape,
                    tbl.len(),
                    eg.buckets,
                    eg.dim
                );
            }
        }
    }
    Ok(map)
}

/// Loads a HuggingFace checkpoint from either:
/// - a single `.safetensors` file,
/// - a directory containing `model.safetensors`, or
/// - a sharded directory containing `model.safetensors.index.json`.
///
/// Automatically strips an optional `"model."` key prefix and validates every tensor shape &
/// count against `spec`.
pub fn load_hf_checkpoint(
    path: &Path,
    spec: &ModelSpec,
) -> Result<(BTreeMap<String, Vec<f32>>, Option<Vec<f32>>)> {
    let mut raw_map: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();

    if path.is_file() {
        raw_map = load_safetensors_file(path)?;
    } else if path.is_dir() {
        let single = path.join("model.safetensors");
        let index = path.join("model.safetensors.index.json");
        if single.is_file() {
            raw_map = load_safetensors_file(&single)?;
        } else if index.is_file() {
            let idx_text = fs::read_to_string(&index)?;
            let idx: ShardedIndex = serde_json::from_str(&idx_text)?;
            let shard_files: BTreeSet<String> = idx.weight_map.values().cloned().collect();
            for shard in shard_files {
                let shard_tensors = load_safetensors_file(&path.join(&shard))?;
                raw_map.extend(shard_tensors);
            }
        } else {
            bail!(
                "directory '{}' contains neither model.safetensors nor model.safetensors.index.json",
                path.display()
            );
        }
    } else {
        bail!("checkpoint path '{}' does not exist", path.display());
    }

    // Normalize optional `"model."` prefix used by HF wrappers
    let mut normalized: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (k, v) in raw_map {
        let clean = k.strip_prefix("model.").unwrap_or(&k).to_owned();
        normalized.insert(clean, v);
    }

    let specs = parameter_specs(spec);
    let mut core = BTreeMap::new();
    for p in specs {
        let (shape, vals) = normalized
            .remove(&p.name)
            .with_context(|| format!("missing tensor '{}' in checkpoint '{}'", p.name, path.display()))?;
        let expected = p.numel();
        if vals.len() != expected || shape != p.shape {
            bail!(
                "tensor '{}' has shape {:?} ({} elems), expected shape {:?} ({} elems)",
                p.name,
                shape,
                vals.len(),
                p.shape,
                expected
            );
        }
        core.insert(p.name, vals);
    }

    let engram = if let Some(eg) = &spec.engram {
        if let Some((_shape, vals)) = normalized.remove("engram.table.weight") {
            let expected = eg.buckets * eg.dim;
            if vals.len() != expected {
                bail!(
                    "engram.table.weight has {} elements, expected {expected}",
                    vals.len()
                );
            }
            Some(vals)
        } else {
            None
        }
    } else {
        None
    };

    Ok((core, engram))
}

/// Imports CrowdGPT v1.7's flat-packed safetensors blobs (`model__*.safetensors` containing
/// a single 1D `"weights"` tensor in canonical `named_parameters()` order, plus optional
/// `engram__*.safetensors`).
pub fn load_v17_flat_blobs(
    spec: &ModelSpec,
    model_blob: &Path,
    engram_blob: Option<&Path>,
) -> Result<(BTreeMap<String, Vec<f32>>, Option<Vec<f32>>)> {
    let mut model_tensors = load_safetensors_file(model_blob)?;
    let (_shape, flat) = model_tensors
        .remove("weights")
        .with_context(|| format!("expected flat 'weights' tensor in '{}'", model_blob.display()))?;

    let specs = parameter_specs(spec);
    let expected_total: usize = specs.iter().map(|p| p.numel()).sum();
    if flat.len() != expected_total {
        bail!(
            "flat v1.7 model blob has {} elements, expected {expected_total} for spec '{}'",
            flat.len(),
            spec.name
        );
    }

    let mut core = BTreeMap::new();
    let mut cursor = 0usize;
    for p in specs {
        let n = p.numel();
        core.insert(p.name, flat[cursor..cursor + n].to_vec());
        cursor += n;
    }

    let engram = match (&spec.engram, engram_blob) {
        (Some(eg), Some(ep)) => {
            let mut eg_tensors = load_safetensors_file(ep)?;
            let (_s, vals) = eg_tensors
                .remove("weights")
                .or_else(|| eg_tensors.remove("engram.table.weight"))
                .or_else(|| eg_tensors.into_values().next())
                .with_context(|| format!("no tensor found in engram blob '{}'", ep.display()))?;
            let expected = eg.buckets * eg.dim;
            if vals.len() != expected {
                bail!(
                    "v1.7 engram blob has {} elements, expected {expected}",
                    vals.len()
                );
            }
            Some(vals)
        }
        (Some(_), None) => {
            bail!(
                "spec '{}' enables Engram but no engram_blob path was provided to load_v17_flat_blobs",
                spec.name
            );
        }
        (None, _) => None,
    };

    Ok((core, engram))
}

/// Two-stage legacy dense-to-MoE converter (Astra Preflight B):
///   Stage 1: Strictly loads legacy flat dense v1.7 blobs against `dense_spec` (requiring Engram when enabled).
///   Stage 2: Deterministically initializes `moe_spec` (e.g. `ZeroDown` + `init_alpha`) and overlays
///            every dense anchor tensor by exact canonical name & shape, leaving ONLY new MoE tensors initialized!
pub fn load_dense_v17_into_moe_spec(
    dense_spec: &ModelSpec,
    moe_spec: &ModelSpec,
    model_blob: &Path,
    engram_blob: Option<&Path>,
    moe_init_seed: u64,
) -> Result<(BTreeMap<String, Vec<f32>>, Option<Vec<f32>>)> {
    let (dense_core, dense_engram) = load_v17_flat_blobs(dense_spec, model_blob, engram_blob)?;
    let (mut moe_core, _moe_engram) = init_deterministic(moe_spec, moe_init_seed);

    for (k, v) in dense_core {
        let dst = moe_core
            .get_mut(&k)
            .with_context(|| format!("dense anchor key '{k}' not present in target MoE spec '{}'", moe_spec.name))?;
        if dst.len() != v.len() {
            bail!(
                "dense->MoE shape mismatch on '{k}': dense={} vs moe={}",
                v.len(),
                dst.len()
            );
        }
        *dst = v;
    }
    Ok((moe_core, dense_engram))
}

/// Transposes a row-major `[rows, cols]` matrix into `[cols, rows]`.
pub fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_base + c];
        }
    }
    dst
}

/// Imports a Python `crowd-moe-lab` specialist package (`crowd_moe/merge.py` safetensors format)
/// into an already-initialized Rust `core` weight map!
///
/// Handles the exact Python->Rust layout conversion (Astra Preflight B):
/// - Python stores batched `[E_pkg, in, out]` (`gate_proj`/`up_proj`: `[E_pkg, D, d_e]`, `down_proj`: `[E_pkg, d_e, D]`)
/// - Rust stores per-expert `[out, in]` (`gate_proj`/`up_proj`: `[d_e, D]`, `down_proj`: `[D, d_e]`)
/// - Strictly validates exact 3D/2D tensor shapes (never just element counts!), splits by expert slot,
///   transposes ALL THREE projections, and copies `router.keys`, `router.bias`, and `alpha` faithfully!
pub fn import_python_specialist_package(
    pkg_path: &Path,
    moe_spec: &ModelSpec,
    target_expert_slots: &[usize],
    core_weights: &mut BTreeMap<String, Vec<f32>>,
) -> Result<()> {
    let moe = moe_spec
        .moe
        .as_ref()
        .context("import_python_specialist_package requires a MoE-enabled ModelSpec")?;
    let d = moe_spec.hidden_size;
    let de = moe.expert_intermediate_size;
    let e_pkg = target_expert_slots.len();
    if e_pkg == 0 {
        bail!("target_expert_slots must be non-empty");
    }
    for &slot in target_expert_slots {
        if slot >= moe.num_experts {
            bail!("target expert slot {slot} >= num_experts {}", moe.num_experts);
        }
    }

    let raw = load_safetensors_file(pkg_path)?;

    let mut bank_pairs: Vec<(String, String, usize)> = Vec::new();
    for i in 0..moe_spec.num_entry_layers {
        if moe.applies_to_section(cg_proto::BlockSection::Entry) {
            bank_pairs.push((format!("entry_{i}"), format!("entry_blocks.{i}"), 1));
        }
    }
    for i in 0..moe_spec.num_core_layers {
        if moe.applies_to_section(cg_proto::BlockSection::Core) {
            bank_pairs.push((format!("core_{i}"), format!("core_blocks.{i}"), moe_spec.max_loops));
        }
    }
    for i in 0..moe_spec.num_exit_layers {
        if moe.applies_to_section(cg_proto::BlockSection::Exit) {
            bank_pairs.push((format!("exit_{i}"), format!("exit_blocks.{i}"), 1));
        }
    }

    for (py_key, rs_prefix, alpha_slots) in bank_pairs {
        // 1. gate_proj & up_proj: Python [E_pkg, D, d_e] -> Rust [d_e, D] per expert
        for proj in ["gate_proj", "up_proj"] {
            let py_name = format!("{py_key}.{proj}");
            let (sh, vals) = raw
                .get(&py_name)
                .with_context(|| format!("missing '{py_name}' in Python package '{}'", pkg_path.display()))?;
            if sh != &vec![e_pkg, d, de] {
                bail!(
                    "Python '{py_name}' shape {:?} != expected [{e_pkg}, {d}, {de}]",
                    sh
                );
            }
            let slice_len = d * de;
            for (pkg_e, &rust_slot) in target_expert_slots.iter().enumerate() {
                let slice = &vals[pkg_e * slice_len..(pkg_e + 1) * slice_len];
                let transposed = transpose_2d(slice, d, de); // [D, d_e] -> [d_e, D]
                let rs_name = format!("{rs_prefix}.moe.experts.{rust_slot}.{proj}.weight");
                let dst = core_weights
                    .get_mut(&rs_name)
                    .with_context(|| format!("missing Rust target '{rs_name}'"))?;
                *dst = transposed;
            }
        }

        // 2. down_proj: Python [E_pkg, d_e, D] -> Rust [D, d_e] per expert
        {
            let py_name = format!("{py_key}.down_proj");
            let (sh, vals) = raw
                .get(&py_name)
                .with_context(|| format!("missing '{py_name}' in Python package '{}'", pkg_path.display()))?;
            if sh != &vec![e_pkg, de, d] {
                bail!(
                    "Python '{py_name}' shape {:?} != expected [{e_pkg}, {de}, {d}]",
                    sh
                );
            }
            let slice_len = de * d;
            for (pkg_e, &rust_slot) in target_expert_slots.iter().enumerate() {
                let slice = &vals[pkg_e * slice_len..(pkg_e + 1) * slice_len];
                let transposed = transpose_2d(slice, de, d); // [d_e, D] -> [D, d_e]
                let rs_name = format!("{rs_prefix}.moe.experts.{rust_slot}.down_proj.weight");
                let dst = core_weights
                    .get_mut(&rs_name)
                    .with_context(|| format!("missing Rust target '{rs_name}'"))?;
                *dst = transposed;
            }
        }

        // 3. Router keys [E_pkg, D] & bias [E_pkg]
        if moe.router_mode == MoeRouterMode::CosineSigmoid {
            let k_name = format!("{py_key}.router.keys");
            let (k_sh, k_vals) = raw
                .get(&k_name)
                .with_context(|| format!("missing '{k_name}' in Python package"))?;
            if k_sh != &vec![e_pkg, d] {
                bail!("Python '{k_name}' shape {:?} != expected [{e_pkg}, {d}]", k_sh);
            }
            let rs_keys = core_weights
                .get_mut(&format!("{rs_prefix}.moe.router.keys"))
                .context("missing Rust router.keys")?;
            for (pkg_e, &rust_slot) in target_expert_slots.iter().enumerate() {
                rs_keys[rust_slot * d..(rust_slot + 1) * d]
                    .copy_from_slice(&k_vals[pkg_e * d..(pkg_e + 1) * d]);
            }

            let b_name = format!("{py_key}.router.bias");
            let (b_sh, b_vals) = raw
                .get(&b_name)
                .with_context(|| format!("missing '{b_name}' in Python package"))?;
            if b_sh != &vec![e_pkg] {
                bail!("Python '{b_name}' shape {:?} != expected [{e_pkg}]", b_sh);
            }
            let rs_bias = core_weights
                .get_mut(&format!("{rs_prefix}.moe.router.bias"))
                .context("missing Rust router.bias")?;
            for (pkg_e, &rust_slot) in target_expert_slots.iter().enumerate() {
                rs_bias[rust_slot] = b_vals[pkg_e];
            }
        }

        // 4. Per-loop alpha [slots, E_pkg] -> Rust [slots, E_total]
        if moe.per_loop_alpha {
            let a_name = format!("{py_key}.alpha");
            let (a_sh, a_vals) = raw
                .get(&a_name)
                .with_context(|| format!("missing '{a_name}' in Python package"))?;
            if a_sh != &vec![alpha_slots, e_pkg] {
                bail!(
                    "Python '{a_name}' shape {:?} != expected [{alpha_slots}, {e_pkg}]",
                    a_sh
                );
            }
            let rs_alpha = core_weights
                .get_mut(&format!("{rs_prefix}.moe.alpha"))
                .context("missing Rust moe.alpha")?;
            for lp in 0..alpha_slots {
                for (pkg_e, &rust_slot) in target_expert_slots.iter().enumerate() {
                    rs_alpha[lp * moe.num_experts + rust_slot] = a_vals[lp * e_pkg + pkg_e];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::init_deterministic;

    #[test]
    fn hf_safetensors_roundtrip_f32_and_bf16() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let (core, engram) = init_deterministic(&spec, 77);
        let tmp = std::env::temp_dir().join(format!("cg_st_test_{}", std::process::id()));

        // 1. Exact F32 roundtrip
        save_hf_checkpoint(&tmp, &spec, &core, engram.as_deref(), SaveDType::F32, true).unwrap();
        let (loaded_core, loaded_engram) = load_hf_checkpoint(&tmp, &spec).unwrap();
        assert_eq!(loaded_core.len(), core.len());
        for (k, v) in &core {
            assert_eq!(loaded_core[k], *v, "mismatch on {k}");
        }
        assert_eq!(loaded_engram, engram);

        // 2. BF16 roundtrip (controls stay exact F32, 2D weights within BF16 tolerance)
        save_hf_checkpoint(&tmp, &spec, &core, engram.as_deref(), SaveDType::Bf16, true).unwrap();
        let (loaded_bf, _) = load_hf_checkpoint(&tmp, &spec).unwrap();
        for p in parameter_specs(&spec) {
            let orig = &core[&p.name];
            let got = &loaded_bf[&p.name];
            let max_diff = orig
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if p.is_1d_control {
                assert_eq!(max_diff, 0.0, "control {} should stay exact f32", p.name);
            } else {
                assert!(max_diff < 1e-3, "bf16 diff too large on {}: {max_diff}", p.name);
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
