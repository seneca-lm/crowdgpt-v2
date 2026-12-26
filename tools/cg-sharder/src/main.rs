//! `cg-sharder`: Binary `CGS1` Token Shard Builder + Mandatory FineWeb2-HQ Content-Filter Audit Gate.

mod filter;

use anyhow::{Context, Result, bail};
use cg_data::TokenShard;
use clap::{Parser, Subcommand};
use filter::{
    DEFAULT_REJECT_THRESHOLD, DEFAULT_STRIDE_CHARS, DEFAULT_WINDOW_CHARS, FILTER_VERSION,
    run_filter_audit, scan_document_overlapping,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "cg-sharder",
    about = "CrowdGPT v2 Binary Token Sharder (CGS1) with Mandatory FineWeb2-HQ Filter Audit Gate"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the mandatory multilingual FineWeb2-HQ vulgarity/erotica filter audit (incl. misspelled
    /// poor-grammar German erotica and medical/educational false-positive guards).
    AuditFilter {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Filter raw JSONL (`{"text": "..."}`) documents via whole-document exclusion and build a
    /// verified `CGS1` binary token shard + review audit manifest.
    Build {
        #[arg(long)]
        source: String,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 65_536)]
        vocab_size: u32,
        #[arg(long)]
        manifest_out: Option<PathBuf>,
    },
    /// Inspect and SHA-256 verify an existing `CGS1` binary token shard.
    Inspect {
        shard: PathBuf,
    },
}

#[derive(Deserialize)]
struct JsonlDoc {
    text: String,
}

#[derive(Serialize)]
struct ReviewSample {
    doc_index: usize,
    score: f32,
    signals: Vec<String>,
    excerpt: String,
}

#[derive(Serialize)]
struct BuildManifest {
    source_dataset: String,
    filter_version: String,
    filter_audit_passed: bool,
    docs_seen: usize,
    docs_retained: usize,
    docs_rejected: usize,
    reject_rate: f64,
    total_tokens: u64,
    shard_sha256: String,
    retained_review_sample: Vec<ReviewSample>,
    rejected_review_sample: Vec<ReviewSample>,
}

/// Deterministic byte/word hash tokenizer fallback for dev/smoke shard builds when no external
/// HuggingFace BPE tokenizer JSON is supplied.
fn hash_tokenize_doc(text: &str, vocab_size: u32) -> Vec<u32> {
    let v = vocab_size.max(256);
    let mut out = Vec::new();
    for word in text.split_whitespace() {
        let mut h: u64 = 14695981039346656037;
        for b in word.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(1099511628211);
        }
        out.push(((h % u64::from(v - 4)) as u32) + 4);
    }
    out.push(2); // EOS
    out
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::AuditFilter { out } => {
            let report = run_filter_audit();
            let json = serde_json::to_string_pretty(&report)?;
            if let Some(p) = out {
                fs::write(&p, &json)?;
            }
            println!("{json}");
            if !report.overall_passed {
                bail!("FineWeb2-HQ content filter audit FAILED");
            }
        }
        Command::Build {
            source,
            input,
            output,
            vocab_size,
            manifest_out,
        } => {
            // Mandatory pre-build audit gate (strictly enforced for all FineWeb2-HQ builds!)
            let audit = run_filter_audit();
            if !audit.overall_passed {
                bail!(
                    "refusing to build shard for '{}': content filter audit failed: {:?}",
                    source,
                    audit.failures
                );
            }

            let file = fs::File::open(&input)
                .with_context(|| format!("open input JSONL '{}'", input.display()))?;
            let reader = BufReader::new(file);

            let mut tokens: Vec<u32> = Vec::new();
            let mut doc_offsets: Vec<u64> = Vec::new();
            let mut docs_seen = 0usize;
            let mut docs_retained = 0usize;
            let mut docs_rejected = 0usize;
            let mut retained_sample = Vec::new();
            let mut rejected_sample = Vec::new();

            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let text = if trimmed.starts_with('{') {
                    serde_json::from_str::<JsonlDoc>(trimmed)?.text
                } else {
                    trimmed.to_owned()
                };
                let dec = scan_document_overlapping(
                    &text,
                    DEFAULT_WINDOW_CHARS,
                    DEFAULT_STRIDE_CHARS,
                    DEFAULT_REJECT_THRESHOLD,
                );
                let excerpt: String = text.chars().take(160).collect();
                if dec.rejected {
                    docs_rejected += 1;
                    if rejected_sample.len() < 10 {
                        rejected_sample.push(ReviewSample {
                            doc_index: docs_seen,
                            score: dec.max_passage_score,
                            signals: dec.matched_signals,
                            excerpt,
                        });
                    }
                } else {
                    docs_retained += 1;
                    if retained_sample.len() < 10 {
                        retained_sample.push(ReviewSample {
                            doc_index: docs_seen,
                            score: dec.max_passage_score,
                            signals: dec.matched_signals,
                            excerpt,
                        });
                    }
                    doc_offsets.push(tokens.len() as u64);
                    tokens.extend(hash_tokenize_doc(&text, vocab_size));
                }
                docs_seen += 1;
            }

            if tokens.is_empty() {
                bail!("no retained tokens after filtering '{}'", input.display());
            }

            let shard = TokenShard::new(vocab_size, doc_offsets, tokens, &source, true)?;
            shard.save(&output)?;

            let manifest = BuildManifest {
                source_dataset: source,
                filter_version: FILTER_VERSION.to_owned(),
                filter_audit_passed: true,
                docs_seen,
                docs_retained,
                docs_rejected,
                reject_rate: docs_rejected as f64 / docs_seen.max(1) as f64,
                total_tokens: shard.header.token_count,
                shard_sha256: shard.header.content_sha256.clone(),
                retained_review_sample: retained_sample,
                rejected_review_sample: rejected_sample,
            };
            let json = serde_json::to_string_pretty(&manifest)?;
            if let Some(mp) = manifest_out {
                fs::write(&mp, &json)?;
            }
            println!("{json}");
        }
        Command::Inspect { shard } => {
            let s = TokenShard::load(&shard)?;
            println!("{}", serde_json::to_string_pretty(&s.header)?);
        }
    }
    Ok(())
}
