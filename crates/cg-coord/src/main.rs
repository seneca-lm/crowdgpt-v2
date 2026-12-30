use anyhow::{Result, bail};
use cg_coord::{CoordConfig, CoordState, build_router};
use cg_data::TokenShard;
use cg_model_burn::{SaveDType, save_hf_checkpoint, weights::init_deterministic};
use cg_proto::{
    ModelSpec, MoeMode, TicketSigner, WallClockSchedulerConfig, parse_cli_optim_profile,
};
use cg_storage::{DataPlaneStore, LocalObjectStore};
use clap::Parser;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(name = "crowdgpt-coord", about = "CrowdGPT v2 Control Plane Coordinator (Axum + SQLite WAL)")]
struct Cli {
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: String,
    #[arg(long)]
    public_url: Option<String>,
    #[arg(long, default_value = "./coord_state/coord.db")]
    db: PathBuf,
    #[arg(long, default_value = "./coord_state/store")]
    store_dir: PathBuf,
    #[arg(long, default_value = "tiny")]
    preset: String,
    #[arg(long, default_value_t = 30.0)]
    target_job_secs: f64,
    #[arg(long, default_value_t = 256)]
    tokens_per_step: u32,
    #[arg(long, default_value_t = 1)]
    micro_batch: u32,
    #[arg(long, default_value_t = 32)]
    seq_len: u32,
    #[arg(long, default_value_t = 2)]
    h_min: u32,
    #[arg(long, default_value_t = 16)]
    h_max: u32,
    /// Optional 64-hex Ed25519 signing seed (auto-generated if omitted).
    #[arg(long)]
    ed25519_seed_hex: Option<String>,
    /// Optional secret token protecting `/v2/internal/*` endpoints.
    #[arg(long)]
    internal_token: Option<String>,
    /// Optional versioned inner optimizer profile signed into every issued `JobTicket`
    /// (`adamw_v1`, `muon_ns5_fresh_v1`, `normuon_ns5_fresh_v1`, `normuon_8bit_ns5_fresh_v1`).
    #[arg(long)]
    optim_profile: Option<String>,
    /// Maximum cumulative `CGPT2` INT4 diff hops before forcing a clean full checkpoint refresh.
    #[arg(long, default_value_t = 8)]
    max_diff_hops: usize,
    /// Bootstrap step-0 checkpoint + synthetic training shard into local store if absent.
    #[arg(long)]
    bootstrap_dev: bool,
}

fn preset_spec(name: &str) -> Result<ModelSpec> {
    match name.to_ascii_lowercase().as_str() {
        "v17" => Ok(ModelSpec::crowd_v1_7()),
        "v18-gated" => Ok(ModelSpec::crowd_v1_8_gated()),
        "v18-258" => Ok(ModelSpec::crowd_v1_8_258(false)),
        "v18-gated-258" => Ok(ModelSpec::crowd_v1_8_258(true)),
        "v18-win512" => Ok(ModelSpec::crowd_v1_8_win512(false)),
        "v18-gated-win512" => Ok(ModelSpec::crowd_v1_8_win512(true)),
        "tiny" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-option-a" | "tiny-moe-option-a" => Ok(ModelSpec::tiny_v2_option_a_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "moe-100m" | "moe100m" => Ok(ModelSpec::moe_100m_smoke()),
        "moe-100m-option-a" => {
            let mut spec = ModelSpec::moe_100m_smoke();
            spec.name = "crowd-v2-moe-100m-option-a-smoke".into();
            if let Some(m) = spec.moe.as_mut() {
                m.anchor_freeze_policy = Some(cg_proto::AnchorFreezePolicy::FullAnchor);
                m.router_mode = cg_proto::MoeRouterMode::CosineSigmoid;
                m.init_mode = cg_proto::MoeInitMode::ZeroDown;
                m.target_sections = cg_proto::MoeTargetSections::CoreAndExit;
                m.per_loop_alpha = true;
                m.use_load_bias = true;
                m.max_gate_sum = Some(1.0);
            }
            Ok(spec)
        }
        "2b" => Ok(ModelSpec::dense_2b_v2_candidate()),
        "moe4b-option-a" => Ok(ModelSpec::moe_4b_a1b_option_a()),
        other => bail!("unknown preset '{other}'"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let spec = preset_spec(&cli.preset)?;
    let public_url = cli
        .public_url
        .clone()
        .unwrap_or_else(|| format!("http://{}", cli.listen));

    let signer = match &cli.ed25519_seed_hex {
        Some(h) => TicketSigner::from_hex(h)?,
        None => TicketSigner::generate(),
    };
    let signing_secret = signer.secret_hex().into_bytes();
    let local_store = LocalObjectStore::new(&cli.store_dir, &public_url, signing_secret)?;

    let ckpt_key = "checkpoints/step_0/model.safetensors".to_owned();
    let shard_key = "shards/train_0000.cgs1".to_owned();
    let mut ckpt_sha = None;

    if cli.bootstrap_dev {
        if !local_store.exists_sync(&ckpt_key) {
            let (core, engram) = init_deterministic(&spec, 42);
            let tmp = cli.store_dir.join("checkpoints/step_0");
            save_hf_checkpoint(&tmp, &spec, &core, engram.as_deref(), SaveDType::F32, true)?;
            let raw = std::fs::read(tmp.join("model.safetensors"))?;
            ckpt_sha = Some(hex::encode(Sha256::digest(&raw)));
            eprintln!("[coord] bootstrapped step-0 checkpoint ({} bytes)", raw.len());
        }
        if !local_store.exists_sync(&shard_key) {
            let shard = TokenShard::synthetic_structured(
                spec.vocab_size as u32,
                32_768,
                1001,
                "crowdgpt-v2-dev-train",
            )?;
            let raw = shard.encode_bytes()?;
            local_store.put_bytes_sync(&shard_key, &raw)?;
            eprintln!("[coord] bootstrapped synthetic training shard ({} bytes)", raw.len());
        }
    }

    let inner_optim_profile = match &cli.optim_profile {
        Some(raw) => Some(parse_cli_optim_profile(raw)?.id.to_owned()),
        None => None,
    };

    let cfg = CoordConfig {
        db_path: cli.db,
        model_spec: spec.clone(),
        scheduler: WallClockSchedulerConfig {
            target_job_secs: cli.target_job_secs,
            tokens_per_step: cli.tokens_per_step,
            h_min: cli.h_min,
            h_max: cli.h_max,
            staleness_half_life: 3.0,
            max_lag: 8,
            ref_tokens: u64::from(cli.tokens_per_step) * u64::from(cli.h_min.max(2)),
        },
        default_shard_key: shard_key,
        initial_checkpoint_key: ckpt_key,
        initial_checkpoint_sha256: ckpt_sha,
        default_micro_batch: cli.micro_batch,
        default_seq_len: cli.seq_len,
        lease_ttl_secs: 1800,
        max_diff_hops: cli.max_diff_hops.max(1),
        internal_token: cli.internal_token,
        inner_optim_profile: inner_optim_profile.clone(),
    };

    let pub_hex = signer.public_key_hex();
    let state = CoordState::open(cfg, signer, DataPlaneStore::Local(local_store))?;
    let app = build_router(state);
    let listener = TcpListener::bind(&cli.listen).await?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "service": "crowdgpt-coord",
            "listen": cli.listen,
            "public_url": public_url,
            "model": spec.name,
            "model_spec_sha256": spec.spec_sha256(),
            "coord_public_key_hex": pub_hex,
            "inner_optim_profile": inner_optim_profile,
        }))?
    );

    axum::serve(listener, app).await?;
    Ok(())
}
