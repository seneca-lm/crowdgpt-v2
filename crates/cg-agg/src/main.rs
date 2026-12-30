use anyhow::{Result, bail};
use cg_agg::AggRunner;
use cg_data::TokenShard;
use cg_engine::{BackendChoice, PrecisionMode};
use cg_model_burn::SaveDType;
use cg_proto::{ClusterStatusResponse, ModelSpec, MoeMode, TicketVerifier};
use cg_storage::{DataPlaneStore, LocalObjectStore};
use cg_verify::VerifyConfig;
use clap::Parser;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "crowdgpt-agg", about = "CrowdGPT v2 GPU Verifier & Outer-Nesterov Aggregator")]
struct Cli {
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    coord: String,
    #[arg(long, default_value = "./coord_state/store")]
    store_dir: PathBuf,
    #[arg(long, default_value = "tiny")]
    preset: String,
    #[arg(long, default_value = "auto")]
    device: BackendChoice,
    #[arg(long, default_value = "auto")]
    dtype: PrecisionMode,
    #[arg(long, default_value_t = 12.0)]
    vram_limit_gb: f64,
    #[arg(long, default_value_t = 1)]
    canary_batch: usize,
    #[arg(long, default_value_t = 32)]
    canary_seq_len: usize,
    #[arg(long)]
    canary_shard: Option<PathBuf>,
    #[arg(long)]
    internal_token: Option<String>,
    #[arg(long, default_value_t = 1000)]
    poll_ms: u64,
    #[arg(long)]
    once: bool,
    #[arg(long)]
    force_spot_audit: bool,
    /// Inner optimizer family used by volunteers for Layer-3 Spot-Audit parity (`adamw|muon|normuon`).
    #[arg(long, default_value = "adamw")]
    optim: String,
}

fn preset_spec(name: &str) -> Result<ModelSpec> {
    match name.to_ascii_lowercase().as_str() {
        "v17" => Ok(ModelSpec::crowd_v1_7()),
        "v18-gated" => Ok(ModelSpec::crowd_v1_8_gated()),
        "v18-258" => Ok(ModelSpec::crowd_v1_8_core_258()),
        "v18-gated-258" => Ok(ModelSpec::crowd_v1_8_gated_core_258()),
        "v18-win512" => Ok(ModelSpec::crowd_v1_8_window_512_global()),
        "v18-gated-win512" => Ok(ModelSpec::crowd_v1_8_gated_window_512_global()),
        "tiny" => Ok(ModelSpec::tiny_v1_7_oracle()),
        "tiny-option-a" => Ok(ModelSpec::tiny_v2_option_a_oracle()),
        "tiny-moe-delta" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::FrozenAnchorDelta)),
        "tiny-moe-sparse" => Ok(ModelSpec::tiny_v2_moe_oracle(MoeMode::TopKSparse)),
        "moe-100m" => Ok(ModelSpec::moe_100m_smoke()),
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
        other => bail!("unknown preset '{other}'"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let spec = preset_spec(&cli.preset)?;
    let http = reqwest::Client::new();
    let status: ClusterStatusResponse = http
        .get(format!("{}/v2/status", cli.coord.trim_end_matches('/')))
        .send()
        .await?
        .json()
        .await?;

    let verifier = TicketVerifier::from_public_hex(&status.coord_public_key_hex)?;
    let store = DataPlaneStore::Local(LocalObjectStore::new(
        &cli.store_dir,
        &cli.coord,
        b"agg-local-direct",
    )?);

    let canary_shard = match &cli.canary_shard {
        Some(p) => TokenShard::load(p)?,
        None => TokenShard::synthetic_structured(
            spec.vocab_size as u32,
            4096,
            9999,
            "secret-holdout-canary",
        )?,
    };

    let mut verify_cfg = VerifyConfig::default();
    verify_cfg.scheduler = status.scheduler;
    verify_cfg.force_spot_audit = cli.force_spot_audit;
    let init_key = format!("checkpoints/step_{}/model.safetensors", status.global_step);

    let mut runner = AggRunner::init(
        cli.coord.clone(),
        cli.internal_token.clone(),
        spec,
        verifier,
        store,
        &init_key,
        status.global_step,
        verify_cfg,
        SaveDType::F32,
        cli.device,
        cli.dtype,
        (cli.vram_limit_gb * 1024.0 * 1024.0 * 1024.0) as u64,
        &canary_shard,
        cli.canary_batch,
        cli.canary_seq_len,
        2,
    )
    .await?;
    let opt_mode = match cli.optim.to_ascii_lowercase().as_str() {
        "adamw" => cg_engine::HostOptimMode::AdamW,
        "muon" => cg_engine::HostOptimMode::Muon,
        "normuon" => cg_engine::HostOptimMode::NorMuon,
        other => bail!("unknown --optim '{other}'; expected adamw, muon, or normuon"),
    };
    if opt_mode != cg_engine::HostOptimMode::AdamW {
        runner.set_optimizer_mode(opt_mode, None, None);
    }

    loop {
        let tick = runner.process_pending_once().await?;
        if tick.processed > 0 || cli.once {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "processed": tick.processed,
                    "accepted": tick.accepted,
                    "rejected": tick.rejected,
                    "global_step": tick.new_global_step,
                    "heldout_loss": tick.heldout_loss,
                    "heldout_ppl": tick.heldout_ppl,
                    "verdicts": tick.verdicts,
                }))?
            );
        }
        if cli.once {
            break;
        }
        tokio::time::sleep(Duration::from_millis(cli.poll_ms)).await;
    }
    Ok(())
}
