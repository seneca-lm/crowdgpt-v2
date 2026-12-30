//! Signed, versioned inner-optimizer profile registry shared across `cg-coord`, `cg-client`,
//! `cg-verify`, and `cg-agg`.
//!
//! Every profile ID maps to a closed, immutable local optimizer recipe (family, hyperparameters,
//! NS5 step count, per-round state reset policy, and precision class) so volunteers and verifiers
//! always execute strictly comparable inner updates under Layer-3 Spot-Audit. Unknown profile IDs
//! fail closed on BOTH `cg-client` (before downloads/training) and `cg-agg` (before scoring).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Canonical legacy profile ID used whenever an older `JobTicket` omits `inner_optim_profile`.
pub const DEFAULT_LEGACY_OPTIM_PROFILE_ID: &str = "adamw_v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InnerOptimFamily {
    AdamW,
    Muon,
    NorMuon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InnerOptimPrecisionClass {
    /// FP32 master & FP32 moments (Host or GPU FP32).
    Fp32State,
    /// Consumer-GPU zero-duplication BF16 + low-16-bit residual master + blockwise 8-bit moments.
    Bf16Residual8Bit,
}

/// Complete, immutable inner optimizer recipe bound by a versioned `inner_optim_profile` ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InnerOptimProfileSpec {
    pub id: &'static str,
    pub family: InnerOptimFamily,
    pub precision_class: InnerOptimPrecisionClass,
    pub lr: f32,
    pub engram_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub muon_lr: f32,
    pub muon_momentum: f32,
    pub muon_ns_steps: usize,
    pub muon_norm_beta2: f32,
    pub muon_weight_decay: f32,
    pub reset_moments_per_round: bool,
}

pub const PROFILE_ADAMW_V1: InnerOptimProfileSpec = InnerOptimProfileSpec {
    id: "adamw_v1",
    family: InnerOptimFamily::AdamW,
    precision_class: InnerOptimPrecisionClass::Fp32State,
    lr: 4e-4,
    engram_lr: 4e-3,
    beta1: 0.9,
    beta2: 0.95,
    eps: 1e-8,
    weight_decay: 0.1,
    grad_clip_norm: 1.0,
    muon_lr: 3.0e-3,
    muon_momentum: 0.95,
    muon_ns_steps: 5,
    muon_norm_beta2: 0.95,
    muon_weight_decay: 0.02,
    reset_moments_per_round: true,
};

pub const PROFILE_MUON_NS5_FRESH_V1: InnerOptimProfileSpec = InnerOptimProfileSpec {
    id: "muon_ns5_fresh_v1",
    family: InnerOptimFamily::Muon,
    precision_class: InnerOptimPrecisionClass::Fp32State,
    ..PROFILE_ADAMW_V1
};

pub const PROFILE_NORMUON_NS5_FRESH_V1: InnerOptimProfileSpec = InnerOptimProfileSpec {
    id: "normuon_ns5_fresh_v1",
    family: InnerOptimFamily::NorMuon,
    precision_class: InnerOptimPrecisionClass::Fp32State,
    ..PROFILE_ADAMW_V1
};

pub const PROFILE_NORMUON_8BIT_NS5_FRESH_V1: InnerOptimProfileSpec = InnerOptimProfileSpec {
    id: "normuon_8bit_ns5_fresh_v1",
    family: InnerOptimFamily::NorMuon,
    precision_class: InnerOptimPrecisionClass::Bf16Residual8Bit,
    ..PROFILE_ADAMW_V1
};

/// Closed list of all supported versioned inner-optimizer profile IDs.
pub const ALL_INNER_OPTIM_PROFILE_IDS: &[&str] = &[
    PROFILE_ADAMW_V1.id,
    PROFILE_MUON_NS5_FRESH_V1.id,
    PROFILE_NORMUON_NS5_FRESH_V1.id,
    PROFILE_NORMUON_8BIT_NS5_FRESH_V1.id,
];

/// Strictly resolves an explicit versioned profile ID against the closed registry (fail-closed).
pub fn resolve_inner_optim_profile(id: &str) -> Result<InnerOptimProfileSpec> {
    match id {
        "adamw_v1" => Ok(PROFILE_ADAMW_V1),
        "muon_ns5_fresh_v1" => Ok(PROFILE_MUON_NS5_FRESH_V1),
        "normuon_ns5_fresh_v1" => Ok(PROFILE_NORMUON_NS5_FRESH_V1),
        "normuon_8bit_ns5_fresh_v1" => Ok(PROFILE_NORMUON_8BIT_NS5_FRESH_V1),
        other => bail!(
            "unknown inner_optim_profile '{other}'; supported profiles: {}",
            ALL_INNER_OPTIM_PROFILE_IDS.join(", ")
        ),
    }
}

/// Resolves an optional `JobTicket.inner_optim_profile` field.
/// `None` preserves exact backward compatibility with legacy tickets (`adamw_v1`);
/// `Some(id)` enforces strict exact-match lookup in the closed registry (fail-closed).
pub fn resolve_ticket_optim_profile(raw: Option<&str>) -> Result<InnerOptimProfileSpec> {
    match raw {
        None => Ok(PROFILE_ADAMW_V1),
        Some(id) => resolve_inner_optim_profile(id),
    }
}

/// Parses a CLI shorthand (`adamw`, `muon`, `normuon`, `normuon-8bit`) OR canonical versioned ID
/// into its canonical versioned profile spec.
pub fn parse_cli_optim_profile(raw: &str) -> Result<InnerOptimProfileSpec> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "adamw" | "adamw_v1" => Ok(PROFILE_ADAMW_V1),
        "muon" | "muon_ns5_fresh_v1" => Ok(PROFILE_MUON_NS5_FRESH_V1),
        "normuon" | "normuon_ns5_fresh_v1" => Ok(PROFILE_NORMUON_NS5_FRESH_V1),
        "normuon-8bit" | "normuon_8bit" | "normuon_8bit_ns5_fresh_v1" => {
            Ok(PROFILE_NORMUON_8BIT_NS5_FRESH_V1)
        }
        other => resolve_inner_optim_profile(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_optim_profile_registry_resolves_known_and_rejects_unknown() {
        assert_eq!(resolve_ticket_optim_profile(None).unwrap().id, "adamw_v1");
        assert_eq!(
            resolve_ticket_optim_profile(Some("adamw_v1")).unwrap().family,
            InnerOptimFamily::AdamW
        );
        assert_eq!(
            resolve_ticket_optim_profile(Some("muon_ns5_fresh_v1"))
                .unwrap()
                .family,
            InnerOptimFamily::Muon
        );
        assert_eq!(
            resolve_ticket_optim_profile(Some("normuon_ns5_fresh_v1"))
                .unwrap()
                .family,
            InnerOptimFamily::NorMuon
        );
        let p8 = resolve_ticket_optim_profile(Some("normuon_8bit_ns5_fresh_v1")).unwrap();
        assert_eq!(p8.family, InnerOptimFamily::NorMuon);
        assert_eq!(p8.precision_class, InnerOptimPrecisionClass::Bf16Residual8Bit);

        // Fail-closed on unknown, typo, or unversioned wire IDs!
        assert!(resolve_ticket_optim_profile(Some("")).is_err());
        assert!(resolve_ticket_optim_profile(Some("normuon")).is_err());
        assert!(resolve_ticket_optim_profile(Some("normuon_ns5_fresh_v2")).is_err());
        assert!(resolve_ticket_optim_profile(Some("sgd_v1")).is_err());
    }
}
