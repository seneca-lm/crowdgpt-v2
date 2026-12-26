//! Shared Equal-Wall-Clock Scheduling, Staleness Damping & Reputation Ramp math for Semi-Async DiLoCo v2.

use serde::{Deserialize, Serialize};

/// Configuration for Equal-Wall-Clock budget assignment across heterogeneous GPUs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WallClockSchedulerConfig {
    /// Target wall-clock job duration per volunteer (default 600s = 10 min; dev can use 5-30s).
    pub target_job_secs: f64,
    /// Fixed effective tokens per local optimizer step (same across all volunteers!).
    pub tokens_per_step: u32,
    /// Minimum local inner steps H_min.
    pub h_min: u32,
    /// Maximum local inner steps H_max.
    pub h_max: u32,
    /// Staleness half-life in global steps (`H_half` in `[2.0, 4.0]`).
    pub staleness_half_life: f64,
    /// Hard staleness cutoff `s_max`: deltas older than `max_lag` global steps are rejected.
    pub max_lag: u64,
    /// Reference tokens for normalized contribution weighting.
    pub ref_tokens: u64,
}

impl Default for WallClockSchedulerConfig {
    fn default() -> Self {
        Self {
            target_job_secs: 600.0,
            tokens_per_step: 65_536,
            h_min: 4,
            h_max: 128,
            staleness_half_life: 3.0,
            max_lag: 8,
            ref_tokens: 65_536 * 16,
        }
    }
}

/// Computes calibrated local step count `H_i` so slow (8 GB) and fast (32 GB) GPUs complete in
/// roughly equal wall-clock time, collapsing asynchronous lag from 15-30 down to 0-2 steps.
pub fn compute_calibrated_local_steps(tok_s: f64, cfg: &WallClockSchedulerConfig) -> u32 {
    if !tok_s.is_finite() || tok_s <= 0.0 || cfg.tokens_per_step == 0 {
        return cfg.h_min.max(1);
    }
    let target_tokens = tok_s * cfg.target_job_secs.max(1.0);
    let raw_h = (target_tokens / f64::from(cfg.tokens_per_step)).round() as i64;
    raw_h.clamp(i64::from(cfg.h_min.max(1)), i64::from(cfg.h_max.max(cfg.h_min.max(1)))) as u32
}

/// Semi-Async DiLoCo v2 effective aggregation weight:
/// `w_i = trust_weight * (tokens_i / tokens_ref) * 2^(-lag / H_half)`
pub fn compute_staleness_weight(
    trust_score: f64,
    tokens: u64,
    lag: u64,
    cfg: &WallClockSchedulerConfig,
) -> f64 {
    if lag > cfg.max_lag || tokens == 0 || trust_score <= 0.0 {
        return 0.0;
    }
    let trust = trust_score.clamp(0.05, 1.0);
    let token_ratio = (tokens as f64) / (cfg.ref_tokens.max(1) as f64);
    let half_life = cfg.staleness_half_life.max(0.5);
    let decay = 2.0_f64.powf(-(lag as f64) / half_life);
    trust * token_ratio * decay
}

/// Spot-audit probability based on volunteer trust score (25% for brand-new volunteers, ramping
/// down smoothly to 3% for proven contributors so >95% of community FLOPs go to real training).
pub fn spot_audit_probability(trust_score: f64, accepted_rounds: u64) -> f64 {
    if accepted_rounds < 3 {
        return 0.25;
    }
    let t = trust_score.clamp(0.0, 1.0);
    (0.25 - 0.22 * t).clamp(0.03, 0.25)
}

/// Updates volunteer trust score after an accepted or rejected round.
pub fn update_trust_score(current: f64, accepted: bool, severe_attack: bool) -> f64 {
    if accepted {
        (current + 0.12 * (1.0 - current)).clamp(0.05, 1.0)
    } else if severe_attack {
        (current * 0.25).clamp(0.0, 1.0)
    } else {
        (current * 0.70).clamp(0.05, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_wall_clock_balances_slow_and_fast_gpus() {
        let cfg = WallClockSchedulerConfig {
            target_job_secs: 600.0,
            tokens_per_step: 65_536,
            h_min: 4,
            h_max: 128,
            staleness_half_life: 3.0,
            max_lag: 8,
            ref_tokens: 65_536 * 16,
        };
        let slow_h = compute_calibrated_local_steps(600.0, &cfg); // ~360k tok -> 5-6 steps
        let fast_h = compute_calibrated_local_steps(4500.0, &cfg); // ~2.7M tok -> 41 steps
        assert!(slow_h >= 4 && slow_h <= 8, "slow_h={slow_h}");
        assert!(fast_h >= 38 && fast_h <= 45, "fast_h={fast_h}");
        // Wall clock ratio stays ~1.0x despite 7.5x GPU speed gap!
        let slow_secs = (f64::from(slow_h) * 65_536.0) / 600.0;
        let fast_secs = (f64::from(fast_h) * 65_536.0) / 4500.0;
        assert!((slow_secs - fast_secs).abs() < 100.0);
    }

    #[test]
    fn staleness_damping_and_hard_cutoff() {
        let cfg = WallClockSchedulerConfig::default();
        let w0 = compute_staleness_weight(1.0, cfg.ref_tokens, 0, &cfg);
        let w3 = compute_staleness_weight(1.0, cfg.ref_tokens, 3, &cfg);
        let w_stale = compute_staleness_weight(1.0, cfg.ref_tokens, 9, &cfg);
        assert!((w0 - 1.0).abs() < 1e-9);
        assert!((w3 - 0.5).abs() < 1e-9);
        assert_eq!(w_stale, 0.0);
    }
}
