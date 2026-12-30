use crate::device::PrecisionMode;
use serde::{Deserialize, Serialize};

/// Configuration for dynamic FP16 gradient loss scaling (prevents FP16 underflow/overflow).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GradScalerConfig {
    pub enabled: bool,
    pub init_scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: u64,
    pub min_scale: f32,
    pub max_scale: f32,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            init_scale: 1024.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            min_scale: 1.0,
            max_scale: 65536.0,
        }
    }
}

impl GradScalerConfig {
    /// Auto-enables dynamic loss scaling for `PrecisionMode::F16`, and disables it
    /// (pass-through `scale = 1.0`) for `BF16` and `F32`.
    pub fn for_precision(precision: PrecisionMode) -> Self {
        let mut cfg = Self::default();
        cfg.enabled = matches!(precision, PrecisionMode::F16);
        cfg
    }
}

/// Dynamic FP16 GradScaler: multiplies backward loss gradients by `scale` to keep FP16
/// Tensor-Core backward GEMMs above subnormal floor, unscales in FP32 before AdamW, and
/// skips optimizer updates with exponential backoff whenever NaN/Inf gradients occur.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradScaler {
    pub config: GradScalerConfig,
    scale: f32,
    growth_tracker: u64,
    pub skipped_steps: u64,
    pub applied_steps: u64,
    /// Optional deterministic one-shot overflow trigger (1-based optimizer step call index),
    /// used strictly by verification tests to prove exact single-skip rewind parity (`idea_017`).
    #[serde(skip)]
    test_force_overflow_at_call: Option<u64>,
    #[serde(skip)]
    test_call_counter: u64,
}

impl GradScaler {
    pub fn new(config: GradScalerConfig) -> Self {
        let init = if config.enabled {
            config.init_scale.clamp(config.min_scale, config.max_scale)
        } else {
            1.0
        };
        Self {
            config,
            scale: init,
            growth_tracker: 0,
            skipped_steps: 0,
            applied_steps: 0,
            test_force_overflow_at_call: None,
            test_call_counter: 0,
        }
    }

    /// Arms a deterministic single transient overflow on the given 1-based `optimizer_step` call
    /// (for rewind & parity acceptance tests; never armed in production).
    #[doc(hidden)]
    pub fn arm_test_overflow_once_at_call(&mut self, call_1based: u64) {
        self.test_force_overflow_at_call = Some(call_1based);
        self.test_call_counter = 0;
    }

    /// Advances the internal call counter and returns `true` iff a one-shot test overflow is armed
    /// for this exact call (clears itself immediately after firing once).
    #[doc(hidden)]
    pub fn take_forced_test_overflow(&mut self) -> bool {
        if let Some(target) = self.test_force_overflow_at_call {
            self.test_call_counter += 1;
            if self.test_call_counter == target {
                self.test_force_overflow_at_call = None;
                return true;
            }
        }
        false
    }

    pub fn for_precision(precision: PrecisionMode) -> Self {
        Self::new(GradScalerConfig::for_precision(precision))
    }

    pub fn disabled() -> Self {
        Self::new(GradScalerConfig {
            enabled: false,
            ..Default::default()
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Current active loss scale (`1.0` when disabled).
    #[inline]
    pub fn scale(&self) -> f32 {
        if self.config.enabled {
            self.scale
        } else {
            1.0
        }
    }

    /// Updates scaler state after checking accumulated gradients for non-finite values.
    /// Returns the new active loss scale.
    pub fn update(&mut self, found_inf: bool) -> f32 {
        if !self.config.enabled {
            if found_inf {
                self.skipped_steps += 1;
            } else {
                self.applied_steps += 1;
            }
            return 1.0;
        }

        if found_inf {
            self.scale = (self.scale * self.config.backoff_factor).max(self.config.min_scale);
            self.growth_tracker = 0;
            self.skipped_steps += 1;
        } else {
            self.applied_steps += 1;
            self.growth_tracker += 1;
            if self.growth_tracker >= self.config.growth_interval.max(1) {
                self.scale = (self.scale * self.config.growth_factor).min(self.config.max_scale);
                self.growth_tracker = 0;
            }
        }
        self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_scaler_backoff_and_growth() {
        let mut s = GradScaler::new(GradScalerConfig {
            enabled: true,
            init_scale: 1024.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 3,
            min_scale: 1.0,
            max_scale: 4096.0,
        });
        assert_eq!(s.scale(), 1024.0);

        // Two clean steps -> no growth yet
        assert_eq!(s.update(false), 1024.0);
        assert_eq!(s.update(false), 1024.0);
        // Third clean step -> doubles to 2048
        assert_eq!(s.update(false), 2048.0);
        assert_eq!(s.applied_steps, 3);
        assert_eq!(s.skipped_steps, 0);

        // Overflow -> immediate backoff to 1024 and reset tracker
        assert_eq!(s.update(true), 1024.0);
        assert_eq!(s.skipped_steps, 1);

        // Clean steps grow up to max_scale clamp
        for _ in 0..9 {
            s.update(false);
        }
        assert_eq!(s.scale(), 4096.0);
    }

    #[test]
    fn bf16_and_f32_scaler_is_passthrough() {
        let mut bf = GradScaler::for_precision(PrecisionMode::Bf16);
        assert!(!bf.is_enabled());
        assert_eq!(bf.scale(), 1.0);
        assert_eq!(bf.update(true), 1.0);
        assert_eq!(bf.skipped_steps, 1);

        let f32s = GradScaler::for_precision(PrecisionMode::F32);
        assert!(!f32s.is_enabled());
        assert_eq!(f32s.scale(), 1.0);
    }
}
