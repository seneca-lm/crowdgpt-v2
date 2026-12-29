use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendChoice {
    Auto,
    Cuda(usize),
    Rocm(usize),
    Vulkan(usize),
    Metal,
    Cpu,
}

impl BackendChoice {
    /// Overrides the numeric device index for indexed GPU backends (`cuda`, `rocm`, `vulkan`).
    pub fn with_index(self, index: usize) -> Self {
        match self {
            Self::Cuda(_) => Self::Cuda(index),
            Self::Rocm(_) => Self::Rocm(index),
            Self::Vulkan(_) => Self::Vulkan(index),
            other => other,
        }
    }
}

impl FromStr for BackendChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "auto" {
            return Ok(Self::Auto);
        }
        if lower == "cpu" {
            return Ok(Self::Cpu);
        }
        if lower == "metal" {
            return Ok(Self::Metal);
        }
        if lower == "rocm" {
            return Ok(Self::Rocm(0));
        }
        if lower == "cuda" {
            return Ok(Self::Cuda(0));
        }
        if lower == "vulkan" || lower == "wgpu" {
            return Ok(Self::Vulkan(0));
        }
        if let Some(idx) = lower.strip_prefix("rocm:") {
            return idx
                .parse::<usize>()
                .map(Self::Rocm)
                .map_err(|_| format!("invalid rocm index: {s}"));
        }
        if let Some(idx) = lower.strip_prefix("cuda:") {
            return idx
                .parse::<usize>()
                .map(Self::Cuda)
                .map_err(|_| format!("invalid cuda index: {s}"));
        }
        if let Some(idx) = lower.strip_prefix("vulkan:") {
            return idx
                .parse::<usize>()
                .map(Self::Vulkan)
                .map_err(|_| format!("invalid vulkan index: {s}"));
        }
        Err(format!(
            "unsupported backend '{s}'; expected auto, rocm[:N], cuda[:N], vulkan[:N], metal, or cpu"
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionMode {
    Auto,
    Bf16,
    F16,
    F32,
}

impl PrecisionMode {
    pub fn bytes_per_element(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::Auto => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

impl FromStr for PrecisionMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => Err(format!(
                "unsupported precision '{other}'; expected auto, bf16, f16, or f32"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub backend: String,
    pub device_name: String,
    pub supports_bf16: bool,
    pub supports_f16: bool,
    pub active_precision: PrecisionMode,
    pub vram_budget_bytes: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_choice_parses_and_overrides_device_index() {
        assert_eq!("cuda:1".parse::<BackendChoice>().unwrap(), BackendChoice::Cuda(1));
        assert_eq!("rocm:2".parse::<BackendChoice>().unwrap(), BackendChoice::Rocm(2));
        assert_eq!("vulkan:1".parse::<BackendChoice>().unwrap(), BackendChoice::Vulkan(1));
        assert_eq!(BackendChoice::Cuda(0).with_index(1), BackendChoice::Cuda(1));
        assert_eq!(BackendChoice::Rocm(0).with_index(2), BackendChoice::Rocm(2));
        assert_eq!(BackendChoice::Vulkan(0).with_index(3), BackendChoice::Vulkan(3));
        assert_eq!(BackendChoice::Metal.with_index(1), BackendChoice::Metal);
        assert_eq!(BackendChoice::Cpu.with_index(1), BackendChoice::Cpu);
    }
}
