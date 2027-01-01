//! Linux ROCm tuning for the dense Crowd-v1.7 training shape. Fail closed on shared cards.
use cg_engine::{EngineCapabilities, PrecisionMode, VramBudgetPlan};
use cg_proto::ModelSpec;

const GIB: u64 = 1 << 30;
// Peak board usage with the full cache was ~29 GiB at B=2, T=4096.
const MIN_BYTES: u64 = 31 * GIB;
const MANUAL_SETTINGS: [&str; 5] = [
    "CG_CACHE_BLOCKS",
    "CG_CE_CHUNK",
    "CG_ACT_COMPRESS",
    "CG_GPU_OPTIM",
    "CG_MICRO_BATCH",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Cache,
    Ffn,
    Ffn1024,
}

impl Profile {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Cache => "cache",
            Self::Ffn => "ffn",
            Self::Ffn1024 => "ffn1024",
        }
    }

    fn select(
        spec: &ModelSpec,
        caps: &EngineCapabilities,
        budget: &VramBudgetPlan,
        mode: &str,
        free_bytes: impl FnOnce(usize) -> Option<u64>,
    ) -> Option<Self> {
        let profile = match mode {
            "cache" => Self::Cache,
            "ffn" => Self::Ffn,
            "auto" | "ffn1024" => Self::Ffn1024,
            _ => return None,
        };
        let index = caps.backend.strip_prefix("burn-rocm:")?.parse().ok()?;
        if !caps
            .device_name
            .split_whitespace()
            .any(|s| s.eq_ignore_ascii_case("R9700"))
            || caps.active_precision != PrecisionMode::Bf16
            || budget.compute_precision != PrecisionMode::Bf16
            || !budget.fits_budget
            || budget.vram_limit_bytes < MIN_BYTES
            || budget.micro_batch != 2
            || budget.seq_len != 4096
            || budget.ce_chunk_tokens != 2048
            || budget.stream_grads_to_host
            || budget.offload_optimizer_to_host
            || *spec != ModelSpec::crowd_v1_7()
            || free_bytes(index)? < MIN_BYTES
        {
            return None;
        }
        Some(profile)
    }

    pub(crate) fn detect(
        spec: &ModelSpec,
        caps: &EngineCapabilities,
        budget: &VramBudgetPlan,
    ) -> Option<Self> {
        let mode = profile_mode(|key| std::env::var_os(key))?;
        Self::select(spec, caps, budget, mode.trim(), free_vram)
    }
}

fn profile_mode(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<String> {
    // Explicit low-level settings take precedence, even if they match a default.
    if MANUAL_SETTINGS.iter().any(|key| get(key).is_some()) {
        return None;
    }
    get("CG_R9700_PROFILE")
        .unwrap_or_else(|| "auto".into())
        .into_string()
        .ok()
}

// HIP indices may have been remapped by ROCR_VISIBLE_DEVICES. Query the PCI address for
// this exact logical device. Never assume that index N corresponds to DRM card N.
#[cfg(all(target_os = "linux", feature = "rocm"))]
fn free_vram(index: usize) -> Option<u64> {
    use std::ffi::{CStr, c_char, c_int};
    type GetBusId = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    let mut buffer = [0 as c_char; 64];
    // SAFETY: the library stays loaded during the call. HIP fills at most buffer.len()
    // bytes in the supplied writable array. Check status and termination before use.
    unsafe {
        let lib = [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so",
        ]
        .iter()
        .find_map(|name| libloading::Library::new(name).ok())?;
        let bus_id = lib.get::<GetBusId>(b"hipDeviceGetPCIBusId\0").ok()?;
        if bus_id(
            buffer.as_mut_ptr(),
            buffer.len() as c_int,
            index.try_into().ok()?,
        ) != 0
        {
            return None;
        }
    }
    let bytes = buffer.map(|ch| ch as u8);
    let pci = CStr::from_bytes_until_nul(&bytes)
        .ok()?
        .to_str()
        .ok()?
        .to_ascii_lowercase();
    if pci.len() != 12
        || !pci
            .bytes()
            .all(|c| c.is_ascii_hexdigit() || c == b':' || c == b'.')
    {
        return None;
    }
    let dir = std::path::Path::new("/sys/bus/pci/devices").join(pci);
    let read = |file: &str| {
        std::fs::read_to_string(dir.join(file))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    };
    read("mem_info_vram_total")?.checked_sub(read("mem_info_vram_used")?)
}

#[cfg(not(all(target_os = "linux", feature = "rocm")))]
fn free_vram(_: usize) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use cg_engine::VramBudgetPlanner;

    #[test]
    fn manual_controls_always_win() {
        assert_eq!(profile_mode(|_| None).as_deref(), Some("auto"));
        assert_eq!(
            profile_mode(|k| (k == "CG_R9700_PROFILE").then(|| "off".into())).as_deref(),
            Some("off")
        );
        for setting in MANUAL_SETTINGS {
            assert_eq!(
                profile_mode(|k| match k {
                    "CG_R9700_PROFILE" => Some("ffn1024".into()),
                    key if key == setting => Some("1".into()),
                    _ => None,
                }),
                None
            );
        }
    }

    #[test]
    fn profile_is_limited_to_idle_r9700_and_the_live_shape() {
        let spec = ModelSpec::crowd_v1_7();
        let caps = EngineCapabilities {
            backend: "burn-rocm:1".into(),
            device_name: "AMD Radeon AI PRO R9700".into(),
            supports_bf16: true,
            supports_f16: true,
            active_precision: PrecisionMode::Bf16,
            vram_budget_bytes: None,
        };
        let plan = VramBudgetPlanner::plan(&spec, 32 * GIB, PrecisionMode::Bf16, 2, 4096);
        fn select(
            s: &ModelSpec,
            c: &EngineCapabilities,
            b: &VramBudgetPlan,
            mode: &str,
            free: Option<u64>,
        ) -> Option<Profile> {
            Profile::select(s, c, b, mode, |i| {
                assert_eq!(i, 1);
                free
            })
        }
        for (mode, expected) in [
            ("off", None),
            ("unknown", None),
            ("cache", Some(Profile::Cache)),
            ("ffn", Some(Profile::Ffn)),
            ("ffn1024", Some(Profile::Ffn1024)),
            ("auto", Some(Profile::Ffn1024)),
        ] {
            assert_eq!(select(&spec, &caps, &plan, mode, Some(MIN_BYTES)), expected);
        }
        for free in [None, Some(MIN_BYTES - 1)] {
            assert_eq!(select(&spec, &caps, &plan, "auto", free), None);
        }
        fn reject(s: &ModelSpec, c: &EngineCapabilities, b: &VramBudgetPlan) {
            assert_eq!(select(s, c, b, "auto", Some(32 * GIB)), None);
        }
        reject(&ModelSpec::tiny_v1_7_oracle(), &caps, &plan);
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                fits_budget: false,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &EngineCapabilities {
                backend: "burn-cuda:1".into(),
                ..caps.clone()
            },
            &plan,
        );
        reject(
            &spec,
            &EngineCapabilities {
                device_name: "R9700X".into(),
                ..caps.clone()
            },
            &plan,
        );
        reject(
            &spec,
            &EngineCapabilities {
                active_precision: PrecisionMode::F32,
                ..caps.clone()
            },
            &plan,
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                vram_limit_bytes: MIN_BYTES - 1,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                micro_batch: 1,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                seq_len: 2048,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                stream_grads_to_host: true,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                offload_optimizer_to_host: true,
                ..plan.clone()
            },
        );
        reject(
            &spec,
            &caps,
            &VramBudgetPlan {
                ce_chunk_tokens: 1024,
                ..plan.clone()
            },
        );
    }
}
