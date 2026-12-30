pub mod budget;
pub mod device;
pub mod engine_trait;
pub mod optim;
pub mod scaler;

pub use budget::{VramBudgetPlan, VramBudgetPlanner};
pub use device::{BackendChoice, EngineCapabilities, PrecisionMode};
pub use engine_trait::{ComputeEngine, MicroStepReport, OptimizerStepReport, PreviewCard};
pub use optim::{
    HostAdamW, HostAdamWConfig, HostOptimMode, NS5_MIN_NORM_SQ, PackedGradDType,
    zeropower_via_newtonschulz5_f32,
};
pub use scaler::{GradScaler, GradScalerConfig};
