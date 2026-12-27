//! Shared thread-safe telemetry & runtime control state connecting the training worker,
//! `ratatui` TUI, embedded local Web dashboard, and Activity/Gaming Pause monitor.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_HISTORY: usize = 120;
const MAX_LOGS: usize = 60;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientTelemetrySnapshot {
    pub version: String,
    pub volunteer_id: String,
    pub coord_url: String,
    pub web_url: Option<String>,
    pub preset: String,
    pub backend: String,
    pub device_name: String,
    pub precision: String,
    pub vram_budget_gb: f64,
    pub status: String,
    pub paused_manual: bool,
    pub paused_activity_reason: Option<String>,
    pub gaming_pause_enabled: bool,
    pub global_step: u64,
    pub current_round: usize,
    pub target_rounds: usize,
    pub local_step: u32,
    pub local_steps_total: u32,
    pub calibrated_tok_s: f64,
    pub live_tok_s: f64,
    pub last_loss: Option<f64>,
    pub total_tokens_contributed: u64,
    pub total_rounds_completed: u64,
    pub diff_patch_rounds: u64,
    pub total_downloaded_bytes: u64,
    pub total_uploaded_bytes: u64,
    pub uptime_secs: u64,
    pub loss_history: Vec<f64>,
    pub tok_s_history: Vec<f64>,
    pub event_log: Vec<String>,
}

#[derive(Debug)]
pub struct ClientControl {
    pub started_at_unix: u64,
    pub stop_requested: AtomicBool,
    pub manual_pause: AtomicBool,
    inner: Mutex<InnerState>,
}

#[derive(Debug)]
struct InnerState {
    volunteer_id: String,
    coord_url: String,
    web_url: Option<String>,
    preset: String,
    backend: String,
    device_name: String,
    precision: String,
    vram_budget_gb: f64,
    status: String,
    paused_activity_reason: Option<String>,
    gaming_pause_enabled: bool,
    global_step: u64,
    current_round: usize,
    target_rounds: usize,
    local_step: u32,
    local_steps_total: u32,
    calibrated_tok_s: f64,
    live_tok_s: f64,
    last_loss: Option<f64>,
    total_tokens_contributed: u64,
    total_rounds_completed: u64,
    diff_patch_rounds: u64,
    total_downloaded_bytes: u64,
    total_uploaded_bytes: u64,
    loss_history: VecDeque<f64>,
    tok_s_history: VecDeque<f64>,
    event_log: VecDeque<String>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn time_tag() -> String {
    let s = unix_secs() % 86_400;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let sec = s % 60;
    format!("{h:02}:{m:02}:{sec:02}Z")
}

impl ClientControl {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        volunteer_id: String,
        coord_url: String,
        web_url: Option<String>,
        preset: String,
        backend: String,
        device_name: String,
        precision: String,
        vram_budget_gb: f64,
        calibrated_tok_s: f64,
        target_rounds: usize,
        gaming_pause_enabled: bool,
    ) -> Arc<Self> {
        let now = unix_secs();
        let mut logs = VecDeque::with_capacity(MAX_LOGS);
        logs.push_back(format!(
            "[{}] CrowdGPT v2 Client {} started on {} ({})",
            time_tag(),
            env!("CARGO_PKG_VERSION"),
            device_name,
            precision
        ));
        Arc::new(Self {
            started_at_unix: now,
            stop_requested: AtomicBool::new(false),
            manual_pause: AtomicBool::new(false),
            inner: Mutex::new(InnerState {
                volunteer_id,
                coord_url,
                web_url,
                preset,
                backend,
                device_name,
                precision,
                vram_budget_gb,
                status: "Initializing".into(),
                paused_activity_reason: None,
                gaming_pause_enabled,
                global_step: 0,
                current_round: 0,
                target_rounds,
                local_step: 0,
                local_steps_total: 0,
                calibrated_tok_s,
                live_tok_s: 0.0,
                last_loss: None,
                total_tokens_contributed: 0,
                total_rounds_completed: 0,
                diff_patch_rounds: 0,
                total_downloaded_bytes: 0,
                total_uploaded_bytes: 0,
                loss_history: VecDeque::with_capacity(MAX_HISTORY),
                tok_s_history: VecDeque::with_capacity(MAX_HISTORY),
                event_log: logs,
            }),
        })
    }

    pub fn is_stopped(&self) -> bool {
        self.stop_requested.load(Ordering::Relaxed)
    }

    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Relaxed);
        self.push_log("Graceful stop requested");
    }

    pub fn is_manual_paused(&self) -> bool {
        self.manual_pause.load(Ordering::Relaxed)
    }

    pub fn set_manual_pause(&self, paused: bool) {
        let prev = self.manual_pause.swap(paused, Ordering::Relaxed);
        if prev != paused {
            self.push_log(if paused {
                "Training manually paused"
            } else {
                "Training manually resumed"
            });
        }
    }

    pub fn toggle_manual_pause(&self) -> bool {
        let next = !self.is_manual_paused();
        self.set_manual_pause(next);
        next
    }

    pub fn set_activity_pause(&self, reason: Option<String>) {
        let mut g = self.inner.lock().unwrap();
        if g.paused_activity_reason != reason {
            let msg = match &reason {
                Some(r) => format!("Activity/Gaming pause engaged: {r}"),
                None => "Activity/Gaming pause cleared; resuming training".into(),
            };
            if g.event_log.len() >= MAX_LOGS {
                g.event_log.pop_front();
            }
            g.event_log.push_back(format!("[{}] {msg}", time_tag()));
            g.paused_activity_reason = reason;
        }
    }

    pub fn is_any_paused(&self) -> bool {
        self.is_manual_paused() || self.inner.lock().unwrap().paused_activity_reason.is_some()
    }

    pub fn set_status(&self, status: impl Into<String>) {
        self.inner.lock().unwrap().status = status.into();
    }

    pub fn push_log(&self, msg: impl AsRef<str>) {
        let mut g = self.inner.lock().unwrap();
        if g.event_log.len() >= MAX_LOGS {
            g.event_log.pop_front();
        }
        g.event_log
            .push_back(format!("[{}] {}", time_tag(), msg.as_ref()));
    }

    pub fn begin_round(&self, round_num: usize, base_step: u64, local_steps: u32) {
        let mut g = self.inner.lock().unwrap();
        g.current_round = round_num;
        g.global_step = base_step;
        g.local_step = 0;
        g.local_steps_total = local_steps;
        g.status = "Training".into();
    }

    pub fn record_local_step(&self, local_step: u32, loss: f64, tok_s: f64) {
        let mut g = self.inner.lock().unwrap();
        g.local_step = local_step;
        g.live_tok_s = tok_s;
        g.last_loss = Some(loss);
        if g.loss_history.len() >= MAX_HISTORY {
            g.loss_history.pop_front();
        }
        g.loss_history.push_back(loss);
        if g.tok_s_history.len() >= MAX_HISTORY {
            g.tok_s_history.pop_front();
        }
        g.tok_s_history.push_back(tok_s);
    }

    pub fn record_round_complete(
        &self,
        tokens: u64,
        used_diff: bool,
        dl_bytes: usize,
        ul_bytes: usize,
        mean_loss: f32,
        tok_s: f64,
    ) {
        let mut g = self.inner.lock().unwrap();
        g.total_rounds_completed += 1;
        g.total_tokens_contributed += tokens;
        if used_diff {
            g.diff_patch_rounds += 1;
        }
        g.total_downloaded_bytes += dl_bytes as u64;
        g.total_uploaded_bytes += ul_bytes as u64;
        g.live_tok_s = tok_s;
        g.calibrated_tok_s = 0.7 * g.calibrated_tok_s + 0.3 * tok_s.max(1.0);
        g.last_loss = Some(f64::from(mean_loss));
    }

    pub fn snapshot(&self) -> ClientTelemetrySnapshot {
        let g = self.inner.lock().unwrap();
        let paused_manual = self.is_manual_paused();
        let eff_status = if self.is_stopped() {
            "Stopped".into()
        } else if paused_manual {
            "Paused (Manual)".into()
        } else if g.paused_activity_reason.is_some() {
            "Paused (Gaming/Activity)".into()
        } else {
            g.status.clone()
        };
        ClientTelemetrySnapshot {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            volunteer_id: g.volunteer_id.clone(),
            coord_url: g.coord_url.clone(),
            web_url: g.web_url.clone(),
            preset: g.preset.clone(),
            backend: g.backend.clone(),
            device_name: g.device_name.clone(),
            precision: g.precision.clone(),
            vram_budget_gb: g.vram_budget_gb,
            status: eff_status,
            paused_manual,
            paused_activity_reason: g.paused_activity_reason.clone(),
            gaming_pause_enabled: g.gaming_pause_enabled,
            global_step: g.global_step,
            current_round: g.current_round,
            target_rounds: g.target_rounds,
            local_step: g.local_step,
            local_steps_total: g.local_steps_total,
            calibrated_tok_s: (g.calibrated_tok_s * 10.0).round() / 10.0,
            live_tok_s: (g.live_tok_s * 10.0).round() / 10.0,
            last_loss: g.last_loss.map(|v| (v * 10_000.0).round() / 10_000.0),
            total_tokens_contributed: g.total_tokens_contributed,
            total_rounds_completed: g.total_rounds_completed,
            diff_patch_rounds: g.diff_patch_rounds,
            total_downloaded_bytes: g.total_downloaded_bytes,
            total_uploaded_bytes: g.total_uploaded_bytes,
            uptime_secs: unix_secs().saturating_sub(self.started_at_unix),
            loss_history: g.loss_history.iter().copied().collect(),
            tok_s_history: g.tok_s_history.iter().copied().collect(),
            event_log: g.event_log.iter().cloned().collect(),
        }
    }
}
