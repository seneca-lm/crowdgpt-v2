//! Cross-Platform Activity & Gaming Auto-Pause Detector (Linux / Windows / macOS).
//!
//! Automatically pauses volunteer GPU training whenever a game, creative GPU app (Blender,
//! DaVinci Resolve, OBS, Premiere), or user-specified process is detected running, then resumes
//! cleanly as soon as the app exits. Zero unsafe FFI or external system libraries required.

use serde::{Deserialize, Serialize};

pub const DEFAULT_GAMING_PROCESS_WATCHLIST: &[&str] = &[
    // Popular games & Linux/Proton/Steam runtime wrappers
    "gamescope",
    "steam_app_",
    "wine64-preloader",
    "cs2",
    "dota2",
    "cyberpunk2077",
    "eldenring",
    "valorant",
    "fortniteclient",
    "bg3",
    "bg3_dx11",
    "witcher3",
    "gta5",
    "rdr2",
    "starfield",
    "helldivers2",
    "apex_legends",
    "r5apex",
    "overwatch",
    "league of legends",
    "minecraft",
    "wow",
    "destiny2",
    "cod.exe",
    "bf2042",
    "hogwartslegacy",
    // Heavy GPU creative / streaming apps
    "obs64",
    "obs-studio",
    "blender",
    "davinci resolve",
    "resolve.exe",
    "premiere pro",
    "afterfx",
    "unreal_editor",
    "unrealeditor",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityPauseConfig {
    pub enabled: bool,
    pub watchlist: Vec<String>,
}

impl Default for ActivityPauseConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            watchlist: DEFAULT_GAMING_PROCESS_WATCHLIST
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }
}

impl ActivityPauseConfig {
    pub fn with_extra_processes(mut self, extra: &[String]) -> Self {
        for p in extra {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                self.watchlist.push(trimmed.to_ascii_lowercase());
            }
        }
        self
    }
}

/// Pure testable matcher: returns the first matched watched process name, if any.
pub fn match_watchlist(running_procs: &[String], watchlist: &[String]) -> Option<String> {
    for proc_name in running_procs {
        let lower = proc_name.to_ascii_lowercase();
        // Never self-trigger on our own CrowdGPT binaries
        if lower.contains("crowdgpt") || lower.contains("cg-client") || lower.contains("cg-stress") {
            continue;
        }
        for pat in watchlist {
            let pat_l = pat.to_ascii_lowercase();
            if !pat_l.is_empty() && lower.contains(&pat_l) {
                return Some(format!("active process '{proc_name}' (matched '{pat}')"));
            }
        }
    }
    None
}

/// Enumerates running process names on Linux (`/proc` zero-fork scan), Windows (`tasklist`),
/// or macOS (`ps`).
pub fn list_running_processes() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        let mut procs = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let Some(s) = fname.to_str() else { continue };
                if !s.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let comm_path = entry.path().join("comm");
                if let Ok(comm) = std::fs::read_to_string(comm_path) {
                    let c = comm.trim();
                    if !c.is_empty() {
                        procs.push(c.to_owned());
                    }
                }
            }
        }
        procs
    }

    #[cfg(target_os = "windows")]
    {
        let mut procs = Vec::new();
        if let Ok(out) = std::process::Command::new("tasklist")
            .args(["/FO", "CSV", "/NH"])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(first) = line.split(',').next() {
                    let name = first.trim().trim_matches('"');
                    if !name.is_empty() {
                        procs.push(name.to_owned());
                    }
                }
            }
        }
        procs
    }

    #[cfg(target_os = "macos")]
    {
        let mut procs = Vec::new();
        if let Ok(out) = std::process::Command::new("ps")
            .args(["-A", "-o", "comm="])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let name = line.trim().rsplit('/').next().unwrap_or("").trim();
                if !name.is_empty() {
                    procs.push(name.to_owned());
                }
            }
        }
        procs
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        Vec::new()
    }
}

/// Checks whether volunteer training should currently pause due to gaming or heavy GPU apps.
pub fn detect_activity_pause(cfg: &ActivityPauseConfig) -> Option<String> {
    if !cfg.enabled {
        return None;
    }
    let procs = list_running_processes();
    match_watchlist(&procs, &cfg.watchlist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchlist_detects_games_and_ignores_crowdgpt_self() {
        let cfg = ActivityPauseConfig::default();
        let idle = vec![
            "systemd".into(),
            "crowdgpt-client".into(),
            "firefox".into(),
            "sshd".into(),
        ];
        assert!(match_watchlist(&idle, &cfg.watchlist).is_none());

        let gaming = vec!["systemd".into(), "Cyberpunk2077.exe".into(), "crowdgpt-client".into()];
        let hit = match_watchlist(&gaming, &cfg.watchlist).expect("should pause for Cyberpunk2077");
        assert!(hit.contains("Cyberpunk2077"));

        let creative = vec!["blender".into()];
        assert!(match_watchlist(&creative, &cfg.watchlist).is_some());
    }
}
