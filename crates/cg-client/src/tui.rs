//! Interactive `ratatui` Live Terminal UI for `crowdgpt-client`.
//!
//! Runs on a dedicated lightweight thread at 4 Hz so TUI rendering never blocks GPU compute,
//! cleanly restores raw terminal mode on exit, and supports `[p]` Pause/Resume and `[q]` Quit.

use crate::state::ClientControl;
use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Gauge, List, ListItem, Paragraph, Sparkline},
};
use std::io;
use std::sync::Arc;
use std::time::Duration;

/// Runs the blocking `ratatui` TUI event loop until `ctrl.is_stopped()` or user presses `q`/Ctrl-C.
pub fn run_tui_loop(ctrl: Arc<ClientControl>) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = tui_inner(&mut terminal, &ctrl);

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    res
}

fn tui_inner(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    ctrl: &Arc<ClientControl>,
) -> Result<()> {
    loop {
        let snap = ctrl.snapshot();

        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .margin(1)
                .constraints([
                    Constraint::Length(3), // Header
                    Constraint::Length(5), // Metrics row
                    Constraint::Length(3), // Progress gauge
                    Constraint::Length(6), // Loss sparkline
                    Constraint::Min(5),    // Event log
                    Constraint::Length(1), // Footer controls
                ])
                .split(f.area());

            let status_color = if snap.status.contains("Stop") {
                Color::Red
            } else if snap.status.contains("Pause") {
                Color::Yellow
            } else {
                Color::Green
            };

            let web_hint = snap
                .web_url
                .as_deref()
                .map(|u| format!(" | Web UI: {u}"))
                .unwrap_or_default();

            let header = Paragraph::new(Line::from(vec![
                Span::styled(
                    format!(" CrowdGPT v2 (v{}) ", snap.version),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!(
                    "| {} ({}, {:.1} GiB) | Status: ",
                    snap.device_name,
                    snap.precision.to_uppercase(),
                    snap.vram_budget_gb
                )),
                Span::styled(
                    snap.status.clone(),
                    Style::default()
                        .fg(status_color)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(web_hint, Style::default().fg(Color::DarkGray)),
            ]))
            .block(Block::default().borders(Borders::ALL).title("Volunteer Node"));
            f.render_widget(header, chunks[0]);

            let metric_cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Percentage(34),
                    Constraint::Percentage(33),
                    Constraint::Percentage(33),
                ])
                .split(chunks[1]);

            let left_metrics = Paragraph::new(vec![
                Line::from(format!(" Live Speed:  {:.1} tok/s", snap.live_tok_s)),
                Line::from(format!(" Calibrated:  {:.1} tok/s", snap.calibrated_tok_s)),
                Line::from(format!(
                    " Last Loss:   {}",
                    snap.last_loss
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_else(|| "-".into())
                )),
            ])
            .block(Block::default().borders(Borders::ALL).title("Compute"));
            f.render_widget(left_metrics, metric_cols[0]);

            let mid_metrics = Paragraph::new(vec![
                Line::from(format!(" Global Step: {}", snap.global_step)),
                Line::from(format!(" Tokens Sent: {}", snap.total_tokens_contributed)),
                Line::from(format!(
                    " Rounds Done: {} (Diffs: {})",
                    snap.total_rounds_completed, snap.diff_patch_rounds
                )),
            ])
            .block(Block::default().borders(Borders::ALL).title("Progress"));
            f.render_widget(mid_metrics, metric_cols[1]);

            let dl_mib = snap.total_downloaded_bytes as f64 / (1024.0 * 1024.0);
            let ul_mib = snap.total_uploaded_bytes as f64 / (1024.0 * 1024.0);
            let pause_txt = match &snap.paused_activity_reason {
                Some(r) => format!("PAUSED ({r})"),
                None if snap.gaming_pause_enabled => "Armed (Idle)".into(),
                None => "Disabled".into(),
            };
            let right_metrics = Paragraph::new(vec![
                Line::from(format!(" CGPT2 UL:    {ul_mib:.2} MiB")),
                Line::from(format!(" Weight DL:   {dl_mib:.2} MiB")),
                Line::from(format!(" Game Pause:  {pause_txt}")),
            ])
            .block(Block::default().borders(Borders::ALL).title("Network & Guard"));
            f.render_widget(right_metrics, metric_cols[2]);

            let ratio = if snap.local_steps_total > 0 {
                (f64::from(snap.local_step) / f64::from(snap.local_steps_total)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let target_txt = if snap.target_rounds > 0 {
                format!("/{}", snap.target_rounds)
            } else {
                " (continuous)".into()
            };
            let gauge = Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(format!(
                    "Round {}{target_txt} — Local Step {}/{}",
                    snap.current_round, snap.local_step, snap.local_steps_total
                )))
                .gauge_style(Style::default().fg(Color::Cyan))
                .ratio(ratio);
            f.render_widget(gauge, chunks[2]);

            // Convert loss history into u64 bars scaled 0..100 for ratatui Sparkline
            let spark_data: Vec<u64> = if snap.loss_history.is_empty() {
                vec![0]
            } else {
                let min_l = snap
                    .loss_history
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let max_l = snap
                    .loss_history
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let span = (max_l - min_l).max(1e-4);
                snap.loss_history
                    .iter()
                    .map(|&v| (((v - min_l) / span) * 100.0).round() as u64)
                    .collect()
            };
            let spark = Sparkline::default()
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Live Loss Sparkline"),
                )
                .data(&spark_data)
                .style(Style::default().fg(Color::LightCyan));
            f.render_widget(spark, chunks[3]);

            let items: Vec<ListItem> = snap
                .event_log
                .iter()
                .rev()
                .take(chunks[4].height.saturating_sub(2) as usize)
                .rev()
                .map(|l| ListItem::new(l.as_str()))
                .collect();
            let log_list =
                List::new(items).block(Block::default().borders(Borders::ALL).title("Event Log"));
            f.render_widget(log_list, chunks[4]);

            let footer = Paragraph::new(
                " [p] Pause / Resume   |   [q] / [Ctrl-C] Graceful Stop   |   CGPT2 INT4+Zstd",
            )
            .style(Style::default().fg(Color::DarkGray));
            f.render_widget(footer, chunks[5]);
        })?;

        if ctrl.is_stopped() {
            break;
        }

        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Char('Q') => {
                        ctrl.request_stop();
                        break;
                    }
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        ctrl.request_stop();
                        break;
                    }
                    KeyCode::Char('p') | KeyCode::Char('P') => {
                        ctrl.toggle_manual_pause();
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}
