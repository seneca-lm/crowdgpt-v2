//! Embedded Zero-Dependency Local Web Dashboard (`127.0.0.1:7860`) compiled straight into the
//! single `crowdgpt-client` binary via `include_str!("dashboard.html")`.

use crate::state::{ClientControl, ClientTelemetrySnapshot};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::State,
    response::Html,
    routing::{get, post},
};
use std::sync::Arc;
use tokio::net::TcpListener;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

async fn handle_index() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn handle_state(State(ctrl): State<Arc<ClientControl>>) -> Json<ClientTelemetrySnapshot> {
    Json(ctrl.snapshot())
}

async fn handle_pause(State(ctrl): State<Arc<ClientControl>>) -> Json<serde_json::Value> {
    ctrl.set_manual_pause(true);
    Json(serde_json::json!({ "ok": true, "paused": true }))
}

async fn handle_resume(State(ctrl): State<Arc<ClientControl>>) -> Json<serde_json::Value> {
    ctrl.set_manual_pause(false);
    Json(serde_json::json!({ "ok": true, "paused": false }))
}

async fn handle_stop(State(ctrl): State<Arc<ClientControl>>) -> Json<serde_json::Value> {
    ctrl.request_stop();
    Json(serde_json::json!({ "ok": true, "stopping": true }))
}

pub fn build_web_router(ctrl: Arc<ClientControl>) -> Router {
    Router::new()
        .route("/", get(handle_index))
        .route("/api/state", get(handle_state))
        .route("/api/pause", post(handle_pause))
        .route("/api/resume", post(handle_resume))
        .route("/api/stop", post(handle_stop))
        .with_state(ctrl)
}

/// Spawns the local embedded Web-UI server on `bind_addr` (e.g. `127.0.0.1:7860` or `127.0.0.1:0`).
pub async fn spawn_web_dashboard(
    bind_addr: &str,
    ctrl: Arc<ClientControl>,
) -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("bind local Web-UI listener '{bind_addr}'"))?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}");
    let app = build_web_router(ctrl);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok((url, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_web_dashboard_serves_html_state_and_pause_controls() {
        let ctrl = ClientControl::new(
            "vol-ui-test".into(),
            "http://127.0.0.1:8080".into(),
            None,
            "tiny".into(),
            "burn-cpu".into(),
            "CPU".into(),
            "f32".into(),
            8.0,
            500.0,
            5,
            true,
        );
        let (url, handle) = spawn_web_dashboard("127.0.0.1:0", ctrl.clone()).await.unwrap();
        let http = reqwest::Client::new();

        // 1. HTML dashboard serves cleanly
        let html = http.get(&url).send().await.unwrap().text().await.unwrap();
        assert!(html.contains("CrowdGPT v2"));

        // 2. Pause via HTTP POST updates ClientControl immediately
        let pause_res = http.post(format!("{url}/api/pause")).send().await.unwrap();
        assert!(pause_res.status().is_success());
        assert!(ctrl.is_manual_paused());

        let snap: ClientTelemetrySnapshot = http
            .get(format!("{url}/api/state"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(snap.paused_manual);
        assert_eq!(snap.status, "Paused (Manual)");

        // 3. Resume via HTTP POST clears pause
        let _ = http.post(format!("{url}/api/resume")).send().await.unwrap();
        assert!(!ctrl.is_manual_paused());

        handle.abort();
    }
}
