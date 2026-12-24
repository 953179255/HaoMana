//! HaoMana OpenAI-compatible server (Rust port of `scripts/api_server.py`).
//!
//! Contract is identical to the Python server; the three acceptance scripts
//! (`smoke_api.py`, `test_session.py`, `test_crash_recovery.py`) only speak
//! HTTP, so they run unchanged against this binary.

mod backend;
mod telemetry;
mod tools;
mod translate;

use axum::{
    body::Bytes,
    extract::{Query, State},
    http::{HeaderValue, Method, StatusCode, Uri},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use backend::{Backend, EngineLaunch, OneShotBackend, WorkerBackend};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::Sender;
use tokio_stream::wrappers::ReceiverStream;

const DEFAULT_EXE: &str = "../aila/Aila/build-dbg/Aila.exe";
const DEFAULT_MODEL: &str = "models/Qwen4-35B-A3B-BNB-NF4";
/// Default completion budget when the client omits `max_tokens`. Agent tool
/// calls (shell scripts, file edits) easily exceed 512 tokens.
const DEFAULT_MAX_TOKENS: u64 = 4096;

/// Settings persisted by the console (`/api/config`) next to the server
/// binary as `haomana-ui.json`; read at startup and on `/api/reload`.
struct Settings {
    ctx: u32,
    mtp: bool,
    vram_mb: u32,
    model: String,
    folder: String,
    model_name: String,
    host: String,
    port: u16,
    api_key: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            ctx: 0,
            mtp: false,
            vram_mb: 6500,
            model: String::new(),
            folder: String::new(),
            model_name: String::new(),
            host: String::new(),
            port: 0,
            api_key: String::new(),
        }
    }
}

fn settings_path() -> PathBuf {
    if let Ok(p) = std::env::var("HAOMANA_UI_CONFIG") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("haomana-ui.json")))
        .unwrap_or_else(|| PathBuf::from("haomana-ui.json"))
}

fn load_settings() -> Settings {
    let mut st = Settings::default();
    if let Ok(text) = std::fs::read_to_string(settings_path()) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(x) = v.get("ctx").and_then(Value::as_u64) { st.ctx = x as u32; }
            if let Some(x) = v.get("mtp").and_then(Value::as_bool) { st.mtp = x; }
            if let Some(x) = v.get("vram_mb").and_then(Value::as_u64) { st.vram_mb = x as u32; }
            if let Some(x) = v.get("model").and_then(Value::as_str) { st.model = x.to_string(); }
            if let Some(x) = v.get("folder").and_then(Value::as_str) { st.folder = x.to_string(); }
            if let Some(x) = v.get("model_name").and_then(Value::as_str) { st.model_name = x.to_string(); }
            if let Some(x) = v.get("host").and_then(Value::as_str) { st.host = x.to_string(); }
            if let Some(x) = v.get("port").and_then(Value::as_u64) { st.port = x as u16; }
            if let Some(x) = v.get("api_key").and_then(Value::as_str) { st.api_key = x.to_string(); }
        }
    }
    st
}

fn save_settings(st: &Settings) -> Result<(), String> {
    let v = json!({
        "ctx": st.ctx,
        "mtp": st.mtp,
        "vram_mb": st.vram_mb,
        "model": st.model,
        "folder": st.folder,
        "model_name": st.model_name,
        "host": st.host,
        "port": st.port,
        "api_key": st.api_key,
    });
    std::fs::write(settings_path(), serde_json::to_string_pretty(&v).unwrap_or_default())
        .map_err(|e| format!("write settings: {e}"))
}

/// What the resident engine is actually running right now.
#[derive(Clone)]
struct Runtime {
    model_name: String,
    model_path: PathBuf,
    ctx: u32,
    mtp: bool,
    vram_mb: u32,
}

struct App {
    backend: Arc<dyn Backend>,
    runtime: std::sync::Mutex<Runtime>,
    host: String,
    port: u16,
    timeout_s: f64,
    gpu_lock: tokio::sync::Mutex<()>,
    preload: bool,
    last_error: std::sync::Mutex<Option<String>>,
    web_dir: PathBuf,
}

impl App {
    fn rt(&self) -> Runtime {
        self.runtime.lock().unwrap().clone()
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_rid() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("chatcmpl-{:016x}{:08x}", t, (n as u32).wrapping_mul(2654435761))
}

fn truthy_json(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn err_json(code: StatusCode, message: &str, kind: &str) -> Response {
    (
        code,
        Json(json!({"error": {"message": message, "type": kind}})),
    )
        .into_response()
}

async fn health(State(app): State<Arc<App>>) -> Response {
    let rt = app.rt();
    Json(json!({
        "status": "ok",
        "backend": app.backend.name(),
        "model": rt.model_name,
        "model_path": rt.model_path.to_string_lossy(),
        "model_resident": app.backend.is_ready(),
        "engine_restarts": app.backend.restarts(),
        "ctx": rt.ctx,
        "mtp": rt.mtp,
    }))
    .into_response()
}

async fn models(State(app): State<Arc<App>>) -> Response {
    let rt = app.rt();
    Json(json!({
        "object": "list",
        "data": [{"id": rt.model_name, "object": "model", "owned_by": "haomana"}],
    }))
    .into_response()
}

/// Launch parameters for the engine worker derived from saved settings.
fn launch_from_settings(app: &App, st: &Settings) -> (Runtime, EngineLaunch) {
    let rt = app.rt();
    let model = if st.model.is_empty() {
        rt.model_path.clone()
    } else {
        PathBuf::from(&st.model)
    };
    let ctx = if st.ctx == 0 { rt.ctx } else { st.ctx };
    let vram_mb = if st.vram_mb == 0 { rt.vram_mb } else { st.vram_mb };
    let model_name = if !st.model_name.is_empty() {
        st.model_name.clone()
    } else if model == rt.model_path {
        rt.model_name.clone()
    } else {
        // derive from file/folder name when switching models
        model
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| rt.model_name.clone())
    };
    let env_extra = vec![
        ("HAOMANA_VRAM_BUDGET_MB".to_string(), vram_mb.to_string()),
        ("HAOMANA_MTP".to_string(), if st.mtp { "1".to_string() } else { "0".to_string() }),
        ("HAOMANA_STATS".to_string(), "1".to_string()),
    ];
    let launch = EngineLaunch {
        model: model.clone(),
        ctx,
        mtp: st.mtp,
        env_extra,
    };
    (
        Runtime {
            model_name,
            model_path: model,
            ctx,
            mtp: st.mtp,
            vram_mb,
        },
        launch,
    )
}

fn read_models_in_folder(folder: &str) -> Value {
    let dir = PathBuf::from(folder);
    // Collect *.gguf in the chosen folder only (no recursion).
    struct Gguf {
        name: String,
        path: PathBuf,
        size: u64,
    }
    let mut files: Vec<Gguf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let path = e.path();
            let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let low = name.to_lowercase();
            if !low.ends_with(".gguf") || low.contains("mmproj") {
                continue;
            }
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            files.push(Gguf { name, path, size });
        }
    }
    let find = |needle: &str| -> Option<&Gguf> {
        files.iter().find(|f| f.name.to_lowercase().contains(needle))
    };
    let ple_shard = find("00002-of"); // PLE shard paired with a trunk
    let mtp_dir = dir.join("mtp-rt");
    let has_mtp = mtp_dir.is_dir()
        && std::fs::read_dir(&mtp_dir).map(|mut r| r.next().is_some()).unwrap_or(false);

    // Trunk candidates: not split shards (no "-of-").
    let mut trunks: Vec<&Gguf> = files
        .iter()
        .filter(|f| !f.name.to_lowercase().contains("-of-"))
        .collect();
    trunks.sort_by(|a, b| b.size.cmp(&a.size));
    let mut models: Vec<Value> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for t in trunks {
        // The trunk pairs with the PLE shard (00002-of) and mtp-rt.
        let ple = ple_shard;
        let total = t.size + ple.map(|p| p.size).unwrap_or(0);
        if seen.insert(t.name.clone()) {
            models.push(json!({
                "file": t.path.to_string_lossy(),
                "name": t.name,
                "size_bytes": total,
                "trunk": true,
                "ple": ple.is_some(),
                "mtp": has_mtp,
            }));
        }
    }
    // Split model: 00001-of-00002 + 00002-of-00002 form another model entry.
    if let Some(first) = find("00001-of") {
        let total = first.size + ple_shard.map(|p| p.size).unwrap_or(0);
        if seen.insert(first.name.clone()) {
            models.push(json!({
                "file": first.path.to_string_lossy(),
                "name": first.name,
                "size_bytes": total,
                "trunk": true,
                "ple": ple_shard.is_some(),
                "mtp": has_mtp,
            }));
        }
    }
    json!({
        "folder": folder,
        "models": models,
        "mtp_dir": has_mtp,
    })
}

async fn api_telemetry(State(app): State<Arc<App>>) -> Response {
    let host = telemetry::host_sample();
    let engine_tel = app.backend.telemetry();
    let pid = app.backend.engine_pid();
    let st = load_settings();
    let rt = app.rt();
    // 0.0.0.0 is a bind address, not something a client can connect to: show
    // 127.0.0.1 for local use and the real LAN IP for other devices.
    let local_host = match app.host.as_str() {
        "0.0.0.0" | "::" | "" => "127.0.0.1".to_string(),
        other => other.to_string(),
    };
    let base = format!("http://{}:{}", local_host, app.port);
    let lan_ips = telemetry::lan_ips();
    let lan_ip = lan_ips.first().cloned().unwrap_or_default();
    let lan_base = if lan_ip.is_empty() { String::new() } else { format!("http://{}:{}", lan_ip, app.port) };
    let lan_open = app.host == "0.0.0.0" || app.host == "::" || app.host == lan_ip;
    Json(json!({
        "ts_ms": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0),
        "server": {
            "host": app.host,
            "listen_host": app.host,
            "port": app.port,
            "base_url": format!("{base}/v1"),
            "health_url": format!("{base}/health"),
            "lan_ip": lan_ip,
            "lan_ips": lan_ips,
            "lan_open": lan_open,
            "lan_base_url": if lan_open && !lan_base.is_empty() { format!("{lan_base}/v1") } else { String::new() },
            "lan_health_url": if lan_open && !lan_base.is_empty() { format!("{lan_base}/health") } else { String::new() },
            "model": rt.model_name,
            "model_path": rt.model_path.to_string_lossy(),
            "ctx": rt.ctx,
            "mtp": rt.mtp,
            "vram_mb": rt.vram_mb,
            "timeout_s": app.timeout_s,
            "backend": app.backend.name(),
            "ready": app.backend.is_ready(),
            "restarts": app.backend.restarts(),
            "engine_pid": pid,
            "preload": app.preload,
            "last_error": *app.last_error.lock().unwrap(),
            "settings_path": settings_path().to_string_lossy(),
            "api_key_set": !st.api_key.is_empty(),
            "folder": st.folder,
        },
        "engine": engine_tel.get("engine").cloned().unwrap_or(Value::Null),
        "active": engine_tel.get("active").cloned().unwrap_or(Value::Null),
        "recent": engine_tel.get("recent").cloned().unwrap_or(json!([])),
        "stats": engine_tel.get("stats").cloned().unwrap_or(Value::Null),
        "logs": engine_tel.get("logs").cloned().unwrap_or(json!([])),
        "host": host,
    }))
    .into_response()
}

async fn api_config_get(State(app): State<Arc<App>>) -> Response {
    let st = load_settings();
    let rt = app.rt();
    Json(json!({
        "ctx": if st.ctx == 0 { rt.ctx } else { st.ctx },
        "mtp": st.mtp,
        "vram_mb": if st.vram_mb == 0 { rt.vram_mb } else { st.vram_mb },
        "model": if st.model.is_empty() { rt.model_path.to_string_lossy().to_string() } else { st.model.clone() },
        "folder": if st.folder.is_empty() {
            rt.model_path.parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default()
        } else { st.folder.clone() },
        "model_name": if st.model_name.is_empty() { rt.model_name.clone() } else { st.model_name.clone() },
        "host": app.host,
        "port": app.port,
        "api_key": st.api_key,
    }))
    .into_response()
}

async fn api_config_post(State(_app): State<Arc<App>>, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, &format!("bad json: {e}"), "invalid_request"),
    };
    let mut st = load_settings();
    if let Some(x) = v.get("ctx").and_then(Value::as_u64) {
        st.ctx = ((x.clamp(2048, 131072) as u32) / 1024) * 1024;
    }
    if let Some(x) = v.get("mtp").and_then(Value::as_bool) { st.mtp = x; }
    if let Some(x) = v.get("vram_mb").and_then(Value::as_u64) { st.vram_mb = x.clamp(3500, 9000) as u32; }
    if let Some(x) = v.get("model").and_then(Value::as_str) { st.model = x.to_string(); }
    if let Some(x) = v.get("folder").and_then(Value::as_str) { st.folder = x.to_string(); }
    if let Some(x) = v.get("model_name").and_then(Value::as_str) { st.model_name = x.to_string(); }
    if let Some(x) = v.get("api_key").and_then(Value::as_str) { st.api_key = x.to_string(); }
    if let Err(e) = save_settings(&st) {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "settings_error");
    }
    Json(json!({"ok": true, "saved": true, "note": "已保存，等待重新加载后生效"})).into_response()
}

async fn api_reload(State(app): State<Arc<App>>, body: Bytes) -> Response {
    // Optional inline overrides: {ctx, mtp, vram_mb, model}
    if !body.is_empty() {
        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
            let mut st = load_settings();
            if let Some(x) = v.get("ctx").and_then(Value::as_u64) { st.ctx = ((x.clamp(2048, 131072) as u32) / 1024) * 1024; }
            if let Some(x) = v.get("mtp").and_then(Value::as_bool) { st.mtp = x; }
            if let Some(x) = v.get("vram_mb").and_then(Value::as_u64) { st.vram_mb = x.clamp(3500, 9000) as u32; }
            if let Some(x) = v.get("model").and_then(Value::as_str) { st.model = x.to_string(); }
            if let Some(x) = v.get("model_name").and_then(Value::as_str) {
                if !x.trim().is_empty() { st.model_name = x.trim().to_string(); }
            }
            let _ = save_settings(&st);
        }
    }
    let st = load_settings();
    let (rt, launch) = launch_from_settings(&app, &st);
    let _guard = app.gpu_lock.lock().await;
    *app.last_error.lock().unwrap() = None;
    let backend = app.backend.clone();
    let res = tokio::task::spawn_blocking(move || backend.reload(launch))
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
    match res {
        Ok(()) => {
            *app.runtime.lock().unwrap() = rt.clone();
            // persist resolved model path/name so the next reload keeps it
            let mut st2 = load_settings();
            if st2.model.is_empty() { st2.model = rt.model_path.to_string_lossy().to_string(); }
            if st2.model_name.is_empty() { st2.model_name = rt.model_name.clone(); }
            let _ = save_settings(&st2);
            Json(json!({"ok": true, "reloading": true, "model": rt.model_name, "ctx": rt.ctx, "mtp": rt.mtp})).into_response()
        }
        Err(e) => {
            *app.last_error.lock().unwrap() = Some(e.clone());
            err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "reload_error")
        }
    }
}

async fn api_unload(State(app): State<Arc<App>>) -> Response {
    let _guard = app.gpu_lock.lock().await;
    let backend = app.backend.clone();
    let res = tokio::task::spawn_blocking(move || backend.unload())
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
    match res {
        Ok(()) => Json(json!({"ok": true, "unloaded": true})).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "unload_error"),
    }
}

async fn api_models(State(_app): State<Arc<App>>, Query(q): Query<std::collections::HashMap<String, String>>) -> Response {
    let Some(folder) = q.get("folder").cloned() else {
        return err_json(StatusCode::BAD_REQUEST, "missing ?folder=", "invalid_request");
    };
    let path = PathBuf::from(&folder);
    if !path.is_dir() {
        return err_json(StatusCode::BAD_REQUEST, &format!("not a folder: {folder}"), "invalid_request");
    }
    // Only read the chosen folder; no recursive scan.
    Json(read_models_in_folder(&folder)).into_response()
}

async fn static_index(State(app): State<Arc<App>>) -> Response {
    serve_web(&app.web_dir, "index.html")
}

async fn static_or_404(State(app): State<Arc<App>>, method: Method, uri: Uri) -> Response {
    if method == Method::GET {
        let path = uri.path();
        if !path.starts_with("/api/") && !path.starts_with("/v1/") && path != "/health" {
            let name = path.trim_start_matches('/');
            if matches!(name, "app.js" | "app.css" | "index.html") {
                return serve_web(&app.web_dir, name);
            }
        }
    }
    fallback(method, uri).await
}

const WEB_INDEX: &str = include_str!("../web/index.html");
const WEB_APP_JS: &str = include_str!("../web/app.js");
const WEB_APP_CSS: &str = include_str!("../web/app.css");

fn serve_web(_dir: &std::path::Path, name: &str) -> Response {
    let (bytes, ct): (&str, &'static str) = match name {
        "index.html" => (WEB_INDEX, "text/html; charset=utf-8"),
        "app.js" => (WEB_APP_JS, "application/javascript; charset=utf-8"),
        "app.css" => (WEB_APP_CSS, "text/css; charset=utf-8"),
        _ => {
            return err_json(StatusCode::NOT_FOUND, &format!("no such asset: {name}"), "not_found");
        }
    };
    ([(axum::http::header::CONTENT_TYPE, HeaderValue::from_static(ct))], bytes).into_response()
}

async fn preflight() -> Response {
    (
        StatusCode::NO_CONTENT,
        [
            ("access-control-allow-origin", "*"),
            ("access-control-allow-headers", "content-type, authorization"),
            ("access-control-allow-methods", "POST, GET, OPTIONS"),
            ("content-length", "0"),
        ],
    )
        .into_response()
}

async fn fallback(method: Method, uri: Uri) -> Response {
    if method == Method::OPTIONS {
        return preflight().await;
    }
    let path = uri.path();
    err_json(
        StatusCode::NOT_FOUND,
        &format!("no route {path}"),
        "not_found",
    )
}

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let parsed: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, &format!("bad json: {e}"), "invalid_request"),
        }
    };

    let rid = new_rid();
    let want_stream = parsed.get("stream").map(truthy_json).unwrap_or(false);

    if !want_stream {
        let req = match translate::to_engine_request(&parsed, DEFAULT_MAX_TOKENS) {
            Ok(r) => r,
            Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "engine_error"),
        };
        let tools_on = translate::tools_enabled(&parsed);
        let _guard = app.gpu_lock.lock().await;
        let backend = app.backend.clone();
        let timeout = Duration::from_secs_f64(app.timeout_s);
        let model_name = app.rt().model_name;
        let res = tokio::task::spawn_blocking(move || {
            collect_completion(backend, req, timeout, model_name, rid, tools_on)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        return match res {
            Ok(v) => Json(v).into_response(),
            Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "engine_error"),
        };
    }

    // SSE. No Content-Length: the connection delimits the body.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(128);
    let app2 = app.clone();
    let rid2 = rid.clone();
    let timeout = Duration::from_secs_f64(app.timeout_s);
    tokio::spawn(async move {
        let _guard = app2.gpu_lock.lock().await;
        let backend = app2.backend.clone();
        let model_name = app2.rt().model_name;
        let task = tokio::task::spawn_blocking(move || {
            stream_worker(backend, parsed, rid2, model_name, timeout, tx);
        });
        let _ = task.await;
    });
    let stream = ReceiverStream::new(rx);
    let mut resp = Sse::new(stream).into_response();
    let h = resp.headers_mut();
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    h.insert("access-control-allow-origin", HeaderValue::from_static("*"));
    resp
}

fn collect_completion(
    backend: Arc<dyn Backend>,
    req: Value,
    timeout: Duration,
    model_name: String,
    rid: String,
    tools_on: bool,
) -> Result<Value, String> {
    let rx = backend.stream(req);
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut finish = "stop".to_string();
    let mut chunks: u64 = 0;
    loop {
        match rx.recv_timeout(timeout) {
            Ok(ev) => match ev.get("type").and_then(Value::as_str).unwrap_or("") {
                "content_delta" => {
                    text.push_str(ev.get("text").and_then(Value::as_str).unwrap_or(""));
                    chunks += 1;
                }
                "reasoning_delta" => {
                    reasoning.push_str(ev.get("text").and_then(Value::as_str).unwrap_or(""));
                }
                "final" => {
                    finish = ev
                        .get("finish_reason")
                        .and_then(Value::as_str)
                        .unwrap_or("stop")
                        .to_string();
                    break;
                }
                "aborted" => {
                    finish = "cancelled".to_string();
                    break;
                }
                "_error" => {
                    return Err(ev
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("engine failed")
                        .to_string())
                }
                "_end" => break,
                _ => {}
            },
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!("engine timed out after {:.0}s", timeout.as_secs_f64()))
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    let mut calls: Vec<tools::ToolCall> = Vec::new();
    let mut content = text;
    if tools_on && (finish == "stop" || finish == "length") {
        let (rest, parsed) = tools::parse_tool_calls(&content);
        if !parsed.is_empty() {
            content = rest;
            calls = parsed;
            if finish == "stop" {
                finish = "tool_calls".to_string();
            }
        }
    }
    let mut message = serde_json::Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), json!(content));
    if !calls.is_empty() {
        message.insert(
            "tool_calls".into(),
            Value::Array(calls.iter().map(|c| c.to_openai()).collect()),
        );
    }
    if !reasoning.is_empty() {
        message.insert("reasoning_content".into(), json!(reasoning));
    }
    Ok(json!({
        "id": rid,
        "object": "chat.completion",
        "created": now_secs(),
        "model": model_name,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": chunks,
            "total_tokens": chunks,
            "note": "token counts are chunk-approximate",
        },
    }))
}

fn send_json(tx: &Sender<Result<Event, Infallible>>, v: &Value) -> bool {
    match serde_json::to_string(v) {
        Ok(s) => tx.blocking_send(Ok(Event::default().data(s))).is_ok(),
        Err(_) => true,
    }
}

fn chunk_event(rid: &str, created: u64, model: &str, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })
}

fn stream_worker(
    backend: Arc<dyn Backend>,
    body: Value,
    rid: String,
    model_name: String,
    timeout: Duration,
    tx: Sender<Result<Event, Infallible>>,
) {
    let created = now_secs();
    let fail = |msg: String| {
        let _ = send_json(
            &tx,
            &json!({"error": {"message": msg, "type": "engine_error"}}),
        );
        let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
    };
    let req = match translate::to_engine_request(&body, DEFAULT_MAX_TOKENS) {
        Ok(r) => r,
        Err(e) => {
            fail(e);
            return;
        }
    };
    let mut ts = tools::ToolStream::new(translate::tools_enabled(&body));
    let rx = backend.stream(req);
    if !send_json(
        &tx,
        &chunk_event(
            &rid,
            created,
            &model_name,
            json!({"role": "assistant", "content": ""}),
            None,
        ),
    ) {
        eprintln!("[cancel {rid}] client disconnected");
        backend.abort();
        return;
    }
    let mut finish = "stop".to_string();
    loop {
        match rx.recv_timeout(timeout) {
            Ok(ev) => {
                let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
                match t {
                    "content_delta" => {
                        let raw = ev.get("text").and_then(Value::as_str).unwrap_or("");
                        let text = ts.push(raw);
                        if !text.is_empty()
                            && !send_json(
                                &tx,
                                &chunk_event(
                                    &rid,
                                    created,
                                    &model_name,
                                    json!({"content": text}),
                                    None,
                                ),
                            )
                        {
                            backend.abort();
                            return;
                        }
                    }
                    "reasoning_delta" => {
                        let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
                        if !send_json(
                            &tx,
                            &chunk_event(
                                &rid,
                                created,
                                &model_name,
                                json!({"reasoning_content": text}),
                                None,
                            ),
                        ) {
                            backend.abort();
                            return;
                        }
                    }
                    "warning" => {
                        eprintln!(
                            "[warn {rid}] {}",
                            ev.get("warnings").cloned().unwrap_or(Value::Null)
                        );
                    }
                    "final" => {
                        finish = ev
                            .get("finish_reason")
                            .and_then(Value::as_str)
                            .unwrap_or("stop")
                            .to_string();
                        break;
                    }
                    "aborted" => {
                        finish = "cancelled".to_string();
                        break;
                    }
                    "_error" => {
                        let msg = ev
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("engine failed")
                            .to_string();
                        fail(msg);
                        return;
                    }
                    "_end" => break,
                    _ => {}
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                let msg = format!("engine timed out after {:.0}s", timeout.as_secs_f64());
                eprintln!("[error {rid}] {msg}");
                fail(msg);
                return;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    // Flush held-back content and emit any parsed tool calls before the
    // finish chunk.
    let (tail, calls) = ts.finish(&finish);
    if !tail.is_empty() && finish != "cancelled" && finish != "error" {
        if !send_json(
            &tx,
            &chunk_event(&rid, created, &model_name, json!({"content": tail}), None),
        ) {
            backend.abort();
            return;
        }
    }
    if !calls.is_empty() {
        let deltas: Vec<Value> = calls.iter().enumerate().map(|(i, c)| c.to_delta(i)).collect();
        if !send_json(
            &tx,
            &chunk_event(
                &rid,
                created,
                &model_name,
                json!({"tool_calls": deltas}),
                None,
            ),
        ) {
            backend.abort();
            return;
        }
        if finish == "stop" {
            finish = "tool_calls".to_string();
        }
    }
    if !send_json(
        &tx,
        &chunk_event(&rid, created, &model_name, json!({}), Some(&finish)),
    ) {
        backend.abort();
        return;
    }
    let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
}

// ---------------------------------------------------------------------------
// selftest (per-event arrival timeline, same spirit as api_server.py)
// ---------------------------------------------------------------------------

fn selftest(backend: Arc<dyn Backend>, prompt: &str, max_tokens: u64, rounds: usize, timeout: Duration) -> i32 {
    let mut ok = true;
    let mut texts: Vec<String> = Vec::new();
    for rnd in 1..=rounds {
        let req = json!({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let t0 = Instant::now();
        let mut contents: Vec<(f64, String)> = Vec::new();
        let mut reasonings = 0usize;
        let mut events = 0usize;
        let rx = backend.stream(req);
        loop {
            match rx.recv_timeout(timeout) {
                Ok(ev) => {
                    let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
                    if t == "_end" {
                        break;
                    }
                    if t == "_error" {
                        eprintln!(
                            "ERROR {}",
                            ev.get("error").and_then(Value::as_str).unwrap_or("engine failed")
                        );
                        ok = false;
                        break;
                    }
                    events += 1;
                    match t {
                        "content_delta" => contents.push((
                            t0.elapsed().as_secs_f64() * 1000.0,
                            ev.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                        )),
                        "reasoning_delta" => reasonings += 1,
                        "final" => break,
                        _ => {}
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    eprintln!("ERROR timed out waiting for engine");
                    ok = false;
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        println!("--- round {rnd} ---");
        println!("events          : {events}  (reasoning {reasonings}, content {})", contents.len());
        println!("model load      :    n/a (already warm)");
        if contents.is_empty() {
            println!("NO CONTENT: nothing to measure");
            ok = false;
            continue;
        }
        let first = contents[0].0;
        let last = contents[contents.len() - 1].0;
        println!("first content   : {first:9.1} ms");
        println!("last content    : {last:9.1} ms");
        println!("decode window   : {:9.1} ms for {} chunks", last - first, contents.len());
        if contents.len() > 1 {
            let mut gaps: Vec<f64> = contents.windows(2).map(|w| w[1].0 - w[0].0).collect();
            gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "gap median/max  : {:.1} / {:.1} ms",
                gaps[gaps.len() / 2],
                gaps[gaps.len() - 1]
            );
            let rate = contents.len() as f64 / ((last - first) / 1000.0).max(1e-6);
            println!("decode rate     : {rate:.1} chunk/s");
            let spread = last - first;
            if spread < 5.0 && contents.len() > 3 {
                println!("VERDICT         : BUFFERED - chunks arrived in one burst");
                ok = false;
            } else {
                println!("VERDICT         : STREAMING - chunks spread over {spread:.0} ms");
            }
        }
        let answer: String = contents.iter().map(|c| c.1.as_str()).collect();
        println!("text            : {:?}", &answer[..answer.len().min(80)]);
        let timeline: Vec<String> = contents.iter().take(12).map(|c| format!("{:.0}", c.0)).collect();
        println!("timeline        : {} ...", timeline.join(" "));
        texts.push(answer);
        if rnd == 1 && rounds > 1 {
            println!();
        }
    }
    if texts.len() > 1 {
        let same = texts.windows(2).all(|w| w[0] == w[1]);
        println!("determinism     : {}", if same { "IDENTICAL" } else { "DIFFERS" });
    }
    if ok {
        0
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    host: String,
    port: u16,
    exe: PathBuf,
    model: PathBuf,
    ctx: u32,
    backend: String,
    no_mtp: bool,
    preload: bool,
    model_name: Option<String>,
    trace: bool,
    selftest: bool,
    selftest_prompt: String,
    selftest_tokens: u64,
    selftest_rounds: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        host: "127.0.0.1".into(),
        port: 8800,
        exe: PathBuf::from(
            std::env::var("HAOMANA_EXE").unwrap_or_else(|_| DEFAULT_EXE.to_string()),
        ),
        model: PathBuf::from(
            std::env::var("HAOMANA_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string()),
        ),
        ctx: 8192,
        backend: "oneshot".into(),
        no_mtp: false,
        preload: false,
        model_name: None,
        trace: false,
        selftest: false,
        selftest_prompt: "用一句话解释什么是推理引擎。".into(),
        selftest_tokens: 48,
        selftest_rounds: 1,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        let (key, inline) = match arg.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (arg.clone(), None),
        };
        let mut take = |name: &str| -> Result<String, String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            i += 1;
            argv.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match key.as_str() {
            "--host" => a.host = take("--host")?,
            "--port" => a.port = take("--port")?.parse().map_err(|e| format!("--port: {e}"))?,
            "--exe" => a.exe = PathBuf::from(take("--exe")?),
            "--model" => a.model = PathBuf::from(take("--model")?),
            "--ctx" => a.ctx = take("--ctx")?.parse().map_err(|e| format!("--ctx: {e}"))?,
            "--backend" => a.backend = take("--backend")?,
            "--no-mtp" => a.no_mtp = inline.map(|v| v == "true").unwrap_or(true),
            "--preload" => a.preload = inline.map(|v| v == "true").unwrap_or(true),
            "--model-name" => a.model_name = Some(take("--model-name")?),
            "--trace" => a.trace = inline.map(|v| v == "true").unwrap_or(true),
            "--selftest" => a.selftest = inline.map(|v| v == "true").unwrap_or(true),
            "--selftest-prompt" => a.selftest_prompt = take("--selftest-prompt")?,
            "--selftest-tokens" => {
                a.selftest_tokens = take("--selftest-tokens")?.parse().map_err(|e| format!("--selftest-tokens: {e}"))?
            }
            "--selftest-rounds" => {
                a.selftest_rounds = take("--selftest-rounds")?.parse().map_err(|e| format!("--selftest-rounds: {e}"))?
            }
            "-h" | "--help" => {
                println!("usage: haomana-server [--host H] [--port P] [--exe PATH] [--model PATH] [--ctx N]\n\
                         \x20 [--backend oneshot|worker] [--no-mtp] [--preload] [--model-name NAME] [--trace]\n\
                         \x20 [--selftest] [--selftest-prompt STR] [--selftest-tokens N] [--selftest-rounds N]");
                std::process::exit(0);
            }
            other => return Err(format!("unrecognized argument: {other}")),
        }
        i += 1;
    }
    if a.backend != "oneshot" && a.backend != "worker" {
        return Err(format!("invalid --backend: {}", a.backend));
    }
    Ok(a)
}

#[tokio::main]
async fn main() {
    // Leave a trace when the server dies unexpectedly: a Rust panic in the
    // console window vanishes the moment the window closes, which made one
    // silent server death undiagnosable. Mirror panics to a log file.
    {
        let panic_log = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("haomana-server-panic.log")));
        std::panic::set_hook(Box::new(move |info| {
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let msg = format!(
                "[{ts}] thread={:?} {}\n",
                std::thread::current().name(),
                info
            );
            eprintln!("[panic] {}", info);
            if let Some(p) = &panic_log {
                use std::io::Write as _;
                let _ = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .and_then(|mut f| f.write_all(msg.as_bytes()));
            }
        }));
    }
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("argument error: {e}");
            std::process::exit(2);
        }
    };
    let timeout_s: f64 = std::env::var("HAOMANA_TIMEOUT_S")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300.0);
    // Saved console settings take precedence for launch parameters; CLI args
    // are the defaults when no settings file exists yet.
    let saved = load_settings();
    let saved_any = !saved.model.is_empty() || saved.ctx != 0 || saved.mtp || saved.vram_mb != 6500 || !saved.model_name.is_empty();
    let launch_model = if !saved.model.is_empty() { PathBuf::from(&saved.model) } else { args.model.clone() };
    let launch_ctx = if saved.ctx != 0 { saved.ctx } else { args.ctx };
    let env_mtp = std::env::var("HAOMANA_MTP")
        .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
        .unwrap_or(false);
    let launch_mtp = if saved_any { saved.mtp } else { env_mtp && !args.no_mtp };
    let launch_vram = if saved.vram_mb != 0 { saved.vram_mb } else { 6500 };
    let launch_env: Vec<(String, String)> = vec![
        ("HAOMANA_VRAM_BUDGET_MB".to_string(), launch_vram.to_string()),
        ("HAOMANA_MTP".to_string(), if launch_mtp { "1".to_string() } else { "0".to_string() }),
        ("HAOMANA_STATS".to_string(), "1".to_string()),
    ];
    let model_name = if !saved.model_name.is_empty() {
        saved.model_name.clone()
    } else if let Some(n) = args.model_name.clone() {
        n
    } else {
        launch_model
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default()
    };
    let launch = EngineLaunch {
        model: launch_model.clone(),
        ctx: launch_ctx,
        mtp: launch_mtp,
        env_extra: launch_env,
    };
    let backend: Arc<dyn Backend> = if args.backend == "oneshot" {
        Arc::new(OneShotBackend::new(
            args.exe.clone(),
            launch_model.clone(),
            launch_ctx,
            launch_mtp,
        ))
    } else {
        Arc::new(WorkerBackend::new_with_launch(args.exe.clone(), launch.clone()))
    };
    println!(
        "[server] model={} ctx={} mtp={} vram_mb={} (settings {})",
        launch_model.display(),
        launch_ctx,
        launch_mtp,
        launch_vram,
        if saved_any { "found" } else { "none" }
    );

    if args.selftest {
        let code = selftest(
            backend.clone(),
            &args.selftest_prompt,
            args.selftest_tokens,
            args.selftest_rounds,
            Duration::from_secs_f64(timeout_s),
        );
        backend.shutdown();
        std::process::exit(code);
    }

    if args.preload {
        let b = backend.clone();
        std::thread::spawn(move || {
            if let Err(e) = b.warm() {
                eprintln!("[preload] failed: {e}");
            }
        });
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut web_dir = exe_dir.join("web");
    if !web_dir.join("index.html").exists() {
        let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("web");
        if dev.join("index.html").exists() {
            web_dir = dev;
        }
    }
    let _ = telemetry::host_sample();
    let app_state = Arc::new(App {
        backend: backend.clone(),
        runtime: std::sync::Mutex::new(Runtime {
            model_name: model_name.clone(),
            model_path: launch_model.clone(),
            ctx: launch_ctx,
            mtp: launch_mtp,
            vram_mb: launch_vram,
        }),
        host: args.host.clone(),
        port: args.port,
        timeout_s,
        gpu_lock: tokio::sync::Mutex::new(()),
        preload: args.preload,
        last_error: std::sync::Mutex::new(None),
        web_dir,
    });

    let router = Router::new()
        .route("/health", get(health).options(preflight))
        .route("/v1/models", get(models).options(preflight))
        .route("/v1/chat/completions", post(chat).options(preflight))
        .route("/api/telemetry", get(api_telemetry).options(preflight))
        .route("/api/config", get(api_config_get).post(api_config_post).options(preflight))
        .route("/api/models", get(api_models).options(preflight))
        .route("/api/reload", post(api_reload).options(preflight))
        .route("/api/unload", post(api_unload).options(preflight))
        .route("/", get(static_index))
        .fallback(static_or_404)
        .with_state(app_state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot bind {addr}: {e}");
            backend.shutdown();
            std::process::exit(1);
        }
    };
    println!(
        "HaoMana API on http://{}  backend={}  model={}",
        addr,
        backend.name(),
        model_name
    );
    let b_shutdown = backend.clone();
    let shutdown = async move {
        let _ = tokio::signal::ctrl_c().await;
    };
    if let Err(e) = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await
    {
        eprintln!("server error: {e}");
    }
    b_shutdown.shutdown();
}
