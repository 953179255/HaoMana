//! HaoMana OpenAI-compatible server (Rust port of `scripts/api_server.py`).
//!
//! Contract is identical to the Python server; the three acceptance scripts
//! (`smoke_api.py`, `test_session.py`, `test_crash_recovery.py`) only speak
//! HTTP, so they run unchanged against this binary.

mod backend;
mod translate;

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderValue, Method, StatusCode, Uri},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use backend::{Backend, OneShotBackend, WorkerBackend};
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

struct App {
    backend: Arc<dyn Backend>,
    model_name: String,
    model_path: PathBuf,
    gpu_lock: tokio::sync::Mutex<()>,
    timeout_s: f64,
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
    Json(json!({
        "status": "ok",
        "backend": app.backend.name(),
        "model": app.model_name,
        "model_path": app.model_path.to_string_lossy(),
        "model_resident": app.backend.is_ready(),
        "engine_restarts": app.backend.restarts(),
    }))
    .into_response()
}

async fn models(State(app): State<Arc<App>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{"id": app.model_name, "object": "model", "owned_by": "haomana"}],
    }))
    .into_response()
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
        let req = match translate::to_engine_request(&parsed, 512) {
            Ok(r) => r,
            Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, &e, "engine_error"),
        };
        let _guard = app.gpu_lock.lock().await;
        let backend = app.backend.clone();
        let timeout = Duration::from_secs_f64(app.timeout_s);
        let model_name = app.model_name.clone();
        let res = tokio::task::spawn_blocking(move || {
            collect_completion(backend, req, timeout, model_name, rid)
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
        let model_name = app2.model_name.clone();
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
    let mut message = serde_json::Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), json!(text));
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
    let req = match translate::to_engine_request(&body, 512) {
        Ok(r) => r,
        Err(e) => {
            fail(e);
            return;
        }
    };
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
                        let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
                        if !send_json(
                            &tx,
                            &chunk_event(
                                &rid,
                                created,
                                &model_name,
                                json!({"content": text}),
                                None,
                            ),
                        ) {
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
    let backend: Arc<dyn Backend> = if args.backend == "oneshot" {
        Arc::new(OneShotBackend::new(
            args.exe.clone(),
            args.model.clone(),
            args.ctx,
            !args.no_mtp,
        ))
    } else {
        Arc::new(WorkerBackend::new(
            args.exe.clone(),
            args.model.clone(),
            args.ctx,
            !args.no_mtp,
        ))
    };
    let model_name = args
        .model_name
        .clone()
        .unwrap_or_else(|| args.model.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());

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

    let app_state = Arc::new(App {
        backend: backend.clone(),
        model_name: model_name.clone(),
        model_path: args.model.clone(),
        gpu_lock: tokio::sync::Mutex::new(()),
        timeout_s,
    });

    let router = Router::new()
        .route("/health", get(health).options(preflight))
        .route("/v1/models", get(models).options(preflight))
        .route("/v1/chat/completions", post(chat).options(preflight))
        .fallback(fallback)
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
