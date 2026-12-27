//! Engine backends behind the HTTP contract.
//!
//! Mirrors `scripts/api_server.py`:
//! - `oneshot`: spawn the engine per request (correct, pays the model load).
//! - `worker`: keep one resident engine process, one request JSON per stdin
//!   line (`--chat-stream-jsonl-loop`), JSONL events on stdout.

use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// B570 safe set (same as `scripts/api_server.py` / `bench.py`).
pub const SAFE_ENV: &[(&str, &str)] = &[
    ("AILA_Q4E_EXPERT_XMX_XE2", "1"),
    ("AUREX_GG_XE2_SLM", "1"),
    ("AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32", "1"),
    ("AILA_Q4E_XMX_WS_RESERVE_ON_XE2", "1"),
    ("AILA_Q4E_HC_PREFILL_FUSED", "1"),
    ("AILA_DFLASH2_SWAP_INTERVAL", "0"),
    ("AILA_Q4E_VERIFY_SMALL_ROWS", "1"),
];
const ENV_PREFIXES: &[&str] = &["AILA_", "AUREX_", "UR_L0", "SYCL_", "ZE_"];

fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Sanitized engine environment: drop inherited engine knobs, apply safe set,
/// put the oneAPI compiler dirs and the engine dir in front of PATH.
pub fn engine_env(exe: &Path, extra: &[(String, String)]) -> Vec<(String, String)> {
    let mut vars: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.into_string().ok()?;
            let v = v.to_string_lossy().to_string();
            Some((k, v))
        })
        .filter(|(k, _)| !ENV_PREFIXES.iter().any(|p| k.starts_with(p)))
        .collect();
    for (k, v) in SAFE_ENV {
        vars.push(((*k).to_string(), (*v).to_string()));
    }
    if !vars.iter().any(|(k, _)| k.eq_ignore_ascii_case("AILA_LOG_LEVEL")) {
        vars.push(("AILA_LOG_LEVEL".to_string(), "warning".to_string()));
    }
    for (k, v) in extra {
        vars.push((k.clone(), v.clone()));
    }
    // The server always runs the GPU engine: previously the worker only used
    // the GPU when the launching shell happened to set HAOMANA_GPU=1, so a
    // shortcut launch silently fell back to CPU tokens/s. Force it unless the
    // caller's `extra` (tests) overrides it explicitly.
    if !extra.iter().any(|(k, _)| k.eq_ignore_ascii_case("HAOMANA_GPU")) {
        vars.retain(|(k, _)| !k.eq_ignore_ascii_case("HAOMANA_GPU"));
        vars.push(("HAOMANA_GPU".to_string(), "1".to_string()));
    }
    let cur_path = vars
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("PATH"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    vars.retain(|(k, _)| !k.eq_ignore_ascii_case("PATH"));
    let parent = exe
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let oneapi = std::env::var("ONEAPI_ROOT").unwrap_or_default();
    let path = if oneapi.is_empty() {
        format!("{parent};{cur_path}")
    } else {
        format!(
            "{oneapi}\\2026.2\\bin;{oneapi}\\compiler\\latest\\bin;{parent};{cur_path}"
        )
    };
    vars.push(("PATH".to_string(), path));
    vars
}

/// Kill a process and its descendants.
///
/// Aila re-execs itself as an `--ffi-worker` child with inherited handles.
/// Killing only the parent leaves that child alive (holding our stdout pipe
/// open and the model's VRAM allocated). `taskkill /T` walks the tree while the
/// parent is alive; the PowerShell pass is the fallback for when it is already
/// gone and `/T` can no longer walk it.
pub fn kill_tree(pid: u32) {
    let mut c = Command::new("taskkill");
    c.args(["/F", "/T", "/PID", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    no_window(&mut c);
    let ok = c.status().map(|s| s.success()).unwrap_or(false);
    if ok {
        return;
    }
    let script = format!(
        "Get-CimInstance Win32_Process -Filter 'ParentProcessId={pid}' | \
         ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
    );
    let mut p = Command::new("powershell");
    p.args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    no_window(&mut p);
    let _ = p.status();
}

pub fn fmt_code(code: Option<i32>) -> String {
    match code {
        Some(c) => c.to_string(),
        None => "None".to_string(),
    }
}

/// Launch parameters the server can change at runtime (model reload).
#[derive(Clone, Debug)]
pub struct EngineLaunch {
    pub model: PathBuf,
    pub ctx: u32,
    pub mtp: bool,
    pub env_extra: Vec<(String, String)>,
}

pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn warm(&self) -> Result<(), String>;
    fn is_ready(&self) -> bool;
    fn restarts(&self) -> u64;
    fn stream(&self, request: Value) -> Receiver<Value>;
    fn abort(&self);
    fn shutdown(&self);
    /// Latest engine telemetry snapshot: `{engine, active, recent, stats, logs}`.
    fn telemetry(&self) -> Value {
        json!({})
    }
    /// Restart the resident engine with new launch parameters.
    fn reload(&self, _launch: EngineLaunch) -> Result<(), String> {
        Err("backend does not support reload".into())
    }
    /// Stop the resident engine (VRAM released); the next request reloads it.
    fn unload(&self) -> Result<(), String> {
        Err("backend does not support unload".into())
    }
    /// PID of the resident engine process, if any.
    fn engine_pid(&self) -> Option<u32> {
        None
    }
}

fn engine_argv(exe: &Path, model: &Path, ctx: u32, mtp: bool, loop_mode: bool) -> Vec<String> {
    let mut argv = vec![
        exe.to_string_lossy().to_string(),
        "-m".into(),
        model.to_string_lossy().to_string(),
        "-s".into(),
        ctx.to_string(),
        "--messages-json".into(),
        "-".into(),
    ];
    if loop_mode {
        argv.push("--chat-stream-jsonl-loop".into());
    } else {
        argv.push("--chat-stream-jsonl".into());
    }
    if mtp {
        argv.push("--mtp".into());
    }
    argv
}

/// Windows Job Object: children die with this server, even when the server is
/// force-terminated (TerminateProcess cannot be caught, so without a job the
/// resident engine would be orphaned and keep the model's VRAM allocated).
#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::sync::OnceLock;

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }
    #[repr(C)]
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    struct ExtendedLimitInformation {
        basic: BasicLimitInformation,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, info_class: u32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    fn job_handle() -> *mut c_void {
        static JOB: OnceLock<usize> = OnceLock::new();
        let v = *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: ExtendedLimitInformation = std::mem::zeroed();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &info as *const ExtendedLimitInformation as *const c_void,
                std::mem::size_of::<ExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                // still usable as a plain job without kill-on-close, but useless to us
                return 0;
            }
            job as usize
        });
        v as *mut c_void
    }

    pub fn assign(child: &Child) {
        let job = job_handle();
        if job.is_null() {
            return;
        }
        let ok = unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as *mut c_void) };
        if ok == 0 {
            eprintln!("[warn] AssignProcessToJobObject failed: {}", std::io::Error::last_os_error());
        }
    }
}

fn spawn_engine(
    exe: &Path,
    model: &Path,
    ctx: u32,
    mtp: bool,
    loop_mode: bool,
    env_extra: &[(String, String)],
) -> std::io::Result<Child> {
    let argv = engine_argv(exe, model, ctx, mtp, loop_mode);
    let env = engine_env(exe, env_extra);
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // stderr used to be /dev/null'd, which made engine-side diagnostics
        // ("prefill error: ..." etc., e.g. after a GPU device reset) vanish
        // without a trace. Pipe it so callers can surface it.
        .stderr(Stdio::piped())
        .env_clear();
    for (k, v) in env {
        cmd.env(k, v);
    }
    let child = cmd.spawn()?;
    #[cfg(windows)]
    job::assign(&child);
    Ok(child)
}

// ---------------------------------------------------------------------------
// OneShotBackend
// ---------------------------------------------------------------------------

pub struct OneShotBackend {
    exe: PathBuf,
    model: PathBuf,
    ctx: u32,
    mtp: bool,
    env_extra: Vec<(String, String)>,
    slot: Arc<Mutex<Option<u32>>>,
}

impl OneShotBackend {
    pub fn new(exe: PathBuf, model: PathBuf, ctx: u32, mtp: bool) -> Self {
        OneShotBackend {
            exe,
            model,
            ctx,
            mtp,
            env_extra: Vec::new(),
            slot: Arc::new(Mutex::new(None)),
        }
    }
}

impl Backend for OneShotBackend {
    fn name(&self) -> &'static str {
        "oneshot"
    }

    fn warm(&self) -> Result<(), String> {
        Ok(())
    }

    fn is_ready(&self) -> bool {
        false
    }

    fn restarts(&self) -> u64 {
        0
    }

    fn stream(&self, request: Value) -> Receiver<Value> {
        let (tx, rx) = mpsc::channel::<Value>();
        let exe = self.exe.clone();
        let model = self.model.clone();
        let ctx = self.ctx;
        let mtp = self.mtp;
        let env_extra = self.env_extra.clone();
        let slot = self.slot.clone();
        let payload = serde_json::to_string(&request).unwrap_or_default();

        thread::spawn(move || {
            let mut pid: u32 = 0;
            let mut error: Option<String> = None;
            match spawn_engine(&exe, &model, ctx, mtp, false, &env_extra) {
                Ok(mut child) => {
                    pid = child.id();
                    *slot.lock().unwrap() = Some(pid);
                    // Collect the engine's stderr tail so a failed run reports
                    // the actual diagnostic instead of just an exit code.
                    let stderr_tail: Arc<std::sync::Mutex<Vec<String>>> =
                        Arc::new(std::sync::Mutex::new(Vec::new()));
                    if let Some(stderr) = child.stderr.take() {
                        let tail = Arc::clone(&stderr_tail);
                        thread::spawn(move || {
                            for line in BufReader::new(stderr).lines().flatten() {
                                let line = line.trim().to_string();
                                if line.is_empty() {
                                    continue;
                                }
                                let mut t = tail.lock().unwrap();
                                if t.len() >= 16 {
                                    t.remove(0);
                                }
                                t.push(line);
                            }
                        });
                    }
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(payload.as_bytes());
                        // stdin dropped here -> closed; the engine reads the request then generates
                    }
                    if let Some(stdout) = child.stdout.take() {
                        for line in BufReader::new(stdout).lines() {
                            let Ok(line) = line else { break };
                            let line = line.trim();
                            if line.is_empty() {
                                continue;
                            }
                            let Ok(ev) = serde_json::from_str::<Value>(line) else {
                                continue; // engine diagnostics on stdout
                            };
                            let is_final =
                                ev.get("type").and_then(Value::as_str) == Some("final");
                            let _ = tx.send(ev);
                            if is_final {
                                break;
                            }
                        }
                    }
                    let code = child.wait().ok().and_then(|s| s.code());
                    if code != Some(0) {
                        let tail = stderr_tail.lock().unwrap().join("\n");
                        error = Some(if tail.is_empty() {
                            format!("engine exited with {}", fmt_code(code))
                        } else {
                            format!("engine exited with {}: {}", fmt_code(code), tail)
                        });
                    }
                    kill_tree(pid);
                    *slot.lock().unwrap() = None;
                }
                Err(e) => error = Some(format!("{}: {}", "OSError", e)),
            }
            if let Some(e) = error {
                let _ = tx.send(json!({"type": "_error", "error": e}));
            }
            let _ = tx.send(json!({"type": "_end"}));
        });
        rx
    }

    fn abort(&self) {
        let pid = *self.slot.lock().unwrap();
        if let Some(pid) = pid {
            kill_tree(pid);
        }
    }

    fn shutdown(&self) {}
}

// ---------------------------------------------------------------------------
// WorkerBackend
// ---------------------------------------------------------------------------

struct Inner {
    proc: Option<Child>,
    stdin: Option<ChildStdin>,
    pending: VecDeque<(u64, Sender<Value>)>,
    next_req: u64,
    gen: u64,
    dead_gen: Option<u64>,
    restarts: u64,
    alive: bool,
    ready: bool,
    error: Option<String>,
}

/// Launch parameters, mutable for reload / model switch.
struct LaunchCfg {
    exe: PathBuf,
    model: PathBuf,
    ctx: u32,
    mtp: bool,
    env_extra: Vec<(String, String)>,
}

/// Live telemetry gathered from engine worker stdout events (`_telemetry`,
/// `_prefill`, `_tick`, `_stats`) and used by `/api/telemetry`.
struct TelState {
    engine: Option<Value>,
    active: Option<Value>,
    recent: VecDeque<Value>,
    stats: Option<Value>,
    logs: VecDeque<Value>,
    req_seq: u64,
    /// (cache_hits, cache_misses) at the start of the active request.
    req_hit_base: Option<(u64, u64)>,
}

struct WorkerShared {
    launch: Mutex<LaunchCfg>,
    inner: Mutex<Inner>,
    restarts: AtomicU64,
    tel: Mutex<TelState>,
    /// Consecutive requests that finished with an engine-side "error". When a
    /// GPU device reset leaves the worker process alive but every kernel call
    /// failing, this is the only signal; N in a row triggers an auto-restart.
    err_streak: AtomicU64,
}

pub struct WorkerBackend {
    shared: Arc<WorkerShared>,
}

impl WorkerBackend {
    pub fn new(exe: PathBuf, model: PathBuf, ctx: u32, mtp: bool) -> Self {
        Self::new_with_launch(
            exe,
            EngineLaunch {
                model,
                ctx,
                mtp,
                env_extra: Vec::new(),
            },
        )
    }

    pub fn new_with_launch(exe: PathBuf, launch: EngineLaunch) -> Self {
        WorkerBackend {
            shared: Arc::new(WorkerShared {
                launch: Mutex::new(LaunchCfg {
                    exe,
                    model: launch.model,
                    ctx: launch.ctx,
                    mtp: launch.mtp,
                    env_extra: launch.env_extra,
                }),
                inner: Mutex::new(Inner {
                    proc: None,
                    stdin: None,
                    pending: VecDeque::new(),
                    next_req: 0,
                    gen: 0,
                    dead_gen: None,
                    restarts: 0,
                    alive: false,
                    ready: false,
                    error: None,
                }),
                restarts: AtomicU64::new(0),
                err_streak: AtomicU64::new(0),
                tel: Mutex::new(TelState {
                    engine: None,
                    active: None,
                    recent: VecDeque::new(),
                    stats: None,
                    logs: VecDeque::new(),
                    req_seq: 0,
                    req_hit_base: None,
                }),
            }),
        }
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn tel_push_log(tel: &mut TelState, tag: &str, text: String) {
    tel.logs.push_back(json!({"ts": now_ms(), "tag": tag, "text": text}));
    while tel.logs.len() > 40 {
        tel.logs.pop_front();
    }
}

/// Apply one engine telemetry event to the shared state. Returns true when the
/// event was consumed (internal `_` event, not forwarded to the HTTP client).
fn tel_on_event(tel: &mut TelState, ev: &Value) -> bool {
    let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
    match t {
        "_telemetry" => {
            let data = ev.get("data").cloned().unwrap_or(Value::Null);
            // Cache hit-rate delta for the active request.
            let hits = data.get("cache_hits").and_then(Value::as_u64);
            let misses = data.get("cache_misses").and_then(Value::as_u64);
            if let (Some(h), Some(m), Some(active)) = (hits, misses, tel.active.as_mut()) {
                if let Some((bh, bm)) = tel.req_hit_base {
                    let dh = h.saturating_sub(bh);
                    let dm = m.saturating_sub(bm);
                    let tot = dh + dm;
                    active["cache_hit_rate"] = json!(if tot > 0 { dh as f64 / tot as f64 } else { 0.0 });
                    active["cache_hits"] = json!(dh);
                    active["cache_misses"] = json!(dm);
                }
            }
            tel.engine = Some(data);
            true
        }
        "_prefill" => {
            let started = tel
                .active
                .as_ref()
                .and_then(|a| a.get("started_ms").and_then(Value::as_u64))
                .unwrap_or(now_ms());
            let mut a = tel.active.take().unwrap_or_else(|| json!({}));
            a["status"] = json!("generating");
            a["started_ms"] = json!(started);
            for k in ["prompt", "reused", "prefill_ms", "ttft_ms", "pos", "max_tokens"] {
                if let Some(v) = ev.get(k) {
                    a[k] = v.clone();
                }
            }
            a["out"] = json!(0);
            a["elapsed_ms"] = a.get("ttft_ms").cloned().unwrap_or(json!(0.0));
            if !a.get("mode").map(Value::is_string).unwrap_or(false) {
                a["mode"] = json!("plain");
            }
            tel.active = Some(a);
            true
        }
        "_tick" => {
            if let Some(a) = tel.active.as_mut() {
                for k in ["out", "elapsed_ms", "mode"] {
                    if let Some(v) = ev.get(k) {
                        a[k] = v.clone();
                    }
                }
            }
            true
        }
        "_stats" => {
            tel.stats = ev.get("data").cloned();
            true
        }
        _ => false,
    }
}

/// Finalize the active request record when the engine sends its terminator.
fn tel_finish_request(tel: &mut TelState, finish: &str) {
    let Some(mut a) = tel.active.take() else { return };
    let now = now_ms();
    a["status"] = json!(if finish == "stop" || finish == "length" { "done" } else { finish });
    a["finish_reason"] = json!(finish);
    a["finished_ms"] = json!(now);
    let out = a.get("out").and_then(Value::as_u64).unwrap_or(0);
    let elapsed = a.get("elapsed_ms").and_then(Value::as_f64).unwrap_or(0.0);
    let ttft = a.get("ttft_ms").and_then(Value::as_f64).unwrap_or(0.0);
    let dec_ms = (elapsed - ttft).max(0.0);
    let tok_s = if out > 0 && dec_ms > 0.0 { out as f64 / (dec_ms / 1000.0) } else { 0.0 };
    a["decode_ms"] = json!(dec_ms);
    a["tok_s"] = json!(tok_s);
    if let Some(st) = tel.stats.clone() {
        a["token_ms"] = st.get("token_ms").cloned().unwrap_or(json!(0.0));
        a["miss_mb_per_tok"] = st.get("miss_mb_per_tok").cloned().unwrap_or(json!(0.0));
        if tok_s <= 0.0 {
            a["tok_s"] = st.get("tok_s").cloned().unwrap_or(json!(0.0));
        }
    }
    let prompt = a.get("prompt").and_then(Value::as_u64).unwrap_or(0);
    let reused = a.get("reused").and_then(Value::as_u64).unwrap_or(0);
    let hit = a.get("cache_hit_rate").and_then(Value::as_f64).unwrap_or(0.0);
    tel_push_log(
        tel,
        "request",
        format!(
            "prompt {prompt} (reused {reused}) · out {out} · {:.1} tok/s · {:.2}s · hit {:.1}% · {finish}",
            tok_s,
            elapsed / 1000.0,
            hit * 100.0
        ),
    );
    tel.recent.push_front(a);
    while tel.recent.len() > 32 {
        tel.recent.pop_back();
    }
    tel.req_hit_base = None;
}

impl WorkerShared {
    fn warm(self: &Arc<Self>) -> Result<(), String> {
        let mut inner = self.inner.lock().unwrap();
        if inner.alive {
            return Ok(());
        }
        inner.ready = false;
        let mut child = {
            let l = self.launch.lock().unwrap();
            spawn_engine(&l.exe, &l.model, l.ctx, l.mtp, true, &l.env_extra)
        }
        .map_err(|e| format!("cannot start engine: {e}"))?;
        let pid = child.id();
        let gen = inner.restarts + 1;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        inner.proc = Some(child);
        inner.stdin = stdin;
        inner.gen = gen;
        inner.restarts = gen;
        inner.alive = true;
        inner.ready = false;
        self.restarts.store(gen, Ordering::SeqCst);
        drop(inner);

        let shared = self.clone();
        thread::Builder::new()
            .name("engine-reader".into())
            .spawn(move || shared.reader_loop(gen, pid, stdout))
            .ok();
        // Surface the engine's stderr (diagnostics like "prefill error: ..." after
        // a GPU device reset used to vanish into /dev/null) in the telemetry log.
        if let Some(stderr) = stderr {
            let shared_err = self.clone();
            thread::Builder::new()
                .name("engine-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(stderr).lines().flatten() {
                        let line = line.trim_end().to_string();
                        if line.is_empty() {
                            continue;
                        }
                        if let Ok(mut tel) = shared_err.tel.lock() {
                            tel_push_log(&mut tel, "engine-err", line);
                        }
                    }
                })
                .ok();
        }
        let shared = self.clone();
        thread::Builder::new()
            .name("engine-watch".into())
            .spawn(move || shared.watch_loop(gen, pid))
            .ok();
        Ok(())
    }

    fn watch_loop(self: Arc<Self>, gen: u64, pid: u32) {
        loop {
            thread::sleep(Duration::from_millis(20));
            let exited = {
                let mut inner = self.inner.lock().unwrap();
                if inner.gen != gen {
                    return;
                }
                match inner.proc.as_mut() {
                    Some(p) => match p.try_wait() {
                        Ok(Some(status)) => Some(status.code()),
                        _ => None,
                    },
                    None => None,
                }
            };
            if let Some(code) = exited {
                // Give the reader a moment to deliver anything already buffered,
                // so a clean exit after `final` is not reported as a crash.
                thread::sleep(Duration::from_millis(150));
                self.mark_dead(gen, pid, format!("engine exited (code={})", fmt_code(code)));
                return;
            }
        }
    }

    fn reader_loop(self: Arc<Self>, gen: u64, pid: u32, stdout: Option<impl std::io::Read>) {
        let Some(stdout) = stdout else {
            return;
        };
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
            if t == "_ready" {
                let mut inner = self.inner.lock().unwrap();
                if inner.gen == gen {
                    inner.ready = true;
                }
                drop(inner);
                {
                    let mut tel = self.tel.lock().unwrap();
                    tel_push_log(&mut tel, "engine", format!("engine ready (gen {gen})"));
                }
                continue;
            }
            let mut inner = self.inner.lock().unwrap();
            if inner.gen != gen {
                continue;
            }
            if t.starts_with('_') && t != "_error" && t != "_end" {
                if let Ok(mut tel) = self.tel.lock() {
                    let consumed = tel_on_event(&mut tel, &ev);
                    if consumed {
                        continue;
                    }
                }
            }
            // Events belong to whichever request is at the head of the FIFO.
            // A request keeps its place until its terminator arrives, even if
            // its client walked away.
            if let Some((_, tx)) = inner.pending.front() {
                let tx = tx.clone();
                let _ = tx.send(ev.clone());
                if matches!(t, "final" | "aborted" | "error") {
                    inner.pending.pop_front();
                    let _ = tx.send(json!({"type": "_end"}));
                    drop(inner);
                    let status = if t == "final" {
                        match ev.get("finish_reason").and_then(Value::as_str).unwrap_or("stop") {
                            "stop" | "length" => "done",
                            other => other,
                        }
                    } else if t == "aborted" {
                        "cancelled"
                    } else {
                        "error"
                    };
                    if status == "error" {
                        self.err_streak.fetch_add(1, Ordering::SeqCst);
                    } else {
                        self.err_streak.store(0, Ordering::SeqCst);
                    }
                    if let Ok(mut tel) = self.tel.lock() {
                        tel_finish_request(&mut tel, status);
                    }
                }
            } else if matches!(t, "final" | "aborted") {
                drop(inner);
                if let Ok(mut tel) = self.tel.lock() {
                    tel_finish_request(&mut tel, if t == "final" { "done" } else { "cancelled" });
                }
            }
        }
        // stdout closed: engine died or was killed.
        let code = self.wait_exit_code(gen, Duration::from_millis(2000));
        self.mark_dead(
            gen,
            pid,
            format!("engine closed stdout (code={})", fmt_code(code)),
        );
    }

    fn wait_exit_code(&self, gen: u64, timeout: Duration) -> Option<i32> {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let mut inner = self.inner.lock().unwrap();
                if inner.gen == gen {
                    if let Some(p) = inner.proc.as_mut() {
                        if let Ok(Some(st)) = p.try_wait() {
                            return st.code();
                        }
                    }
                }
            }
            if Instant::now() >= deadline {
                return None;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn mark_dead(self: &Arc<Self>, gen: u64, pid: u32, reason: String) {
        let leftover: Vec<Sender<Value>>;
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.gen != gen || inner.dead_gen == Some(gen) {
                return;
            }
            inner.dead_gen = Some(gen);
            inner.ready = false;
            inner.alive = false;
            inner.error = Some(reason.clone());
            leftover = inner.pending.drain(..).map(|(_, tx)| tx).collect();
        }
        for tx in leftover {
            let _ = tx.send(json!({"type": "_error", "error": reason}));
            let _ = tx.send(json!({"type": "_end"}));
        }
        if let Ok(mut tel) = self.tel.lock() {
            tel_push_log(&mut tel, "engine", format!("engine stopped: {reason}"));
            if tel.active.is_some() {
                tel_finish_request(&mut tel, "error");
            }
        }
        kill_tree(pid);
    }

    /// Kill the resident engine, fail pending requests, keep the backend
    /// usable (the next `warm()` spawns a fresh process). Returns after the
    /// old process tree has been terminated.
    fn stop_engine(self: &Arc<Self>, reason: &str) -> Result<(), String> {
        let (pid, leftover): (Option<u32>, Vec<Sender<Value>>) = {
            let mut inner = self.inner.lock().unwrap();
            let pid = inner.proc.as_ref().map(|p| p.id());
            if inner.gen != 0 {
                inner.dead_gen = Some(inner.gen);
            }
            inner.proc = None;
            inner.stdin = None;
            inner.alive = false;
            inner.ready = false;
            inner.error = None;
            (pid, inner.pending.drain(..).map(|(_, tx)| tx).collect())
        };
        if let Some(pid) = pid {
            kill_tree(pid);
        }
        for tx in leftover {
            let _ = tx.send(json!({"type": "_error", "error": reason}));
            let _ = tx.send(json!({"type": "_end"}));
        }
        if let Ok(mut tel) = self.tel.lock() {
            tel_push_log(&mut tel, "engine", reason.to_string());
            if tel.active.is_some() {
                tel_finish_request(&mut tel, "cancelled");
            }
            tel.engine = None;
        }
        Ok(())
    }

}

impl Backend for WorkerBackend {
    fn name(&self) -> &'static str {
        "worker"
    }

    fn warm(&self) -> Result<(), String> {
        self.shared.warm()
    }

    fn is_ready(&self) -> bool {
        let mut inner = self.shared.inner.lock().unwrap();
        if !(inner.ready && inner.alive) {
            return false;
        }
        if let Some(p) = inner.proc.as_mut() {
            if let Ok(Some(_)) = p.try_wait() {
                return false;
            }
        }
        true
    }

    fn restarts(&self) -> u64 {
        self.shared.restarts.load(Ordering::SeqCst)
    }

    fn stream(&self, request: Value) -> Receiver<Value> {
        let (tx, rx) = mpsc::channel::<Value>();
        // Self-healing: a GPU device reset can leave the worker process alive
        // but with every allocation/kernel call failing — every request then
        // finishes with "error" and no output. After 3 in a row, drop the
        // poisoned worker so `warm()` respawns a fresh one with clean state.
        if self.shared.err_streak.load(Ordering::SeqCst) >= 3 {
            let n = self.shared.err_streak.swap(0, Ordering::SeqCst);
            let _ = self
                .shared
                .stop_engine(&format!("auto-restart: {n} consecutive engine errors"));
        }
        if let Err(e) = self.shared.warm() {
            let _ = tx.send(json!({"type": "_error", "error": e}));
            let _ = tx.send(json!({"type": "_end"}));
            return rx;
        }
        let payload = serde_json::to_string(&request).unwrap_or_default();
        let mut inner = self.shared.inner.lock().unwrap();
        {
            let mut tel = self.shared.tel.lock().unwrap();
            if tel.active.is_none() {
                tel.req_seq += 1;
                let base = tel.engine.as_ref().and_then(|e| {
                    Some((
                        e.get("cache_hits").and_then(Value::as_u64)?,
                        e.get("cache_misses").and_then(Value::as_u64)?,
                    ))
                });
                tel.req_hit_base = base;
                let queue = inner.pending.len();
                tel.active = Some(json!({
                    "id": tel.req_seq,
                    "status": "prefill",
                    "started_ms": now_ms(),
                    "queued": queue,
                    "out": 0,
                    "elapsed_ms": 0.0,
                    "prompt": 0,
                    "reused": 0,
                }));
            }
        }
        let req_id = inner.next_req;
        inner.next_req += 1;
        inner.pending.push_back((req_id, tx.clone()));
        let write_res: Result<(), String> = match inner.stdin.as_mut() {
            Some(stdin) => stdin
                .write_all(payload.as_bytes())
                .and_then(|_| stdin.write_all(b"\n"))
                .and_then(|_| stdin.flush())
                .map_err(|e| format!("write failed: {e}")),
            None => Err("write failed: engine stdin is closed".to_string()),
        };
        if let Err(e) = write_res {
            inner.pending.retain(|(id, _)| *id != req_id);
            drop(inner);
            let _ = tx.send(json!({"type": "_error", "error": e}));
            let _ = tx.send(json!({"type": "_end"}));
        }
        rx
    }

    fn abort(&self) {
        let mut inner = self.shared.inner.lock().unwrap();
        if let Some(stdin) = inner.stdin.as_mut() {
            let _ = stdin.write_all(b"{\"abort\":true}\n");
            let _ = stdin.flush();
        }
    }

    fn shutdown(&self) {
        let inner = self.shared.inner.lock().unwrap();
        if let Some(p) = inner.proc.as_ref() {
            kill_tree(p.id());
        }
    }

    fn telemetry(&self) -> Value {
        let tel = self.shared.tel.lock().unwrap();
        json!({
            "engine": tel.engine,
            "active": tel.active,
            "recent": tel.recent.iter().cloned().collect::<Vec<_>>(),
            "stats": tel.stats,
            "logs": tel.logs.iter().cloned().collect::<Vec<_>>(),
        })
    }

    fn reload(&self, launch: EngineLaunch) -> Result<(), String> {
        {
            let mut l = self.shared.launch.lock().unwrap();
            l.model = launch.model;
            l.ctx = launch.ctx;
            l.mtp = launch.mtp;
            l.env_extra = launch.env_extra;
        }
        self.shared.stop_engine("reload requested")?;
        self.shared.warm()
    }

    fn unload(&self) -> Result<(), String> {
        self.shared.stop_engine("model unloaded")
    }

    fn engine_pid(&self) -> Option<u32> {
        self.shared.inner.lock().unwrap().proc.as_ref().map(|p| p.id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_has_safe_set_and_no_inherited_engine_knobs() {
        // Ensure our own test environment doesn't leak; removal is by prefix.
        let exe = Path::new("../aila/Aila/build-dbg/Aila.exe");
        let env = engine_env(exe, &[]);
        let map: std::collections::HashMap<_, _> = env.into_iter().collect();
        assert_eq!(map.get("AILA_Q4E_EXPERT_XMX_XE2").map(String::as_str), Some("1"));
        assert_eq!(map.get("AILA_LOG_LEVEL").map(String::as_str), Some("warning"));
        assert!(map
            .get("PATH")
            .map(|p| {
                std::env::var("ONEAPI_ROOT")
                    .map(|r| p.starts_with(&format!("{r}\\2026.2\\bin;")))
                    .unwrap_or(true)
            })
            .unwrap_or(false));
    }
}
