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

pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn warm(&self) -> Result<(), String>;
    fn is_ready(&self) -> bool;
    fn restarts(&self) -> u64;
    fn stream(&self, request: Value) -> Receiver<Value>;
    fn abort(&self);
    fn shutdown(&self);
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
        .stderr(Stdio::null())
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
                        error = Some(format!("engine exited with {}", fmt_code(code)));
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

struct WorkerShared {
    exe: PathBuf,
    model: PathBuf,
    ctx: u32,
    mtp: bool,
    env_extra: Vec<(String, String)>,
    inner: Mutex<Inner>,
    restarts: AtomicU64,
}

pub struct WorkerBackend {
    shared: Arc<WorkerShared>,
}

impl WorkerBackend {
    pub fn new(exe: PathBuf, model: PathBuf, ctx: u32, mtp: bool) -> Self {
        WorkerBackend {
            shared: Arc::new(WorkerShared {
                exe,
                model,
                ctx,
                mtp,
                env_extra: Vec::new(),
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
            }),
        }
    }
}

impl WorkerShared {
    fn warm(self: &Arc<Self>) -> Result<(), String> {
        let mut inner = self.inner.lock().unwrap();
        if inner.alive {
            return Ok(());
        }
        inner.ready = false;
        let mut child = spawn_engine(
            &self.exe,
            &self.model,
            self.ctx,
            self.mtp,
            true,
            &self.env_extra,
        )
        .map_err(|e| format!("cannot start engine: {e}"))?;
        let pid = child.id();
        let gen = inner.restarts + 1;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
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
            if ev.get("type").and_then(Value::as_str) == Some("_ready") {
                let mut inner = self.inner.lock().unwrap();
                if inner.gen == gen {
                    inner.ready = true;
                }
                continue;
            }
            let mut inner = self.inner.lock().unwrap();
            if inner.gen != gen {
                continue;
            }
            // Events belong to whichever request is at the head of the FIFO.
            // A request keeps its place until its terminator arrives, even if
            // its client walked away.
            if let Some((_, tx)) = inner.pending.front() {
                let tx = tx.clone();
                let _ = tx.send(ev.clone());
                let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(t, "final" | "aborted" | "error") {
                    inner.pending.pop_front();
                    let _ = tx.send(json!({"type": "_end"}));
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
        kill_tree(pid);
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
        if let Err(e) = self.shared.warm() {
            let _ = tx.send(json!({"type": "_error", "error": e}));
            let _ = tx.send(json!({"type": "_end"}));
            return rx;
        }
        let payload = serde_json::to_string(&request).unwrap_or_default();
        let mut inner = self.shared.inner.lock().unwrap();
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
