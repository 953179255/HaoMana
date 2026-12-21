//! Native HaoMana engine worker: the Rust engine speaking the same stdin/stdout
//! JSONL protocol as the reference engine binary, so haomana-server (or the
//! Python server) can drive it unchanged.
//!
//!   haomana-native -m <trunk.gguf> -s <ctx> --messages-json - --chat-stream-jsonl-loop [--gpu]
//!
//! Events: {"type":"_ready"}, {"type":"content_delta","text":...},
//! {"type":"reasoning_delta","text":...}, {"type":"aborted"},
//! {"type":"final","finish_reason":"stop"|"length"}.
//!
//! With `--gpu` (or `HAOMANA_GPU=1`) the engine runs the Level Zero backend
//! (`haomana-engine::gpu`); otherwise the CPU reference forward is used.
//! Across requests the worker keeps the model state of the previous prompt and
//! resumes from the common token prefix, so multi-turn sessions only prefill
//! the new suffix.

use haomana_engine::cpu::Model;
use haomana_engine::Session;
use serde_json::Value;
use std::cell::RefCell;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

const OPEN_THINK: &str = "<\x74hink>";
const CLOSE_THINK: &str = "</\x74hink>";

fn find_trunk(p: &Path) -> PathBuf {
    if p.is_dir() {
        for name in ["trunk40-UD-IQ4_XS.gguf", "trunk40.gguf"] {
            let q = p.join(name);
            if q.exists() {
                return q;
            }
        }
        // fall back to the biggest *.gguf that is not a split shard
        let mut best: Option<(u64, PathBuf)> = None;
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let path = e.path();
                let name = path.to_string_lossy().to_lowercase();
                if name.ends_with(".gguf") && !name.contains("00002-of") && !name.contains("mmproj") {
                    let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                    if best.as_ref().map(|b| sz > b.0).unwrap_or(true) {
                        best = Some((sz, path));
                    }
                }
            }
        }
        if let Some((_, p)) = best {
            return p;
        }
    }
    p.to_path_buf()
}

fn find_ple(trunk: &Path) -> Option<PathBuf> {
    let dir = trunk.parent()?;
    for e in std::fs::read_dir(dir).ok()? {
        let path = e.ok()?.path();
        let name = path.file_name()?.to_string_lossy().to_string();
        if name.contains("00002-of") && name.ends_with(".gguf") {
            return Some(path);
        }
    }
    None
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn f32(&mut self) -> f32 {
        (self.next() & 0xffffff) as f32 / 16777216.0
    }
}

thread_local! {
    static SAMPLE_IDX: RefCell<Vec<usize>> = RefCell::new(Vec::new());
}

fn sample(logits: &[f32], temp: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    // engine defaults: top_k 20, top_p 0.95. Partial selection of the top 20
    // instead of sorting all 248320 logits (full sort cost ~28 ms/token).
    const TOP_K: usize = 20;
    let n = logits.len();
    let k = TOP_K.min(n);
    SAMPLE_IDX.with(|cell| {
        let mut idx = cell.borrow_mut();
        idx.clear();
        idx.extend(0..n);
        let cmp = |a: &usize, b: &usize| {
            logits[*b].partial_cmp(&logits[*a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
        };
        if k < n {
            idx.select_nth_unstable_by(k - 1, cmp);
        }
        idx[..k].sort_unstable_by(cmp);
        let mx = logits[idx[0]];
        let mut probs: Vec<f32> = idx[..k].iter().map(|&i| ((logits[i] - mx) / temp).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let mut cut = probs.len();
        let mut cum = 0f32;
        for (j, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= 0.95 {
                cut = j + 1;
                break;
            }
        }
        probs.truncate(cut);
        let total: f32 = probs.iter().sum();
        let mut r = rng.f32() * total;
        for (j, &p) in probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 {
                return idx[j] as u32;
            }
        }
        idx[probs.len() - 1] as u32
    })
}

fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Qwen4 chat template (the `tokenizer.chat_template` GGUF metadata), text/off-thinking path.
fn render_chat(msgs: &[Value], thinking: bool) -> String {
    let effort = if thinking { "high" } else { "off" };
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = content_text(m.get("content").unwrap_or(&Value::Null));
        match role {
            "assistant" => {
                let reasoning = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .map(content_text)
                    .unwrap_or_default();
                s.push_str("<|im_start|>assistant\n");
                s.push_str(OPEN_THINK);
                s.push_str(&reasoning);
                s.push_str(CLOSE_THINK);
                s.push_str(&content);
                s.push_str("<|im_end|>\n");
            }
            _ => {
                s.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(OPEN_THINK);
    if effort == "off" {
        s.push_str(CLOSE_THINK);
    }
    s
}

fn emit(v: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", v);
    let _ = out.flush();
}

fn emit_delta_bytes(backend: &Backend, produced: &[u32], emitted: &mut usize) {
    let full = backend.decode_bytes(produced);
    if full.len() > *emitted {
        let tail = &full[*emitted..];
        let valid = match std::str::from_utf8(tail) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid > 0 {
            let delta = std::str::from_utf8(&tail[..valid]).unwrap();
            emit(serde_json::json!({"type": "content_delta", "text": delta}));
            *emitted += valid;
        }
    }
}

enum Backend {
    Cpu(Model),
    #[cfg(windows)]
    Gpu(haomana_engine::gpu::GpuModel),
}

impl Backend {
    fn forward(&self, s: &mut Session, tok: i32) -> Result<Vec<f32>, String> {
        match self {
            Backend::Cpu(m) => m.forward_token(s, tok),
            #[cfg(windows)]
            Backend::Gpu(g) => g.forward_token(s, tok),
        }
    }
    /// Forward a prompt suffix; the GPU backend processes it in batched
    /// prefill chunks and returns the logits of the last token.
    fn forward_many(&self, s: &mut Session, toks: &[i32]) -> Result<Vec<f32>, String> {
        match self {
            Backend::Cpu(m) => {
                let mut logits = Vec::new();
                for &t in toks {
                    logits = m.forward_token(s, t)?;
                }
                Ok(logits)
            }
            #[cfg(windows)]
            Backend::Gpu(g) => g.prefill_tokens(s, toks),
        }
    }
    fn new_session(&self) -> Session {
        match self {
            Backend::Cpu(m) => Session::new(m),
            #[cfg(windows)]
            Backend::Gpu(g) => Session::new(&g.model),
        }
    }
    fn mtp_loaded(&self) -> bool {
        match self {
            Backend::Cpu(_) => false,
            #[cfg(windows)]
            Backend::Gpu(g) => g.mtp_loaded(),
        }
    }
    fn spec_begin(&self, s: &Session) -> Result<(), String> {
        match self {
            Backend::Cpu(_) => Err("spec unavailable".into()),
            #[cfg(windows)]
            Backend::Gpu(g) => g.spec_begin(s),
        }
    }
    fn spec_step(&self, s: &mut Session, pending: i32) -> Result<(Vec<i32>, i32), String> {
        match self {
            Backend::Cpu(_) => Err("spec unavailable".into()),
            #[cfg(windows)]
            Backend::Gpu(g) => {
                let out = g.spec_step(s, pending)?;
                Ok((out.emitted, out.next_token))
            }
        }
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        match self {
            Backend::Cpu(m) => m.tok.encode(text),
            #[cfg(windows)]
            Backend::Gpu(g) => g.model.tok.encode(text),
        }
    }
    fn decode(&self, ids: &[u32]) -> String {
        match self {
            Backend::Cpu(m) => m.tok.decode(ids),
            #[cfg(windows)]
            Backend::Gpu(g) => g.model.tok.decode(ids),
        }
    }
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        match self {
            Backend::Cpu(m) => m.tok.decode_bytes(ids),
            #[cfg(windows)]
            Backend::Gpu(g) => g.model.tok.decode_bytes(ids),
        }
    }
    fn stats_report(&self) -> Option<String> {
        match self {
            Backend::Cpu(_) => None,
            #[cfg(windows)]
            Backend::Gpu(g) => g.stats_take(),
        }
    }
    /// Real expert-residency + cache telemetry payload (web UI). Only the GPU
    /// backend has an expert cache; the CPU path returns None.
    fn telemetry(&self) -> Option<Value> {
        match self {
            Backend::Cpu(_) => None,
            #[cfg(windows)]
            Backend::Gpu(g) => {
                let (n_layer, n_expert, hidden, cache_slots, pool_start, ctx_capacity, mtp_enabled) =
                    g.telemetry_meta();
                let (hits, misses) = g.cache_stats();
                // 256-bit per-layer mask split into 8 x u32 (JSON-safe for JS).
                let residency: Vec<[u32; 8]> = g
                    .expert_residency()
                    .iter()
                    .map(|w| {
                        [
                            w[0] as u32, (w[0] >> 32) as u32,
                            w[1] as u32, (w[1] >> 32) as u32,
                            w[2] as u32, (w[2] >> 32) as u32,
                            w[3] as u32, (w[3] >> 32) as u32,
                        ]
                    })
                    .collect();
                let (dense_bytes, slot_bytes, pool_end) = g.mem_info();
                let (vram_total, vram_proc_budget, vram_used) =
                    haomana_engine::vram::query_dxgi_video_memory_full()
                        .map(|(t, b, u)| (t, b, u))
                        .unwrap_or((0, 0, 0));
                Some(serde_json::json!({
                    "vram_total_bytes": vram_total,
                    "vram_proc_budget_bytes": vram_proc_budget,
                    "vram_used_bytes": vram_used,
                    "n_layer": n_layer,
                    "n_expert": n_expert,
                    "hidden": hidden,
                    "cache_slots": cache_slots,
                    "pool_start": pool_start,
                    "pool_end": pool_end,
                    "dense_bytes": dense_bytes,
                    "slot_bytes": slot_bytes,
                    "ctx_capacity": ctx_capacity,
                    "mtp_enabled": mtp_enabled,
                    "cache_hits": hits,
                    "cache_misses": misses,
                    "vram_budget_bytes": g.vram_budget_bytes(),
                    "residency": residency,
                }))
            }
        }
    }
    fn emit_telemetry(&self) {
        if let Some(t) = self.telemetry() {
            emit(serde_json::json!({"type": "_telemetry", "data": t}));
        }
    }
    fn is_eos(&self, id: u32) -> bool {
        match self {
            Backend::Cpu(m) => {
                Some(id) == m.tok.eos_id || Some(id) == m.tok.special_id("<|im_end|>")
            }
            #[cfg(windows)]
            Backend::Gpu(g) => {
                Some(id) == g.model.tok.eos_id || Some(id) == g.model.tok.special_id("<|im_end|>")
            }
        }
    }
}

struct Engine {
    backend: Backend,
    abort_epoch: Arc<AtomicU64>,
    /// Recurrent/KV state after the previous request (prefix cache).
    sess: RefCell<Option<Session>>,
}

impl Engine {
    fn handle(&self, req: &Value) {
        let start_epoch = self.abort_epoch.load(Ordering::SeqCst);
        let msgs = req.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
        let thinking = req
            .get("chat_template_kwargs")
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_tokens = req.get("max_tokens").and_then(Value::as_u64).unwrap_or(512) as usize;
        let temp = req.get("temperature").and_then(Value::as_f64).unwrap_or(0.7) as f32;

        let prompt = render_chat(&msgs, thinking);
        let ids: Vec<i32> = self.backend.tokenize(&prompt).into_iter().map(|v| v as i32).collect();
        let t0 = Instant::now();
        let req_start = Instant::now();

        // Prefix reuse: if the new prompt extends the cached token history exactly,
        // resume from the stored state and only forward the suffix.
        let mut cached = self.sess.borrow_mut();
        let mut reuse = 0usize;
        if let Some(sess) = cached.as_ref() {
            let m = ids.len().min(sess.tokens.len());
            if m > 0 && sess.tokens[..m] == ids[..m] && m == sess.tokens.len() {
                reuse = m;
            }
        }
        if reuse == 0 {
            *cached = Some(self.backend.new_session());
        }
        let sess = cached.as_mut().unwrap();
        let mut logits = Vec::new();
        if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
            emit(serde_json::json!({"type": "aborted"}));
            return;
        }
        if reuse + 1 <= ids.len() {
            let suffix = &ids[reuse..];
            if !suffix.is_empty() {
                match self.backend.forward_many(sess, suffix) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        eprintln!("[native] prefill error: {e}");
                        *cached = None;
                        emit(serde_json::json!({"type": "final", "finish_reason": "error"}));
                        return;
                    }
                }
                eprintln!(
                    "[native] prompt {} tokens (reused {reuse}, prefilled {}) {:.2}s pos={}",
                    ids.len(),
                    ids.len() - reuse,
                    t0.elapsed().as_secs_f32(),
                    sess.pos
                );
                emit(serde_json::json!({
                    "type": "_prefill",
                    "prompt": ids.len(),
                    "reused": reuse,
                    "prefill_ms": t0.elapsed().as_secs_f64() * 1e3,
                    "ttft_ms": req_start.elapsed().as_secs_f64() * 1e3,
                    "pos": sess.pos,
                    "max_tokens": max_tokens,
                }));
            }
        }
        let mut rng = Rng(0x1234567);
        let mut produced: Vec<u32> = Vec::new();
        let mut emitted = 0usize; // bytes of the append-only decode stream already emitted
        let mut finish = "length";
        let mut spec_ok = temp <= 0.0 && !logits.is_empty() && self.backend.mtp_loaded();
        if spec_ok {
            if let Err(e) = self.backend.spec_begin(sess) {
                eprintln!("[native] spec_begin unavailable: {e}");
                spec_ok = false;
            }
        }
        // Adaptive speculation: MTP verify costs ~1.7x a plain decode token, so
        // when the draft acceptance rate is low (short prompts with a cold
        // expert cache, free-form prose) speculation loses to plain decode.
        // Track a rolling acceptance rate over the first rounds and, when it
        // stays below the break-even rate, fall back to the plain in-order
        // decode loop for the rest of the request (one-way: MTP state is not
        // needed by the plain path). `HAOMANA_MTP_ADAPTIVE=0` disables it.
        let adaptive = std::env::var("HAOMANA_MTP_ADAPTIVE").ok().as_deref() != Some("0");
        let mut pending = sample(&logits, temp, &mut rng);
        let mut spec_rounds = 0usize;
        let mut spec_acc = 0usize;
        let mut spec_dr = 0usize;
        // MTP verify window and draft rows diverge from the plain decode
        // path at rounding-level ties; remember the plain-mode fallback so the
        // returned prefix is the plain greedy sequence from the first token
        // the fallback emitted (the MTP-emitted prefix up to the last
        // accepted token matches plain greedy on the gated prompts).
        let mut fell_back = false;
        if spec_ok {
            'spec: while produced.len() < max_tokens {
                if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                    emit(serde_json::json!({"type": "aborted"}));
                    return;
                }
                let out = match self.backend.spec_step(sess, pending as i32) {
                    Ok(o) => o,
                    Err(e) => {
                        eprintln!("[native] spec decode error: {e}");
                        *cached = None;
                        emit(serde_json::json!({"type": "final", "finish_reason": "error"}));
                        return;
                    }
                };
                // Drafts accepted this round = emitted tokens minus the anchor.
                spec_rounds += 1;
                spec_acc += out.0.len().saturating_sub(1);
                spec_dr += 1;
                for &tok in out.0.iter() {
                    let id = tok as u32;
                    if self.backend.is_eos(id) {
                        finish = "stop";
                        break 'spec;
                    }
                    produced.push(id);
                    emit_delta_bytes(&self.backend, &produced, &mut emitted);
                    emit(serde_json::json!({
                        "type": "_tick",
                        "out": produced.len(),
                        "elapsed_ms": req_start.elapsed().as_secs_f64() * 1e3,
                        "mode": "mtp",
                    }));
                    if produced.len() % 16 == 0 {
                        self.backend.emit_telemetry();
                    }
                    if produced.len() >= max_tokens {
                        finish = "length";
                        break 'spec;
                    }
                    if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                        emit(serde_json::json!({"type": "aborted"}));
                        return;
                    }
                }
                pending = out.1 as u32;
                // Only switch away from MTP when the acceptance rate is far
                // below break-even: switching costs a plain-mode re-sync and
                // the verify path's rounding ties would otherwise cause the
                // emitted prefix to differ from plain greedy.
                if adaptive
                    && spec_rounds >= 8
                    && spec_acc * 100 < spec_dr * 55
                    && produced.len() + 8 < max_tokens
                {
                    eprintln!(
                        "[native] mtp acceptance {:.2} below break-even; falling back to plain decode",
                        spec_acc as f64 / spec_dr.max(1) as f64
                    );
                    spec_ok = false;
                    fell_back = true;
                    break 'spec;
                }
            }
        }
        if !spec_ok {
            // When falling back from MTP the last verified logits are not
            // returned by spec_step; the pending token is their greedy argmax
            // (speculation only runs for temp <= 0), so the plain loop starts
            // from it and re-syncs `logits` on its first forward.
            let mut pending_plain: Option<u32> = if fell_back { Some(pending) } else { None };
            let remaining = max_tokens.saturating_sub(produced.len());
            for step in 0..remaining {
                if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                    emit(serde_json::json!({"type": "aborted"}));
                    return;
                }
                let id: u32 = match pending_plain.take() {
                    Some(p) => p,
                    None => sample(&logits, temp, &mut rng),
                };
                if self.backend.is_eos(id) {
                    finish = "stop";
                    break;
                }
                produced.push(id);
                emit_delta_bytes(&self.backend, &produced, &mut emitted);
                emit(serde_json::json!({
                    "type": "_tick",
                    "out": produced.len(),
                    "elapsed_ms": req_start.elapsed().as_secs_f64() * 1e3,
                    "mode": "plain",
                }));
                if produced.len() % 16 == 0 {
                    self.backend.emit_telemetry();
                }
                if step + 1 == remaining {
                    finish = "length";
                    break;
                }
                if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                    emit(serde_json::json!({"type": "aborted"}));
                    return;
                }
                match self.backend.forward(sess, id as i32) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        eprintln!("[native] decode error: {e}");
                        *cached = None;
                        finish = "error";
                        break;
                    }
                }
            }
        }
        // Flush any trailing partial byte sequence once generation ends
        // (same lossy replacement as the reference decode).
        let full = self.backend.decode_bytes(&produced);
        if full.len() > emitted {
            let tail = String::from_utf8_lossy(&full[emitted..]).to_string();
            if !tail.is_empty() {
                emit(serde_json::json!({"type": "content_delta", "text": tail}));
            }
        }
        eprintln!(
            "[native] generated {} tokens in {:.2}s",
            produced.len(),
            t0.elapsed().as_secs_f32()
        );
        if let Some(line) = self.backend.stats_report() {
            eprintln!("[gpu-stats] {line}");
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                emit(serde_json::json!({"type": "_stats", "data": v}));
            }
        }
        self.backend.emit_telemetry();
        emit(serde_json::json!({"type": "final", "finish_reason": finish}));
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path = String::new();
    let mut loop_mode = false;
    let mut jsonl = false;
    let mut gpu_flag = false;
    let mut mtp_flag = false;
    let mut mtp_dir_arg: Option<String> = None;
    let mut max_seq: Option<usize> = None;
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        let (key, inline) = match a.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (a, None),
        };
        let mut next_val = |i: &mut usize| -> String {
            if let Some(v) = &inline {
                v.clone()
            } else {
                *i += 1;
                argv.get(*i).cloned().unwrap_or_default()
            }
        };
        match key {
            "-m" | "--model" => model_path = next_val(&mut i),
            "--messages-json" => {
                let _ = next_val(&mut i);
            }
            "--chat-stream-jsonl-loop" => loop_mode = true,
            "--chat-stream-jsonl" => jsonl = true,
            "--gpu" => gpu_flag = true,
            "--mtp" => mtp_flag = true,
            "--mtp-dir" => {
                let v = next_val(&mut i);
                if !v.is_empty() {
                    mtp_dir_arg = Some(v);
                }
            }
            "--stream" | "--no-stream" => {}
            "-s" | "--max-seq" => {
                if let Ok(v) = next_val(&mut i).trim().parse::<usize>() {
                    max_seq = Some(v);
                }
            }
            "--max-new-tokens" => {
                let _ = next_val(&mut i);
            }
            other => {
                if other.starts_with('-') && other != "--" {
                    // ignore unknown flags without values (Aila compat)
                }
            }
        }
        i += 1;
    }
    if model_path.is_empty() {
        model_path = std::env::var("HAOMANA_MODEL").unwrap_or_default();
    }
    let trunk = find_trunk(Path::new(&model_path));
    let ple = find_ple(&trunk);
    let want_gpu = gpu_flag
        || std::env::var("HAOMANA_GPU")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "off" | ""))
            .unwrap_or(false);
    eprintln!(
        "[native] trunk={} ple={:?} backend={}",
        trunk.display(),
        ple.as_ref().map(|p| p.display().to_string()),
        if want_gpu { "gpu" } else { "cpu" }
    );
    let t0 = Instant::now();
    // The server always passes the legacy `--mtp` flag, so in the native worker
    // MTP stays opt-in through HAOMANA_MTP=1 / HAOMANA_MTP_DIR (or --mtp-dir)
    // until speculative decode is enabled by default.
    let _ = mtp_flag;
    let mtp_dir = if let Some(d) = mtp_dir_arg {
        Some(PathBuf::from(d))
    } else {
        haomana_engine::gpu::resolve_mtp_dir(&trunk, false)
    };
    let backend = if want_gpu {
        #[cfg(windows)]
        {
            let ctx = max_seq.unwrap_or(8192);
            eprintln!("[native] gpu ctx={ctx}");
            let loaded = if let Some(dir) = mtp_dir.as_ref() {
                match haomana_engine::gpu::GpuModel::load_with_mtp(&trunk, ple.as_deref(), ctx, Some(dir), None) {
                    Ok(g) => Ok(g),
                    Err(e) => {
                        eprintln!("[native] mtp load failed ({e}); falling back to plain decode");
                        haomana_engine::gpu::GpuModel::load_with_ctx(&trunk, ple.as_deref(), ctx)
                    }
                }
            } else {
                haomana_engine::gpu::GpuModel::load_with_ctx(&trunk, ple.as_deref(), ctx)
            };
            match loaded {
                Ok(g) => Backend::Gpu(g),
                Err(e) => {
                    eprintln!("[native] gpu load failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(not(windows))]
        {
            eprintln!("[native] gpu backend unavailable on this platform");
            std::process::exit(1);
        }
    } else {
        match Model::load(&trunk, ple.as_deref()) {
            Ok(m) => Backend::Cpu(m),
            Err(e) => {
                eprintln!("[native] load failed: {e}");
                std::process::exit(1);
            }
        }
    };
    eprintln!("[native] loaded in {:.2}s", t0.elapsed().as_secs_f32());

    let abort_epoch = Arc::new(AtomicU64::new(0));
    if loop_mode || jsonl {
        emit(serde_json::json!({"type": "_ready"}));
        backend.emit_telemetry();
        let engine = Arc::new(Engine { backend, abort_epoch: abort_epoch.clone(), sess: RefCell::new(None) });
        let (tx, rx) = mpsc::channel::<Value>();
        let ae = abort_epoch.clone();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                let Ok(line) = line else { break };
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
                if v.get("abort").and_then(Value::as_bool) == Some(true) {
                    ae.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                if tx.send(v).is_err() {
                    break;
                }
            }
        });
        for req in rx {
            engine.handle(&req);
            engine.backend.emit_telemetry();
        }
    } else {
        let mut buf = String::new();
        let _ = std::io::stdin().read_to_string(&mut buf);
        if let Ok(req) = serde_json::from_str::<Value>(&buf) {
            let engine = Engine { backend, abort_epoch, sess: RefCell::new(None) };
            engine.handle(&req);
            if let Some(line) = engine.backend.stats_report() {
                eprintln!("[gpu-stats] {line}");
            }
        }
    }
}
