//! Native HaoMana engine worker: the Rust engine speaking the same stdin/stdout
//! JSONL protocol as the reference engine binary, so haomana-server (or the
//! Python server) can drive it unchanged.
//!
//!   haomana-native -m <trunk.gguf> -s <ctx> --messages-json - --chat-stream-jsonl-loop
//!
//! Events: {"type":"_ready"}, {"type":"content_delta","text":...},
//! {"type":"reasoning_delta","text":...}, {"type":"aborted"},
//! {"type":"final","finish_reason":"stop"|"length"}.

use haomana_engine::cpu::Model;
use haomana_engine::Session;
use serde_json::Value;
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

fn sample(logits: &[f32], temp: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    // engine defaults: top_k 20, top_p 0.95
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(20);
    let mx = logits[idx[0]];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - mx) / temp).exp()).collect();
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
                s.push_str(reasoning.trim());
                s.push_str(CLOSE_THINK);
                s.push_str(content.trim());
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
        s.push_str("</think>");
    }
    s
}

fn emit(v: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", v);
    let _ = out.flush();
}

struct Engine {
    model: Model,
    abort_epoch: Arc<AtomicU64>,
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
        let ids = self.model.tok.encode(&prompt);
        let t0 = Instant::now();
        let mut sess = Session::new(&self.model);
        let mut logits = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                emit(serde_json::json!({"type": "aborted"}));
                return;
            }
            match self.model.forward_token(&mut sess, id as i32) {
                Ok(l) => logits = l,
                Err(e) => {
                    eprintln!("[native] prefill error: {e}");
                    emit(serde_json::json!({"type": "final", "finish_reason": "error"}));
                    return;
                }
            }
            if i == ids.len() - 1 {
                eprintln!(
                    "[native] prompt {} tokens prefill {:.2}s pos={}",
                    ids.len(),
                    t0.elapsed().as_secs_f32(),
                    sess.pos
                );
            }
        }
        let mut rng = Rng(0x1234567);
        let mut produced: Vec<u32> = Vec::new();
        let mut emitted = 0usize;
        let mut finish = "length";
        for step in 0..max_tokens {
            if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                emit(serde_json::json!({"type": "aborted"}));
                return;
            }
            let id = sample(&logits, temp, &mut rng);
            if Some(id) == self.model.tok.eos_id || Some(id) == self.model.tok.special_id("<|im_end|>") {
                finish = "stop";
                break;
            }
            produced.push(id);
            let full = self.model.tok.decode(&produced);
            if full.len() > emitted {
                let delta = &full[emitted..];
                emit(serde_json::json!({"type": "content_delta", "text": delta}));
                emitted = full.len();
            }
            if step + 1 == max_tokens {
                finish = "length";
                break;
            }
            if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                emit(serde_json::json!({"type": "aborted"}));
                return;
            }
            match self.model.forward_token(&mut sess, id as i32) {
                Ok(l) => logits = l,
                Err(e) => {
                    eprintln!("[native] decode error: {e}");
                    finish = "error";
                    break;
                }
            }
        }
        eprintln!(
            "[native] generated {} tokens in {:.2}s",
            produced.len(),
            t0.elapsed().as_secs_f32()
        );
        emit(serde_json::json!({"type": "final", "finish_reason": finish}));
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path = String::new();
    let mut loop_mode = false;
    let mut jsonl = false;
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
            "--mtp" | "--stream" | "--no-stream" => {}
            "-s" | "--max-seq" | "--max-new-tokens" => {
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
    eprintln!(
        "[native] trunk={} ple={:?}",
        trunk.display(),
        ple.as_ref().map(|p| p.display().to_string())
    );
    let t0 = Instant::now();
    let model = match Model::load(&trunk, ple.as_deref()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[native] load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("[native] loaded in {:.2}s", t0.elapsed().as_secs_f32());

    let abort_epoch = Arc::new(AtomicU64::new(0));
    if loop_mode || jsonl {
        // Both modes stream one JSONL request per stdin line; loop mode keeps the
        // process resident and emits `_ready` for the server's readiness gate.
        if loop_mode {
            emit(serde_json::json!({"type": "_ready"}));
        } else {
            emit(serde_json::json!({"type": "_ready"}));
        }
        let engine = Arc::new(Engine { model, abort_epoch: abort_epoch.clone() });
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
        }
        // one-shot jsonl: a single request without newline may still arrive via a
        // closed stdin; handled by the same reader above (lines yields it at EOF).
    } else {
        let mut buf = String::new();
        let _ = std::io::stdin().read_to_string(&mut buf);
        if let Ok(req) = serde_json::from_str::<Value>(&buf) {
            let engine = Engine { model, abort_epoch };
            engine.handle(&req);
        }
    }
}
