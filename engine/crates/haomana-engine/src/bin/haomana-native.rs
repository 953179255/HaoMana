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

/// Matches Jinja's `| tojson` filter (`htmlsafe_json_dumps` with
/// `sort_keys=True`, Python `ensure_ascii=True` and `<`, `>`, `&`, `'` escaped).
fn json_py(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) => json_str_py(s),
        Value::Array(a) => format!("[{}]", a.iter().map(json_py).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let mut kv: Vec<(&String, &Value)> = o.iter().collect();
            kv.sort_by(|a, b| a.0.cmp(b.0));
            format!(
                "{{{}}}",
                kv.iter()
                    .map(|(k, v)| format!("{}: {}", json_str_py(k), json_py(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    }
}

fn json_str_py(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let u = c as u32;
                if u <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", u));
                } else {
                    let v = u - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff)));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Qwen4 template `effort` word (`off`, `low`, `high`, `xhigh`) from request kwargs.
fn chat_effort_from(ctk: Option<&Value>, top_effort: Option<&Value>) -> String {
    let enable_opt = ctk
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool);
    let eff_raw = ctk
        .and_then(|v| v.get("reasoning_effort"))
        .or(top_effort)
        .and_then(Value::as_str);
    let eff_norm = eff_raw.map(|e| match e.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" => "off",
        "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" | "maximum" => "xhigh",
        _ => "high",
    });
    if enable_opt == Some(false) || eff_norm == Some("off") {
        return "off".to_string();
    }
    if enable_opt == Some(true) || eff_norm.is_some() {
        return eff_norm.unwrap_or("high").to_string();
    }
    "off".to_string()
}

/// Prompt piece. `Lit` is template text, tokenized with special tokens
/// recognized (`<|im_start|>`, `<think>`, `<tool_call>`, ...). `Data` is
/// message data (user/tool text, tool arguments), tokenized with special
/// recognition disabled — exactly like the template's `allow_special=false`
/// data encoding, so message text can never inject control tokens.
enum Seg {
    Lit(String),
    Data(String),
}

impl Seg {
    fn text(&self) -> &str {
        match self {
            Seg::Lit(t) | Seg::Data(t) => t,
        }
    }
    fn text_mut(&mut self) -> &mut String {
        match self {
            Seg::Lit(t) | Seg::Data(t) => t,
        }
    }
}

fn push_seg(out: &mut Vec<Seg>, is_lit: bool, s: &str) {
    if s.is_empty() {
        return;
    }
    match (out.last_mut(), is_lit) {
        (Some(Seg::Lit(t)), true) | (Some(Seg::Data(t)), false) => t.push_str(s),
        _ => out.push(if is_lit { Seg::Lit(s.to_string()) } else { Seg::Data(s.to_string()) }),
    }
}
fn lit(out: &mut Vec<Seg>, s: &str) {
    push_seg(out, true, s);
}
fn data(out: &mut Vec<Seg>, s: &str) {
    push_seg(out, false, s);
}
fn extend_segs(out: &mut Vec<Seg>, more: Vec<Seg>) {
    for s in more {
        match s {
            Seg::Lit(t) => lit(out, &t),
            Seg::Data(t) => data(out, &t),
        }
    }
}

/// Trim leading/trailing whitespace (Jinja `| trim`) while preserving kinds.
fn trim_segs(mut v: Vec<Seg>) -> Vec<Seg> {
    loop {
        let Some(first) = v.first() else { break };
        let n = first.text().len() - first.text().trim_start().len();
        if n == 0 {
            break;
        }
        let empty = {
            let t = v[0].text_mut();
            *t = t[n..].to_string();
            t.is_empty()
        };
        if empty {
            v.remove(0);
        } else {
            break;
        }
    }
    loop {
        let Some(last) = v.last() else { break };
        let n = last.text().trim_end().len();
        if n == last.text().len() {
            break;
        }
        let empty = {
            let t = v.last_mut().unwrap().text_mut();
            t.truncate(n);
            t.is_empty()
        };
        if empty {
            v.pop();
        } else {
            break;
        }
    }
    v
}

fn render_content(v: Option<&Value>) -> Vec<Seg> {
    let mut out = Vec::new();
    match v {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => data(&mut out, s),
        Some(Value::Array(items)) => {
            for it in items {
                match it {
                    Value::String(s) => data(&mut out, s),
                    Value::Object(o) => {
                        let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
                        match ty {
                            "text" => {
                                if let Some(t) = o.get("text").and_then(Value::as_str) {
                                    data(&mut out, t);
                                }
                            }
                            "image" | "image_url" => {
                                lit(&mut out, "<|vision_start|><|image_pad|><|vision_end|>")
                            }
                            "video" | "video_url" => {
                                lit(&mut out, "<|vision_start|><|video_pad|><|vision_end|>")
                            }
                            "audio" | "audio_url" => {
                                lit(&mut out, "<|audio_start|><|audio_pad|><|audio_end|>")
                            }
                            _ => {}
                        }
                    }
                    other => data(&mut out, &json_py(other)),
                }
            }
        }
        Some(other) => data(&mut out, &json_py(other)),
    }
    out
}

fn render_reasoning(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut s = String::new();
            for it in items {
                match it {
                    Value::String(x) => s.push_str(x),
                    Value::Object(o) => {
                        let ty = o.get("type").and_then(Value::as_str);
                        if ty.is_none() || ty == Some("text") {
                            if let Some(t) = o.get("text").and_then(Value::as_str) {
                                s.push_str(t);
                            }
                        } else {
                            s.push_str(&json_py(it));
                        }
                    }
                    other => s.push_str(&json_py(other)),
                }
            }
            s
        }
        Some(other) => json_py(other),
    }
}

fn render_tools(tools: &[Value], out: &mut Vec<Seg>) {
    lit(
        out,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let Some(o) = tool.as_object() else { continue };
        let norm = if o.get("type").and_then(Value::as_str) == Some("function") && o.contains_key("function") {
            tool.clone()
        } else if let Some(f) = o.get("function") {
            serde_json::json!({"type": "function", "function": f.clone()})
        } else {
            serde_json::json!({"type": "function", "function": tool.clone()})
        };
        data(out, &json_py(&norm));
        lit(out, "\n");
    }
    lit(
        out,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
}

fn render_tool_calls(calls: &[Value], out: &mut Vec<Seg>) {
    for call in calls {
        let f = call.get("function");
        let (name, args) = if f.map(Value::is_object).unwrap_or(false) {
            let f = f.unwrap();
            (
                f.get("name").and_then(Value::as_str).unwrap_or(""),
                f.get("arguments"),
            )
        } else {
            (
                call.get("name").and_then(Value::as_str).unwrap_or(""),
                call.get("arguments"),
            )
        };
        lit(out, "<tool_call>\n<function=");
        data(out, name);
        lit(out, ">\n");
        // OpenAI sends `arguments` as a JSON string; the template expects a dict.
        let parsed_args: Option<Value> = match args {
            Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok().filter(Value::is_object),
            Some(v) if v.is_object() => Some(v.clone()),
            _ => None,
        };
        if let Some(Value::Object(o)) = parsed_args {
            for (k, v) in &o {
                lit(out, "<parameter=");
                data(out, k);
                lit(out, ">\n");
                match v {
                    Value::String(s) => data(out, s),
                    other => data(out, &json_py(other)),
                }
                lit(out, "\n</parameter>\n");
            }
        }
        lit(out, "</function>\n</tool_call>");
    }
}

/// Template tool-result ordering: consecutive text-only tool messages are
/// sorted by their position in the preceding assistant's `tool_calls` ids when
/// every `tool_call_id` resolves; otherwise the original order is kept.
fn order_messages(msgs: &[Value]) -> Vec<Value> {
    fn flush(out: &mut Vec<Value>, pending: &mut Vec<(Option<usize>, Value)>, unresolved: bool) {
        if !unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, m) in pending.drain(..) {
            out.push(m);
        }
    }
    let mut out: Vec<Value> = Vec::new();
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, Value)> = Vec::new();
    let mut unresolved = false;
    for m in msgs.iter().chain(std::iter::once(&Value::Null)) {
        let is_tool = m.get("role").and_then(Value::as_str) == Some("tool");
        if !is_tool {
            flush(&mut out, &mut pending, unresolved);
            unresolved = false;
            if m.is_null() {
                continue;
            }
            if m.get("role").and_then(Value::as_str) == Some("assistant") {
                call_ids.clear();
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    for c in tcs {
                        if let Some(id) = c.get("id").filter(|v| !v.is_null()) {
                            let s = match id {
                                Value::String(s) => s.clone(),
                                other => json_py(other),
                            };
                            call_ids.push(s);
                        }
                    }
                }
            }
            out.push(m.clone());
        } else {
            let cid = m.get("tool_call_id").and_then(|v| {
                if v.is_null() {
                    None
                } else {
                    Some(match v {
                        Value::String(s) => s.clone(),
                        other => json_py(other),
                    })
                }
            });
            let pos = cid.as_ref().and_then(|c| call_ids.iter().position(|x| x == c));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m.clone()));
        }
    }
    out
}

/// Qwen4 chat template (mirrors the `tokenizer.chat_template` GGUF metadata):
/// reasoning-effort system header, tools block, message rendering (including
/// assistant `tool_calls` and `tool` results) and the generation prompt.
fn render_chat(msgs: &[Value], tools: &[Value], effort: &str) -> Vec<Seg> {
    let mut out: Vec<Seg> = Vec::new();
    lit(&mut out, "<|im_start|>system\n");
    data(&mut out, &format!("Reasoning effort is set to {effort}."));
    if !tools.is_empty() {
        lit(&mut out, "\n\n");
        render_tools(tools, &mut out);
    }
    lit(&mut out, "<|im_end|>\n");

    for m in &order_messages(msgs) {
        let role_raw = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let role = if role_raw == "developer" { "system" } else { role_raw };
        match role {
            "system" | "user" => {
                lit(&mut out, "<|im_start|>");
                lit(&mut out, role);
                lit(&mut out, "\n");
                extend_segs(&mut out, render_content(m.get("content")));
                lit(&mut out, "<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if m.get("reasoning_content").map(|v| !v.is_null()).unwrap_or(false) {
                    render_reasoning(m.get("reasoning_content"))
                } else if m.get("reasoning").map(|v| !v.is_null()).unwrap_or(false) {
                    render_reasoning(m.get("reasoning"))
                } else {
                    String::new()
                };
                let reasoning = reasoning.trim().to_string();
                let content = trim_segs(render_content(m.get("content")));
                lit(&mut out, "<|im_start|>assistant\n");
                lit(&mut out, "<think>");
                data(&mut out, &reasoning);
                lit(&mut out, "</think>");
                extend_segs(&mut out, content);
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    if !tcs.is_empty() {
                        render_tool_calls(tcs, &mut out);
                    }
                }
                lit(&mut out, "<|im_end|>\n");
            }
            "tool" => {
                lit(&mut out, "<|im_start|>tool\n");
                extend_segs(&mut out, render_content(m.get("content")));
                lit(&mut out, "\n<|im_end|>\n");
            }
            _ => {}
        }
    }
    lit(&mut out, "<|im_start|>assistant\n");
    lit(&mut out, "<think>");
    if effort == "off" {
        lit(&mut out, "</think>");
    }
    out
}

fn encode_segs_tok(tok: &haomana_gguf::tokenizer::Tokenizer, segs: &[Seg]) -> Vec<i32> {
    let mut ids: Vec<i32> = Vec::new();
    for s in segs {
        let toks = match s {
            Seg::Lit(t) => tok.encode(t),
            Seg::Data(t) => tok.encode_plain(t),
        };
        ids.extend(toks.into_iter().map(|v| v as i32));
    }
    ids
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
    fn spec_step(&self, s: &mut Session, pending: i32) -> Result<(Vec<i32>, i32, bool), String> {
        match self {
            Backend::Cpu(_) => Err("spec unavailable".into()),
            #[cfg(windows)]
            Backend::Gpu(g) => {
                let out = g.spec_step(s, pending)?;
                Ok((out.emitted, out.next_token, out.fallback))
            }
        }
    }
    fn set_mtp_plain_ref_ms(&self, ms: f64) {
        #[cfg(windows)]
        if let Backend::Gpu(g) = self {
            g.set_mtp_plain_ref_ms(ms);
        }
    }
    /// Load the deferred MTP draft layer on demand (first greedy request).
    fn enable_mtp(&mut self, dir: &std::path::Path) -> Result<(), String> {
        match self {
            Backend::Cpu(_) => Err("MTP requires the GPU backend".into()),
            #[cfg(windows)]
            Backend::Gpu(g) => g.enable_mtp(dir),
        }
    }
    fn tokenizer(&self) -> &haomana_gguf::tokenizer::Tokenizer {
        match self {
            Backend::Cpu(m) => &m.tok,
            #[cfg(windows)]
            Backend::Gpu(g) => &g.model.tok,
        }
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer().encode(text)
    }
    /// Tokenize message data with special-token recognition disabled.
    fn tokenize_plain(&self, text: &str) -> Vec<u32> {
        self.tokenizer().encode_plain(text)
    }
    fn encode_segs(&self, segs: &[Seg]) -> Vec<i32> {
        encode_segs_tok(self.tokenizer(), segs)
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
    /// Draft directory configured at launch; consumed by the first greedy
    /// request that turns MTP on (lazy load, see `enable_mtp`).
    pending_mtp: Option<std::path::PathBuf>,
}

impl Engine {
    fn handle(&mut self, req: &Value) {
        let start_epoch = self.abort_epoch.load(Ordering::SeqCst);
        let msgs = req.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
        let max_tokens = req.get("max_tokens").and_then(Value::as_u64).unwrap_or(512) as usize;
        let temp = req.get("temperature").and_then(Value::as_f64).unwrap_or(0.7) as f32;
        // Lazy MTP: the draft layer is only loaded when a greedy request can
        // actually use it. Sampled requests (the server default 0.7) never
        // trigger the load and keep the ~600 extra expert-cache slots.
        if temp <= 0.0 {
            if let Some(dir) = self.pending_mtp.take() {
                match self.backend.enable_mtp(&dir) {
                    Ok(()) => {}
                    Err(e) => {
                        eprintln!("[native] lazy MTP load failed ({e}); using plain decode");
                    }
                }
            }
        }
        let tools: Vec<Value> = req
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let effort = chat_effort_from(req.get("chat_template_kwargs"), req.get("reasoning_effort"));

        let prompt_segs = render_chat(&msgs, &tools, &effort);
        let ids: Vec<i32> = self.backend.encode_segs(&prompt_segs);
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
        // Throughput-adaptive speculation: run the first 4 greedy tokens plain
        // (they are real output tokens, so nothing is wasted) to measure this
        // prompt's plain ms/token, then run MTP and fall back permanently once
        // MTP's rolling ms/tok stays above that baseline. `HAOMANA_MTP_ADAPTIVE=0`
        // disables both calibration and the throughput fallback.
        let adaptive = std::env::var("HAOMANA_MTP_ADAPTIVE").ok().as_deref() != Some("0");
        let mut pending = sample(&logits, temp, &mut rng);
        let mut plain_base_ms = 0.0f64;
        if spec_ok && adaptive && max_tokens >= 32 {
            let mut fwd_ms: Vec<f64> = Vec::with_capacity(4);
            let mut cal_ok = true;
            for _ in 0..4 {
                if self.abort_epoch.load(Ordering::SeqCst) != start_epoch {
                    emit(serde_json::json!({"type": "aborted"}));
                    return;
                }
                let id = sample(&logits, temp, &mut rng);
                if self.backend.is_eos(id) {
                    finish = "stop";
                    cal_ok = false;
                    break;
                }
                produced.push(id);
                emit_delta_bytes(&self.backend, &produced, &mut emitted);
                if produced.len() >= max_tokens {
                    finish = "length";
                    cal_ok = false;
                    break;
                }
                let tf = Instant::now();
                match self.backend.forward(sess, id as i32) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        eprintln!("[native] baseline decode error: {e}");
                        finish = "error";
                        cal_ok = false;
                        break;
                    }
                }
                fwd_ms.push(tf.elapsed().as_secs_f64() * 1e3);
            }
            if cal_ok && !fwd_ms.is_empty() {
                plain_base_ms = fwd_ms.iter().sum::<f64>() / fwd_ms.len() as f64;
                pending = sample(&logits, temp, &mut rng);
            } else {
                spec_ok = false;
            }
        }
        if spec_ok {
            if let Err(e) = self.backend.spec_begin(sess) {
                eprintln!("[native] spec_begin unavailable: {e}");
                spec_ok = false;
            } else if plain_base_ms > 0.0 {
                self.backend.set_mtp_plain_ref_ms(plain_base_ms);
            }
        }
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
                // Switch to plain decode when the throughput guard flags MTP as
                // slower than plain, or when draft acceptance collapses below 55%.
                if adaptive
                    && (out.2
                        || (spec_rounds >= 8
                            && spec_acc * 100 < spec_dr * 55
                            && produced.len() + 8 < max_tokens))
                {
                    eprintln!(
                        "[native] mtp underperforms plain (fallback flag={}, acceptance {:.2}); falling back to plain decode",
                        out.2,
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
        emit(serde_json::json!({
            "type": "final",
            "finish_reason": finish,
            "prompt_tokens": ids.len(),
            "completion_tokens": produced.len(),
        }));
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
    let mut render_json: Option<String> = None;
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
            // Debug/verification: render the chat prompt for a request JSON
            // (file path or "-" for stdin) and exit without loading weights.
            "--render-chat-json" => {
                render_json = Some(next_val(&mut i));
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
    if let Some(spec) = render_json {
        let g = haomana_gguf::Gguf::open(&trunk).unwrap_or_else(|e| {
            eprintln!("open trunk: {e}");
            std::process::exit(1);
        });
        let tok = haomana_gguf::tokenizer::Tokenizer::from_gguf(&g).unwrap_or_else(|e| {
            eprintln!("tokenizer: {e}");
            std::process::exit(1);
        });
        let raw = if spec == "-" {
            let mut s = String::new();
            let _ = std::io::stdin().read_to_string(&mut s);
            s
        } else {
            std::fs::read_to_string(&spec).unwrap_or_else(|e| {
                eprintln!("read {spec}: {e}");
                std::process::exit(1);
            })
        };
        let req: Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
            eprintln!("bad json: {e}");
            std::process::exit(1);
        });
        let msgs = req.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
        let tools = req.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
        let effort = chat_effort_from(req.get("chat_template_kwargs"), req.get("reasoning_effort"));
        let segs = render_chat(&msgs, &tools, &effort);
        let ids = encode_segs_tok(&tok, &segs);
        let mut text = String::new();
        for s in &segs {
            match s {
                Seg::Lit(t) | Seg::Data(t) => text.push_str(t),
            }
        }
        println!("{text}");
        eprintln!("[render] {} tokens", ids.len());
        if req.get("_ids").and_then(Value::as_bool).unwrap_or(false) {
            let line: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            println!("{}", line.join(","));
        }
        return;
    }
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
    // MTP draft layer (when configured) is loaded lazily on the first greedy
    // request (`temperature <= 0`), never at startup: sampled requests (the
    // server default is 0.7) do not use it, so the ~1 GiB draft layer no
    // longer takes ~600 expert-cache slots for nothing.
    let mut pending_mtp: Option<PathBuf> = None;
    let backend = if want_gpu {
        #[cfg(windows)]
        {
            let ctx = max_seq.unwrap_or(8192);
            eprintln!("[native] gpu ctx={ctx}");
            if let Some(dir) = mtp_dir.as_ref() {
                let auto_skip = ctx >= 16384
                    && std::env::var("HAOMANA_MTP_AUTOSKIP")
                        .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                        .unwrap_or(false);
                if auto_skip {
                    eprintln!(
                        "[native] MTP auto-skipped at ctx {ctx} (HAOMANA_MTP_AUTOSKIP=1)"
                    );
                } else {
                    eprintln!(
                        "[native] MTP configured ({}); draft layer loads lazily on the first greedy request",
                        dir.display()
                    );
                    pending_mtp = Some(dir.clone());
                }
            }
            let loaded =
                haomana_engine::gpu::GpuModel::load_with_ctx_deferred_mtp(&trunk, ple.as_deref(), ctx);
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
        let mut engine = Engine { backend, abort_epoch: abort_epoch.clone(), sess: RefCell::new(None), pending_mtp };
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
            let mut engine = Engine { backend, abort_epoch, sess: RefCell::new(None), pending_mtp };
            engine.handle(&req);
            if let Some(line) = engine.backend.stats_report() {
                eprintln!("[gpu-stats] {line}");
            }
        }
    }
}
