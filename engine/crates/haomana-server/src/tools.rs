//! Qwen4 tool-call parsing and streaming filter (with schema-aware coercion,
//! tool-name aliases, and drifted-format recovery).
//!
//! Primary template format:
//!
//! ```text
//! <tool_call>
//! <function=bash>
//! <parameter=command>
//! ls -la
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Also accepted (model drift seen in real agent sessions):
//! - `<tool_call>{"name": "bash", "arguments": {...}}</tool_call>`
//! - multiple `<function=...>` blocks inside one `<tool_call>`
//! - `<function=T>{"arg": 1}</function>` (JSON args directly inside function)
//! - missing `</tool_call>` or `</function>` when the next block still parses
//! - bare line-leading `<function=...>` for a declared tool
//! - tool-name aliases (`ns.tool` written as `ns__tool`/`ns_tool`, MCP `__`→`_`
//!   flattening, `tools.`/`functions.` prefixes, etc.)

use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";
const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ToolCall {
    pub fn to_openai(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }

    pub fn to_delta(&self, index: usize) -> Value {
        json!({
            "index": index,
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }
}

fn new_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut s = String::from("call_");
    for _ in 0..3 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        s.push_str(&format!("{x:016x}"));
    }
    s
}

fn tool_fn_obj(t: &Value) -> &Value {
    if let Some(f) = t.get("function") {
        if f.is_object() {
            return f;
        }
    }
    t
}

fn collect_declared_type(prop: &Value, depth: usize) -> Option<Value> {
    if depth > 8 || !prop.is_object() {
        return None;
    }
    if let Some(t) = prop.get("type") {
        return Some(t.clone());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = prop.get(key).and_then(Value::as_array) {
            let mut types: Vec<Value> = Vec::new();
            for b in arr {
                if let Some(bt) = collect_declared_type(b, depth + 1) {
                    match bt {
                        Value::Array(a) => {
                            for x in a {
                                if !types.contains(&x) {
                                    types.push(x);
                                }
                            }
                        }
                        other => {
                            if !types.contains(&other) {
                                types.push(other);
                            }
                        }
                    }
                }
            }
            if types.len() == 1 {
                return types.pop();
            }
            if !types.is_empty() {
                return Some(Value::Array(types));
            }
        }
    }
    None
}

fn type_has(t: &Option<Value>, kind: &str) -> bool {
    match t {
        Some(Value::String(s)) => s == kind,
        Some(Value::Array(a)) => a.iter().any(|v| v.as_str() == Some(kind)),
        _ => false,
    }
}

#[derive(Debug, Clone, Default)]
pub struct ToolSchemas {
    pub names: Vec<String>,
    pub schemas: HashMap<String, Value>, // declared tool name -> function schema object
    pub props: HashMap<String, Map<String, Value>>, // name -> parameters.properties
    pub aliases: HashMap<String, String>,
}

impl ToolSchemas {
    pub fn from_tools(tools: &[Value]) -> Self {
        let mut ts = ToolSchemas::default();
        for t in tools {
            let f = tool_fn_obj(t);
            let name = match f.get("name").and_then(Value::as_str) {
                Some(n) if !n.is_empty() => n.to_string(),
                _ => continue,
            };
            let schema = f.clone();
            let props = schema
                .get("parameters")
                .or_else(|| schema.get("input_schema"))
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if !ts.names.contains(&name) {
                ts.names.push(name.clone());
            }
            ts.props.entry(name.clone()).or_insert(props);
            ts.schemas.entry(name).or_insert(schema);
        }
        ts.build_aliases();
        ts
    }

    fn build_aliases(&mut self) {
        let declared: HashSet<&str> = self.names.iter().map(|s| s.as_str()).collect();
        let mut map: HashMap<String, HashSet<String>> = HashMap::new();
        let mut add = |alias: String, real: &str, map: &mut HashMap<String, HashSet<String>>| {
            if alias.is_empty() || alias == real {
                return;
            }
            map.entry(alias).or_default().insert(real.to_string());
        };
        for name in &self.names {
            if let Some((ns, member)) = name.rsplit_once('.') {
                for a in [
                    format!("{ns}__{member}"),
                    format!("{ns}={member}"),
                    format!("{ns}_{member}"),
                    member.to_string(),
                ] {
                    add(a, name, &mut map);
                }
            }
            if name.contains("__") {
                add(name.replace("__", "_"), name, &mut map);
                if let Some((_, last)) = name.rsplit_once("__") {
                    if !last.is_empty() {
                        add(last.to_string(), name, &mut map);
                    }
                }
            }
            for p in ["tools.", "functions.", "default_api."] {
                add(format!("{p}{name}"), name, &mut map);
            }
            if let Some(rest) = name.strip_prefix("mcp__") {
                if rest.contains("__") {
                    add(rest.to_string(), name, &mut map);
                }
                if let Some((_, last)) = rest.rsplit_once("__") {
                    add(format!("mcp__{last}"), name, &mut map);
                }
            } else {
                add(format!("mcp__{name}"), name, &mut map);
            }
        }
        for (alias, reals) in map {
            if reals.len() == 1 && !declared.contains(alias.as_str()) {
                if let Some(real) = reals.into_iter().next() {
                    self.aliases.insert(alias, real);
                }
            }
        }
    }

    pub fn is_declared(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    pub fn resolve_name(&self, raw: &str) -> String {
        let n = raw.trim();
        if self.is_declared(n) {
            return n.to_string();
        }
        if let Some(r) = self.aliases.get(n) {
            return r.clone();
        }
        n.to_string()
    }

    fn param_declared(&self, tool: &str, pname: &str) -> (bool, Option<Value>) {
        let Some(props) = self.props.get(tool) else {
            return (false, None);
        };
        match props.get(pname) {
            Some(p) => (true, collect_declared_type(p, 0)),
            None => (false, None),
        }
    }
}

fn is_numeric_decl(declared: &Option<Value>) -> bool {
    type_has(declared, "integer") || type_has(declared, "number")
}

/// Coerce a `<parameter>` text value according to the tool's declared parameter type.
/// Returns `None` when the parameter should be omitted (empty placeholder for a non-nullable scalar).
fn coerce_param(raw: &str, declared: &Option<Value>) -> Option<Value> {
    if type_has(declared, "string") && !type_has(declared, "array") && !type_has(declared, "object") {
        let all_string = match declared.as_ref().and_then(Value::as_array) {
            Some(a) => a.iter().all(|x| x.as_str() == Some("string")),
            None => true,
        };
        if all_string {
            // Pure string declaration: NEVER convert "true"/"123" into bool/number.
            return Some(Value::String(raw.to_string()));
        }
    }
    if type_has(declared, "string") {
        // Union including string: only coerce when the raw clearly parses as the other kind.
        let s = raw.trim();
        if type_has(declared, "boolean") && (s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("false")) {
            return Some(Value::Bool(s.eq_ignore_ascii_case("true")));
        }
        if is_numeric_decl(declared) {
            if let Ok(n) = s.parse::<i64>() {
                return Some(Value::Number(n.into()));
            }
            if let Ok(n) = s.parse::<f64>() {
                return n.to_string().parse::<serde_json::Number>().ok().map(Value::Number);
            }
        }
        return Some(Value::String(raw.to_string()));
    }
    if declared.is_some() {
        if type_has(declared, "boolean") {
            if raw.trim().eq_ignore_ascii_case("true") {
                return Some(Value::Bool(true));
            }
            if raw.trim().eq_ignore_ascii_case("false") {
                return Some(Value::Bool(false));
            }
        }
        let s = raw.trim();
        if !type_has(declared, "string") && (s.is_empty() || s.eq_ignore_ascii_case("null") || s.eq_ignore_ascii_case("none")) {
            return if type_has(declared, "null") { Some(Value::Null) } else { None };
        }
        if is_numeric_decl(declared) {
            if let Ok(n) = s.parse::<i64>() {
                return Some(Value::Number(n.into()));
            }
            if let Ok(n) = s.parse::<f64>() {
                if n.is_finite() {
                    if let Some(num) = serde_json::Number::from_f64(n) {
                        return Some(Value::Number(num));
                    }
                }
            }
        }
        if let Ok(v) = serde_json::from_str::<Value>(s) {
            if (type_has(declared, "array") || type_has(declared, "object")) && v.is_string() {
                let inner = v.as_str().unwrap_or("");
                if inner.trim_start().starts_with('[') || inner.trim_start().starts_with('{') {
                    if let Ok(v2) = serde_json::from_str::<Value>(inner) {
                        return Some(v2);
                    }
                }
            }
            return Some(v);
        }
        return Some(Value::String(raw.to_string()));
    }
    // No schema info: legacy JSON-first fallback, string fallback when not JSON.
    serde_json::from_str::<Value>(raw.trim()).ok().or_else(|| Some(Value::String(raw.to_string())))
}

/// Extract the first balanced `{...}` JSON object from `s` (string-literal aware).
fn extract_first_json_object(s: &str) -> Option<Value> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for i in start..bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str::<Value>(&s[start..=i]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_params_into(chunk: &str, tool_name: &str, schemas: &ToolSchemas, args: &mut Map<String, Value>) {
    let mut p = 0usize;
    while let Some(rel) = chunk[p..].find(PARAM_OPEN) {
        let s = p + rel + PARAM_OPEN.len();
        let Some(gt2) = chunk[s..].find('>') else { break };
        let pname = chunk[s..s + gt2].trim().to_string();
        let vstart = s + gt2 + 1;
        // Value ends at </parameter>, else at next <parameter= (recovery), else chunk end.
        let close_rel = chunk[vstart..].find(PARAM_CLOSE).map(|r| (r, PARAM_CLOSE.len()));
        let (end, adv) = match close_rel {
            Some((r, clen)) => (vstart + r, vstart + r + clen),
            None => match chunk[vstart..].find(PARAM_OPEN) {
                Some(r2) => (vstart + r2, vstart + r2),
                None => (chunk.len(), chunk.len()),
            },
        };
        let _ = adv;
        let mut raw = &chunk[vstart..end];
        if let Some(r) = raw.strip_prefix('\n') {
            raw = r;
        }
        if let Some(r) = raw.strip_suffix('\n') {
            raw = r;
        }
        if !pname.is_empty() {
            let (_, decl) = schemas.param_declared(tool_name, &pname);
            if let Some(v) = coerce_param(raw, &decl) {
                args.insert(pname, v);
            }
        }
        p = adv.max(vstart);
    }
}

fn parse_json_args_into(chunk: &str, args: &mut Map<String, Value>) -> bool {
    if let Some(Value::Object(o)) = extract_first_json_object(chunk) {
        for (k, v) in o {
            args.insert(k, v);
        }
        return true;
    }
    false
}

/// Parse one block's body (inside `<tool_call>...</tool_call>`, or starting at
/// `<function=`). Returns all parsed calls found in it.
fn parse_body_blocks(body: &str, schemas: &ToolSchemas) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let b = body.trim();
    if b.contains(FUNC_OPEN) {
        let mut search = 0usize;
        while let Some(rel) = b[search..].find(FUNC_OPEN) {
            let fstart = search + rel;
            let after_eq = fstart + FUNC_OPEN.len();
            let Some(gt_rel) = b[after_eq..].find('>') else { break };
            let name = b[after_eq..after_eq + gt_rel].trim().to_string();
            let rest_start = after_eq + gt_rel + 1;
            let rest = &b[rest_start..];
            // End at </function>, or at a following <function= (missing close tag recovery).
            let close_pos = rest.find(FUNC_CLOSE);
            let next_f = rest.find(FUNC_OPEN);
            let (end, next_search) = match (close_pos, next_f) {
                (Some(cp), Some(np)) if np < cp => (np, rest_start + np),
                (Some(cp), _) => (cp, rest_start + cp + FUNC_CLOSE.len()),
                (None, Some(np)) => (np, rest_start + np),
                (None, None) => (rest.len(), b.len()),
            };
            let chunk = &rest[..end];
            let rname = schemas.resolve_name(&name);
            let mut args = Map::new();
            if !name.is_empty() && chunk.contains(PARAM_OPEN) {
                parse_params_into(chunk, &rname, schemas, &mut args);
            } else if !name.is_empty() {
                let _ = parse_json_args_into(chunk, &mut args);
            }
            // Unwrap single `<parameter=arguments>` object when the tool has no
            // parameter named "arguments" of its own.
            if args.len() == 1 {
                if let Some(Value::Object(inner)) = args.get("arguments").cloned() {
                    let has_own = schemas
                        .props
                        .get(&rname)
                        .map_or(false, |m| m.contains_key("arguments"));
                    if !has_own {
                        args = inner;
                    }
                }
            }
            let complete = close_pos.is_some() || !args.is_empty();
            if !name.is_empty() && complete {
                out.push(ToolCall {
                    id: new_call_id(),
                    name: rname,
                    arguments: serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into()),
                });
            }
            search = next_search.max(after_eq + gt_rel + 1);
            if next_search == rest_start + rest.len() {
                break;
            }
        }
    } else if b.starts_with('{') || b.starts_with('[') {
        if let Ok(v) = serde_json::from_str::<Value>(b) {
            let items: Vec<Value> = match v {
                Value::Array(a) => a,
                Value::Object(o) => vec![Value::Object(o)],
                _ => Vec::new(),
            };
            for it in items {
                let name = it.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                if name.is_empty() {
                    continue;
                }
                let raw_args = it.get("arguments").or_else(|| it.get("parameters"));
                let argstr = match raw_args {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    None => "{}".to_string(),
                };
                out.push(ToolCall {
                    id: new_call_id(),
                    name: schemas.resolve_name(&name),
                    arguments: argstr,
                });
            }
        } else if let Some(Value::Object(_)) = extract_first_json_object(b) {
            if let Some(o @ Value::Object(_)) = extract_first_json_object(b) {
                let name = o.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                if !name.is_empty() {
                    let raw_args = o.get("arguments").or_else(|| o.get("parameters"));
                    let argstr = match raw_args {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                        None => "{}".to_string(),
                    };
                    out.push(ToolCall {
                        id: new_call_id(),
                        name: schemas.resolve_name(&name),
                        arguments: argstr,
                    });
                }
            }
        }
    }
    out
}

/// Recover bare line-leading `<function=...>` calls for declared tools only
/// (avoids misfiring on prose/code that merely mentions tags).
fn parse_bare_calls(seg: &str, schemas: &ToolSchemas, calls: &mut Vec<ToolCall>) -> String {
    if schemas.names.is_empty() || !seg.contains(FUNC_OPEN) {
        return seg.to_string();
    }
    let mut out = String::new();
    let mut pos = 0usize;
    while let Some(rel) = seg[pos..].find(FUNC_OPEN) {
        let start = pos + rel;
        let line_start = seg[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let prefix_ws = seg[line_start..start].chars().all(|c| c == ' ' || c == '\t');
        let after = &seg[start..];
        let end_rel = after.find(FUNC_CLOSE).map(|i| i + FUNC_CLOSE.len());
        let name_end = after.find('>').unwrap_or(0);
        let raw_name = if name_end >= FUNC_OPEN.len() {
            after[FUNC_OPEN.len()..name_end].trim()
        } else {
            ""
        };
        let resolved = schemas.resolve_name(raw_name);
        if prefix_ws && !raw_name.is_empty() && schemas.is_declared(&resolved) && end_rel.is_some() {
            let end = start + end_rel.unwrap();
            out.push_str(&seg[pos..line_start]);
            let body = &seg[start + FUNC_OPEN.len()..end - FUNC_CLOSE.len()];
            calls.extend(parse_body_blocks(&format!("{FUNC_OPEN}{body}{FUNC_CLOSE}"), schemas));
            pos = end;
            continue;
        }
        out.push_str(&seg[pos..start + FUNC_OPEN.len()]);
        pos = start + FUNC_OPEN.len();
    }
    out.push_str(&seg[pos..]);
    out
}

pub fn parse_tool_calls(text: &str, schemas: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let mut out = String::new();
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find(OPEN) {
        let start = pos + rel;
        let body_start = start + OPEN.len();
        out.push_str(&parse_bare_calls(&text[pos..start], schemas, &mut calls));
        match text[body_start..].find(CLOSE) {
            Some(rel_end) => {
                let end = body_start + rel_end;
                calls.extend(parse_body_blocks(&text[body_start..end], schemas));
                pos = end + CLOSE.len();
            }
            None => {
                // Unterminated trailing <tool_call>: try to salvage complete calls
                // inside it (model sometimes stops at <|im_end|> without closing).
                let tail_calls = parse_body_blocks(&text[body_start..], schemas);
                if tail_calls.is_empty() {
                    out.push_str(&text[start..]);
                } else {
                    calls.extend(tail_calls);
                }
                pos = text.len();
                break;
            }
        }
    }
    out.push_str(&parse_bare_calls(&text[pos..], schemas, &mut calls));
    (out.trim().to_string(), calls)
}

/// Length of the longest suffix of `hay` that is a proper prefix of `OPEN`.
fn partial_prefix(hay: &str, tag: &str) -> usize {
    let max = tag.len() - 1;
    let n = hay.len().min(max);
    for k in (1..=n).rev() {
        let cut = hay.len() - k;
        if !hay.is_char_boundary(cut) {
            continue;
        }
        if hay.as_bytes()[cut..] == tag.as_bytes()[..k] {
            return k;
        }
    }
    0
}

pub struct ToolStream {
    enabled: bool,
    schemas: ToolSchemas,
    acc: String,
    emitted: usize,
    in_tool: bool,
    calls: Vec<ToolCall>,
    started: bool,
}

impl ToolStream {
    pub fn new(enabled: bool, schemas: ToolSchemas) -> Self {
        ToolStream {
            enabled,
            schemas,
            acc: String::new(),
            emitted: 0,
            in_tool: false,
            calls: Vec::new(),
            started: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> String {
        self.acc.push_str(delta);
        if !self.enabled {
            let out = self.acc[self.emitted..].to_string();
            self.emitted = self.acc.len();
            return out;
        }
        let mut out = String::new();
        loop {
            if self.in_tool {
                if let Some(rel) = self.acc[self.emitted..].find(CLOSE) {
                    let end = self.emitted + rel;
                    self.calls.extend(parse_body_blocks(&self.acc[self.emitted..end], &self.schemas));
                    self.emitted = end + CLOSE.len();
                    self.in_tool = false;
                    continue;
                }
                return out;
            }
            let hay = &self.acc[self.emitted..];
            if let Some(rel) = hay.find(OPEN) {
                let mut text = &hay[..rel];
                if !self.started {
                    text = text.trim_start();
                }
                if !text.is_empty() {
                    out.push_str(text);
                    self.started = true;
                }
                self.emitted += rel + OPEN.len();
                self.in_tool = true;
                continue;
            }
            let keep = partial_prefix(hay, OPEN);
            let safe = hay.len() - keep;
            if safe > 0 {
                let mut text = &hay[..safe];
                if !self.started {
                    text = text.trim_start();
                }
                if !text.is_empty() {
                    out.push_str(text);
                    self.started = true;
                }
                self.emitted += safe;
            }
            return out;
        }
    }

    pub fn finish(&mut self, finish: &str) -> (String, Vec<ToolCall>) {
        if !self.enabled {
            let tail = self.acc[self.emitted..].to_string();
            self.emitted = self.acc.len();
            return (tail, Vec::new());
        }
        if self.in_tool {
            let tail_body = &self.acc[self.emitted..];
            self.emitted = self.acc.len();
            self.in_tool = false;
            if finish == "stop" || finish == "length" {
                let salvaged = parse_body_blocks(tail_body, &self.schemas);
                if !salvaged.is_empty() {
                    self.calls.extend(salvaged);
                    let out = std::mem::take(&mut self.calls);
                    return (String::new(), out);
                }
            }
            self.calls.clear();
            let mut tail = String::from(OPEN);
            tail.push_str(tail_body);
            return (tail, Vec::new());
        }
        let tail = self.acc[self.emitted..].to_string();
        self.emitted = self.acc.len();
        if finish != "stop" && finish != "length" {
            self.calls.clear();
            return (tail, Vec::new());
        }
        let mut calls = Vec::new();
        let clean_tail = parse_bare_calls(&tail, &self.schemas, &mut calls);
        self.calls.extend(calls);
        (clean_tail, std::mem::take(&mut self.calls))
    }
}

/// Splits engine `content_delta` into reasoning text and answer text when
/// thinking is enabled (engine prefills `<think>` without `</think>`).
pub struct ThinkFilter {
    enabled: bool,
    in_reasoning: bool,
    strip_lead_nl: bool,
    buf: String,
}

impl ThinkFilter {
    pub fn new(enabled: bool) -> Self {
        ThinkFilter {
            enabled,
            in_reasoning: enabled,
            strip_lead_nl: false,
            buf: String::new(),
        }
    }

    /// Returns `(reasoning_text, answer_text)`.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        if !self.enabled {
            return (String::new(), delta.to_string());
        }
        self.buf.push_str(delta);
        let mut r_out = String::new();
        let mut c_out = String::new();
        loop {
            if self.in_reasoning {
                if let Some(i) = self.buf.find("</think>") {
                    r_out.push_str(&self.buf[..i]);
                    self.buf.drain(..i + "</think>".len());
                    self.in_reasoning = false;
                    self.strip_lead_nl = true;
                    continue;
                }
                let keep = partial_prefix(&self.buf, "</think>");
                let safe = self.buf.len() - keep;
                if safe > 0 {
                    r_out.push_str(&self.buf[..safe]);
                    self.buf.drain(..safe);
                }
                break;
            } else {
                if self.strip_lead_nl {
                    let trimmed = self.buf.trim_start_matches('\n');
                    let removed = trimmed.len() != self.buf.len();
                    if trimmed.is_empty() {
                        self.buf.clear();
                        // Keep waiting for first non-newline content chunk.
                        let _ = removed;
                        break;
                    }
                    self.buf = trimmed.to_string();
                    self.strip_lead_nl = false;
                }
                c_out.push_str(&self.buf);
                self.buf.clear();
                break;
            }
        }
        (r_out, c_out)
    }

    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        if self.in_reasoning {
            let r = std::mem::take(&mut self.buf);
            (r, String::new())
        } else {
            let c = std::mem::take(&mut self.buf);
            (String::new(), c.trim_start_matches('\n').to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "好的，我来查一下。\n<tool_call>\n<function=bash>\n<parameter=command>\ncurl -s \"https://wttr.in/Guangzhou?format=j1\"\n</parameter>\n<parameter=timeout>\n15\n</parameter>\n</function>\n</tool_call>";

    fn schemas() -> ToolSchemas {
        ToolSchemas::from_tools(&[json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {"type": "object", "properties": {
                    "command": {"type": "string"}, "timeout": {"type": "integer"}
                }, "required": ["command"]}
            }
        })])
    }

    #[test]
    fn parses_single_call_and_keeps_text() {
        let (text, calls) = parse_tool_calls(SAMPLE, &schemas());
        assert_eq!(text, "好的，我来查一下。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(
            calls[0].arguments,
            "{\"command\":\"curl -s \\\"https://wttr.in/Guangzhou?format=j1\\\"\",\"timeout\":15}"
        );
        assert!(calls[0].id.starts_with("call_"));
    }

    #[test]
    fn string_param_never_coerced_to_number_or_bool() {
        let s = "<tool_call>\n<function=bash>\n<parameter=command>\ntrue\n</parameter>\n<parameter=timeout>\n10\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_tool_calls(s, &schemas());
        assert_eq!(calls.len(), 1);
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["command"], json!("true")); // stays string!
        assert_eq!(v["timeout"], json!(10));
    }

    #[test]
    fn json_tool_call_block_and_aliases_and_multiple_functions() {
        let mut s = schemas();
        s = ToolSchemas::from_tools(&[json!({
            "type": "function",
            "function": {"name": "ns.weather", "parameters": {"type":"object","properties":{"city":{"type":"string"}}}}
        }), json!({
            "type": "function",
            "function": {"name": "bash", "parameters": {"type":"object","properties":{"command":{"type":"string"}}}}
        })]);
        let (t, c) = parse_tool_calls("<tool_call>{\"name\": \"ns.weather\", \"arguments\": {\"city\": \"广州\"}}</tool_call>", &s);
        assert_eq!(t, "");
        assert_eq!(c[0].name, "ns.weather");
        // Alias `ns__weather` resolves to `ns.weather`, plus second <function> in same wrapper.
        let (_, c2) = parse_tool_calls("<tool_call><function=ns__weather><parameter=city>\n广州\n</parameter></function>\n<function=bash><parameter=command>\ntrue\n</parameter></function></tool_call>", &s);
        assert_eq!(c2.len(), 2);
        assert_eq!(c2[0].name, "ns.weather");
        assert_eq!(c2[1].name, "bash");
        // Unterminated </tool_call> still salvaged
        let (_, c3) = parse_tool_calls("<tool_call><function=bash><parameter=command>\nls\n</parameter></function>", &s);
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].name, "bash");
    }

    #[test]
    fn parses_multiple_calls_and_json_values() {
        let s = "<tool_call>\n<function=f>\n<parameter=obj>\n{\"a\": 1, \"b\": [1, 2]}\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=text>\nhello\nworld\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(s, &ToolSchemas::default());
        assert_eq!(text, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "f");
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["obj"]["a"], 1);
        assert_eq!(args["obj"]["b"][1], 2);
        assert_eq!(args["flag"], true);
        assert_eq!(args["text"], "hello\nworld");
        assert_eq!(calls[1].name, "g");
        assert_eq!(calls[1].arguments, "{}");
    }

    #[test]
    fn unterminated_garbage_stays_text() {
        let s = "hi <tool_call>\n<function=f>\n";
        let (text, calls) = parse_tool_calls(s, &ToolSchemas::default());
        assert!(calls.is_empty());
        assert_eq!(text, s.trim());
    }

    #[test]
    fn stream_matches_non_stream_for_split_deltas() {
        let mut ts = ToolStream::new(true, schemas());
        let mut content = String::new();
        for ch in SAMPLE.chars() {
            content.push_str(&ts.push(&ch.to_string()));
        }
        let (tail, calls) = ts.finish("stop");
        content.push_str(&tail);
        assert_eq!(content.trim(), "好的，我来查一下。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
    }

    #[test]
    fn stream_passes_plain_text_untouched() {
        let mut ts = ToolStream::new(true, ToolSchemas::default());
        let mut content = String::new();
        for piece in ["你", "好", "<", "b", ">x</b>"] {
            content.push_str(&ts.push(piece));
        }
        let (tail, calls) = ts.finish("stop");
        content.push_str(&tail);
        assert_eq!(content, "你好<b>x</b>");
        assert!(calls.is_empty());
    }

    #[test]
    fn disabled_stream_never_parses() {
        let mut ts = ToolStream::new(false, schemas());
        let out = ts.push(SAMPLE);
        let (tail, calls) = ts.finish("stop");
        assert_eq!(format!("{out}{tail}"), SAMPLE);
        assert!(calls.is_empty());
    }

    #[test]
    fn think_filter_separates_reasoning_and_content() {
        let mut tf = ThinkFilter::new(true);
        let mut r = String::new();
        let mut c = String::new();
        for p in ["Let me", " think</th", "ink>\n\nHello ", "world"] {
            let (a, b) = tf.push(p);
            r.push_str(&a);
            c.push_str(&b);
        }
        let (ra, cb) = tf.finish();
        r.push_str(&ra);
        c.push_str(&cb);
        assert_eq!(r, "Let me think");
        assert_eq!(c, "Hello world");
    }
}
