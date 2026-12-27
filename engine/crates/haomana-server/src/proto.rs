//! Anthropic Messages API (`/v1/messages`) and OpenAI Responses API
//! (`/v1/responses`) adapters on top of the shared OpenAI chat pipeline.

use crate::tools::ToolCall;
use axum::response::sse::Event;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc::Sender;

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{}_{}", now_ms(), n)
}

fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn now_secs() -> u64 {
    (now_ms() / 1000) as u64
}

pub enum StreamOut {
    Text(String),
    Reasoning(String),
    Call(ToolCall),
}

pub struct StreamEnd {
    pub finish: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

fn make_event(name: Option<&str>, v: &Value) -> Event {
    match serde_json::to_string(v) {
        Ok(s) => {
            let mut e = Event::default().data(s);
            if let Some(n) = name {
                e = e.event(n);
            }
            e
        }
        Err(_) => Event::default().data("{}"),
    }
}

fn send_ev(tx: &Sender<Result<Event, Infallible>>, name: Option<&str>, v: &Value) -> bool {
    tx.blocking_send(Ok(make_event(name, v))).is_ok()
}

// ---------------------------------------------------------------------------
// Anthropic Messages
// ---------------------------------------------------------------------------

fn blocks_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(a) => {
            let mut out = String::new();
            for b in a {
                if let Some(s) = b.as_str() {
                    out.push_str(s);
                } else if let Some(t) = b.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        Value::Object(o) => {
            if let Some(s) = o.get("text").and_then(Value::as_str) {
                s.to_string()
            } else {
                serde_json::to_string(&Value::Object(o.clone())).unwrap_or_default()
            }
        }
        other => other.to_string(),
    }
}

pub fn anthropic_to_openai(body: &Value) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = body.get("system") {
        let s = blocks_text(sys);
        if !s.is_empty() {
            messages.push(json!({"role": "system", "content": s}));
        }
    }
    if let Some(arr) = body.get("messages").and_then(Value::as_array) {
        for m in arr {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = m.get("content").unwrap_or(&Value::Null);
            if let Some(s) = content.as_str() {
                messages.push(json!({"role": role, "content": s}));
                continue;
            }
            let Some(parts) = content.as_array() else {
                continue;
            };
            if role == "assistant" {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut calls = Vec::new();
                for b in parts {
                    match b.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                reasoning.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                            let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                            calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
                        }
                        _ => {}
                    }
                }
                if !text.is_empty() || !calls.is_empty() || !reasoning.is_empty() {
                    let mut msg = json!({"role": "assistant", "content": text});
                    if !reasoning.is_empty() {
                        msg["reasoning_content"] = json!(reasoning);
                    }
                    if !calls.is_empty() {
                        msg["tool_calls"] = json!(calls);
                    }
                    messages.push(msg);
                }
            } else {
                // User turn: tool_result blocks become tool messages; remaining text a user message.
                let mut user_text = String::new();
                let mut tool_msgs = Vec::new();
                for b in parts {
                    let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
                    if ty == "tool_result" {
                        let tid = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                        let c = blocks_text(b.get("content").unwrap_or(&Value::Null));
                        tool_msgs.push(json!({"role": "tool", "tool_call_id": tid, "content": c}));
                    } else if ty == "text" {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            user_text.push_str(t);
                        }
                    }
                }
                for tm in tool_msgs {
                    messages.push(tm);
                }
                if !user_text.is_empty() {
                    messages.push(json!({"role": "user", "content": user_text}));
                }
            }
        }
    }
    let mut tools = Vec::new();
    if let Some(arr) = body.get("tools").and_then(Value::as_array) {
        for t in arr {
            let name = t.get("name").and_then(Value::as_str)
                .or_else(|| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str));
            if let Some(n) = name {
                let f = t.get("function").cloned().unwrap_or_else(|| {
                    json!({
                        "name": n,
                        "description": t.get("description").cloned().unwrap_or(json!("")),
                        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    })
                });
                tools.push(json!({"type": "function", "function": f}));
            }
        }
    }
    let mut out = json!({
        "model": body.get("model").cloned().unwrap_or(json!("")),
        "messages": messages,
        "stream": body.get("stream").cloned().unwrap_or(json!(false)),
        "max_tokens": body.get("max_tokens").cloned().unwrap_or(json!(4096)),
    });
    if let Some(t) = body.get("temperature") {
        out["temperature"] = t.clone();
    }
    if let Some(t) = body.get("top_p") {
        out["top_p"] = t.clone();
    }
    if !tools.is_empty() {
        out["tools"] = json!(tools);
    }
    if let Some(tc) = body.get("tool_choice") {
        let mapped = match tc.get("type").and_then(Value::as_str).unwrap_or("") {
            "auto" => json!("auto"),
            "none" => json!("none"),
            "any" => json!("required"),
            "tool" => {
                let n = tc.get("name").and_then(Value::as_str).unwrap_or("");
                json!({"type": "function", "function": {"name": n}})
            }
            _ => json!("auto"),
        };
        out["tool_choice"] = mapped;
    }
    // Thinking controls: Anthropic `thinking` or `output_config.effort`.
    let mut ctk = serde_json::Map::new();
    if let Some(th) = body.get("thinking").and_then(Value::as_object) {
        match th.get("type").and_then(Value::as_str).unwrap_or("") {
            "enabled" => {
                ctk.insert("enable_thinking".into(), json!(true));
                let bt = th.get("budget_tokens").and_then(Value::as_u64).unwrap_or(0);
                if bt > 0 && bt < 2000 {
                    ctk.insert("reasoning_effort".into(), json!("low"));
                }
            }
            "disabled" => {
                ctk.insert("enable_thinking".into(), json!(false));
            }
            _ => {}
        }
    }
    if let Some(e) = body.get("output_config").and_then(|o| o.get("effort")).and_then(Value::as_str) {
        ctk.insert("reasoning_effort".into(), json!(e));
        if e != "off" {
            ctk.insert("enable_thinking".into(), json!(true));
        }
    }
    if !ctk.is_empty() {
        out["chat_template_kwargs"] = Value::Object(ctk);
    }
    out
}

pub fn openai_to_anthropic(resp: &Value) -> Value {
    let choice = &resp["choices"][0];
    let msg = &choice["message"];
    let mut content: Vec<Value> = Vec::new();
    if let Some(r) = msg.get("reasoning_content").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        content.push(json!({"type": "thinking", "thinking": r}));
    }
    if let Some(c) = msg.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        content.push(json!({"type": "text", "text": c}));
    }
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in calls {
            let f = &tc["function"];
            let raw_args = f.get("arguments").and_then(Value::as_str).unwrap_or("{}");
            let input: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
            content.push(json!({
                "type": "tool_use",
                "id": tc.get("id").cloned().unwrap_or_else(|| json!(unique_id("toolu"))),
                "name": f.get("name").cloned().unwrap_or(Value::Null),
                "input": input,
            }));
        }
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let finish = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop");
    let stop_reason = match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    };
    json!({
        "id": format!("msg_{}", resp.get("id").and_then(Value::as_str).unwrap_or("local").trim_start_matches("chatcmpl-")),
        "type": "message",
        "role": "assistant",
        "model": resp.get("model").cloned().unwrap_or(Value::Null),
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            "output_tokens": resp["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        },
    })
}

pub struct AnthropicStream {
    id: String,
    started: bool,
    block_index: u64,
    open_kind: Option<&'static str>,
    saw_tool: bool,
}

impl AnthropicStream {
    pub fn new() -> Self {
        Self {
            id: unique_id("msg"),
            started: false,
            block_index: 0,
            open_kind: None,
            saw_tool: false,
        }
    }

    pub fn start(&mut self, tx: &Sender<Result<Event, Infallible>>, model: &str) -> bool {
        self.started = true;
        send_ev(
            tx,
            Some("message_start"),
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.id, "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": 0, "output_tokens": 1},
                }
            }),
        )
    }

    fn close_open(&mut self, tx: &Sender<Result<Event, Infallible>>) -> bool {
        if self.open_kind.take().is_some() {
            if !send_ev(
                tx,
                Some("content_block_stop"),
                &json!({"type": "content_block_stop", "index": self.block_index}),
            ) {
                return false;
            }
            self.block_index += 1;
        }
        true
    }

    pub fn on(&mut self, ev: StreamOut, tx: &Sender<Result<Event, Infallible>>) -> bool {
        match ev {
            StreamOut::Reasoning(t) => {
                if self.open_kind != Some("thinking") {
                    if !self.close_open(tx) {
                        return false;
                    }
                    self.open_kind = Some("thinking");
                    if !send_ev(
                        tx,
                        Some("content_block_start"),
                        &json!({"type": "content_block_start", "index": self.block_index,
                            "content_block": {"type": "thinking", "thinking": ""}}),
                    ) {
                        return false;
                    }
                }
                send_ev(
                    tx,
                    Some("content_block_delta"),
                    &json!({"type": "content_block_delta", "index": self.block_index,
                        "delta": {"type": "thinking_delta", "thinking": t}}),
                )
            }
            StreamOut::Text(t) => {
                if self.open_kind != Some("text") {
                    if !self.close_open(tx) {
                        return false;
                    }
                    self.open_kind = Some("text");
                    if !send_ev(
                        tx,
                        Some("content_block_start"),
                        &json!({"type": "content_block_start", "index": self.block_index,
                            "content_block": {"type": "text", "text": ""}}),
                    ) {
                        return false;
                    }
                }
                send_ev(
                    tx,
                    Some("content_block_delta"),
                    &json!({"type": "content_block_delta", "index": self.block_index,
                        "delta": {"type": "text_delta", "text": t}}),
                )
            }
            StreamOut::Call(c) => {
                if !self.close_open(tx) {
                    return false;
                }
                self.saw_tool = true;
                let ok = send_ev(
                    tx,
                    Some("content_block_start"),
                    &json!({"type": "content_block_start", "index": self.block_index,
                        "content_block": {"type": "tool_use", "id": c.id, "name": c.name, "input": {}}}),
                ) && send_ev(
                    tx,
                    Some("content_block_delta"),
                    &json!({"type": "content_block_delta", "index": self.block_index,
                        "delta": {"type": "input_json_delta", "partial_json": if c.arguments.is_empty() { "{}" } else { &c.arguments }}}),
                ) && send_ev(
                    tx,
                    Some("content_block_stop"),
                    &json!({"type": "content_block_stop", "index": self.block_index}),
                );
                self.block_index += 1;
                ok
            }
        }
    }

    pub fn end(&mut self, end: &StreamEnd, tx: &Sender<Result<Event, Infallible>>) -> bool {
        if !self.close_open(tx) {
            return false;
        }
        let stop = if self.saw_tool || end.finish == "tool_calls" {
            "tool_use"
        } else if end.finish == "length" {
            "max_tokens"
        } else {
            "end_turn"
        };
        send_ev(
            tx,
            Some("message_delta"),
            &json!({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": null},
                "usage": {"input_tokens": end.prompt_tokens, "output_tokens": end.completion_tokens}}),
        ) && send_ev(tx, Some("message_stop"), &json!({"type": "message_stop"}))
    }

    pub fn error(tx: &Sender<Result<Event, Infallible>>, msg: &str) -> bool {
        send_ev(
            tx,
            Some("error"),
            &json!({"type": "error", "error": {"type": "api_error", "message": msg}}),
        )
    }
}

// ---------------------------------------------------------------------------
// OpenAI Responses API
// ---------------------------------------------------------------------------

fn responses_part_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(a) => {
            let mut s = String::new();
            for p in a {
                if let Some(t) = p.as_str() {
                    s.push_str(t);
                } else if let Some(t) = p.get("text").and_then(Value::as_str) {
                    s.push_str(t);
                } else if let Some(r) = p.get("refusal").and_then(Value::as_str) {
                    s.push_str(r);
                }
            }
            s
        }
        _ => String::new(),
    }
}

pub fn responses_to_openai(body: &Value) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(ins) = body.get("instructions") {
        let s = responses_part_text(ins);
        if !s.is_empty() {
            messages.push(json!({"role": "system", "content": s}));
        }
    }
    match body.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "function_call" || ty == "custom_tool_call" {
                    let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = if ty == "custom_tool_call" {
                        let raw = item.get("input").and_then(Value::as_str).unwrap_or("");
                        json!({"input": raw}).to_string()
                    } else {
                        match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".into(),
                        }
                    };
                    let cid = item.get("call_id").and_then(Value::as_str)
                        .or_else(|| item.get("id").and_then(Value::as_str))
                        .unwrap_or("");
                    let call = json!({"id": cid, "type": "function", "function": {"name": name, "arguments": args}});
                    let merge = messages.last().map_or(false, |m| {
                        m.get("role").and_then(Value::as_str) == Some("assistant")
                            && m.get("_fc_only").and_then(Value::as_bool).unwrap_or(false)
                    });
                    if merge {
                        if let Some(arr) = messages.last_mut().and_then(|m| m.get_mut("tool_calls")).and_then(Value::as_array_mut) {
                            arr.push(call);
                        }
                    } else {
                        messages.push(json!({"role": "assistant", "content": null, "tool_calls": [call], "_fc_only": true}));
                    }
                    continue;
                }
                if ty == "function_call_output" || ty == "custom_tool_call_output" {
                    let cid = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                    let raw = item.get("output").cloned().unwrap_or(json!(""));
                    let out_s = match &raw {
                        Value::String(s) => s.clone(),
                        Value::Object(o) => o.get("output").and_then(Value::as_str).map(|s| s.to_string()).unwrap_or_else(|| raw.to_string()),
                        other => other.to_string(),
                    };
                    messages.push(json!({"role": "tool", "tool_call_id": cid, "content": out_s}));
                    continue;
                }
                if ty == "reasoning" {
                    continue;
                }
                // message item (explicit or implied by role)
                if let Some(role) = item.get("role").and_then(Value::as_str).or(if ty == "message" { Some("user") } else { None }) {
                    let role = if role == "developer" { "system" } else { role };
                    let content = item.get("content").cloned().unwrap_or(Value::Null);
                    if let Some(s) = content.as_str() {
                        messages.push(json!({"role": role, "content": s}));
                    } else {
                        let t = responses_part_text(&content);
                        if !t.is_empty() || role != "assistant" {
                            messages.push(json!({"role": role, "content": t}));
                        }
                    }
                }
            }
        }
        _ => {}
    }
    // Strip internal merge marker.
    for m in &mut messages {
        if let Some(obj) = m.as_object_mut() {
            obj.remove("_fc_only");
        }
    }

    let mut tools = Vec::new();
    if let Some(arr) = body.get("tools").and_then(Value::as_array) {
        for t in arr {
            let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "namespace" {
                let ns = t.get("name").and_then(Value::as_str).unwrap_or("");
                if let Some(sub) = t.get("tools").and_then(Value::as_array) {
                    for f in sub {
                        let fname = f.get("name").and_then(Value::as_str).unwrap_or("");
                        if !fname.is_empty() {
                            let full = if ns.is_empty() { fname.to_string() } else { format!("{ns}.{fname}") };
                            tools.push(json!({"type": "function", "function": {
                                "name": full,
                                "description": f.get("description").cloned().unwrap_or(json!("")),
                                "parameters": f.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                            }}));
                        }
                    }
                }
            } else if ty == "function" {
                if t.get("function").map_or(false, |f| f.is_object()) {
                    tools.push(t.clone());
                } else if let Some(name) = t.get("name").and_then(Value::as_str) {
                    tools.push(json!({"type": "function", "function": {
                        "name": name,
                        "description": t.get("description").cloned().unwrap_or(json!("")),
                        "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                    }}));
                }
            }
        }
    }
    let max_tokens = body.get("max_output_tokens").or_else(|| body.get("max_tokens")).cloned().unwrap_or(json!(4096));
    let mut out = json!({
        "model": body.get("model").cloned().unwrap_or(json!("")),
        "messages": messages,
        "stream": body.get("stream").cloned().unwrap_or(json!(false)),
        "max_tokens": max_tokens,
    });
    if let Some(t) = body.get("temperature") {
        out["temperature"] = t.clone();
    }
    if let Some(t) = body.get("top_p") {
        out["top_p"] = t.clone();
    }
    if !tools.is_empty() {
        out["tools"] = json!(tools);
    }
    if let Some(tc) = body.get("tool_choice") {
        if let Some(s) = tc.as_str() {
            out["tool_choice"] = json!(s);
        } else if tc.get("type").and_then(Value::as_str) == Some("function") {
            let n = tc.get("name").and_then(Value::as_str)
                .or_else(|| tc.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
                .unwrap_or("");
            out["tool_choice"] = json!({"type": "function", "function": {"name": n}});
        }
    }
    if let Some(eff) = body.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str) {
        let e = match eff {
            "none" | "minimal" => "off",
            "medium" => "high",
            "xhigh" | "max" => "xhigh",
            other => other,
        };
        let mut ctk = serde_json::Map::new();
        if e == "off" {
            ctk.insert("enable_thinking".into(), json!(false));
        } else {
            ctk.insert("enable_thinking".into(), json!(true));
            ctk.insert("reasoning_effort".into(), json!(e));
        }
        out["chat_template_kwargs"] = Value::Object(ctk);
    }
    out
}

fn responses_usage(resp: &Value) -> Value {
    let it = resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let ot = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    json!({"input_tokens": it, "output_tokens": ot, "total_tokens": it + ot})
}

pub fn openai_to_responses(resp: &Value, model: &str) -> Value {
    let choice = &resp["choices"][0];
    let msg = &choice["message"];
    let finish = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop");
    let mut output: Vec<Value> = Vec::new();
    let text = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
    if !text.is_empty() || calls.is_empty() {
        output.push(json!({
            "type": "message", "id": unique_id("msg"), "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }));
    }
    for tc in &calls {
        let f = &tc["function"];
        let cid = tc.get("id").and_then(Value::as_str).unwrap_or("");
        let fid = format!("fc_{}", cid.trim_start_matches("call_"));
        output.push(json!({
            "type": "function_call", "id": fid, "call_id": if cid.is_empty() { unique_id("call") } else { cid.to_string() },
            "name": f.get("name").cloned().unwrap_or(Value::Null),
            "arguments": f.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
            "status": "completed",
        }));
    }
    let incomplete = finish == "length";
    json!({
        "id": format!("resp_{}", unique_id("x").trim_start_matches("x_")),
        "object": "response",
        "created_at": now_secs(),
        "status": if incomplete { "incomplete" } else { "completed" },
        "incomplete_details": if incomplete { json!({"reason": "max_output_tokens"}) } else { Value::Null },
        "model": model,
        "output": output,
        "parallel_tool_calls": true,
        "tool_choice": "auto",
        "tools": [],
        "usage": responses_usage(resp),
    })
}

pub struct ResponsesStream {
    resp_id: String,
    model: String,
    created: u64,
    next_index: usize,
    open_item: Option<String>,
    open_text: String,
    done_items: Vec<Value>,
}

impl ResponsesStream {
    pub fn new(model: String) -> Self {
        Self {
            resp_id: format!("resp_{}", unique_id("hm")),
            model,
            created: now_secs(),
            next_index: 0,
            open_item: None,
            open_text: String::new(),
            done_items: Vec::new(),
        }
    }

    fn resp_obj(&self, status: &str, output: Value, usage: Value) -> Value {
        json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": true,
            "tool_choice": "auto",
            "tools": [],
            "usage": usage,
        })
    }

    pub fn start(&self, tx: &Sender<Result<Event, Infallible>>) -> bool {
        let r = self.resp_obj("in_progress", json!([]), Value::Null);
        send_ev(tx, Some("response.created"), &json!({"type": "response.created", "response": r}))
            && send_ev(
                tx,
                Some("response.in_progress"),
                &json!({"type": "response.in_progress", "response": self.resp_obj("in_progress", json!([]), Value::Null)}),
            )
    }

    fn close_open_msg(&mut self, tx: &Sender<Result<Event, Infallible>>) -> bool {
        let Some(item_id) = self.open_item.take() else { return true };
        let text = std::mem::take(&mut self.open_text);
        let idx = self.next_index;
        let part = json!({"type": "output_text", "text": text, "annotations": []});
        let item = json!({"type": "message", "id": item_id, "status": "completed", "role": "assistant", "content": [part.clone()]});
        self.done_items.push(item.clone());
        self.next_index += 1;
        send_ev(tx, Some("response.output_text.done"), &json!({"type": "response.output_text.done", "item_id": item_id, "output_index": idx, "content_index": 0, "text": text}))
            && send_ev(tx, Some("response.content_part.done"), &json!({"type": "response.content_part.done", "item_id": item_id, "output_index": idx, "content_index": 0, "part": part}))
            && send_ev(tx, Some("response.output_item.done"), &json!({"type": "response.output_item.done", "output_index": idx, "item": item}))
    }

    pub fn on(&mut self, ev: StreamOut, tx: &Sender<Result<Event, Infallible>>) -> bool {
        match ev {
            StreamOut::Reasoning(_) => true,
            StreamOut::Text(t) => {
                if self.open_item.is_none() {
                    let item_id = unique_id("msg");
                    let idx = self.next_index;
                    let item = json!({"type": "message", "id": item_id, "status": "in_progress", "role": "assistant", "content": []});
                    self.open_item = Some(item_id.clone());
                    if !send_ev(tx, Some("response.output_item.added"), &json!({"type": "response.output_item.added", "output_index": idx, "item": item}))
                        || !send_ev(tx, Some("response.content_part.added"), &json!({"type": "response.content_part.added", "item_id": item_id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}))
                    {
                        return false;
                    }
                }
                let item_id = self.open_item.clone().unwrap_or_default();
                self.open_text.push_str(&t);
                send_ev(tx, Some("response.output_text.delta"), &json!({"type": "response.output_text.delta", "item_id": item_id, "output_index": self.next_index, "content_index": 0, "delta": t}))
            }
            StreamOut::Call(c) => {
                if !self.close_open_msg(tx) {
                    return false;
                }
                let idx = self.next_index;
                let item_id = unique_id("fc");
                let cid = c.id.clone();
                let args = if c.arguments.is_empty() { "{}".to_string() } else { c.arguments.clone() };
                let started_item = json!({"type": "function_call", "id": item_id, "call_id": cid, "name": c.name, "arguments": "", "status": "in_progress"});
                let full_item = json!({"type": "function_call", "id": item_id, "call_id": cid, "name": c.name, "arguments": args, "status": "completed"});
                self.done_items.push(full_item.clone());
                self.next_index += 1;
                send_ev(tx, Some("response.output_item.added"), &json!({"type": "response.output_item.added", "output_index": idx, "item": started_item}))
                    && send_ev(tx, Some("response.function_call_arguments.delta"), &json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "output_index": idx, "delta": args}))
                    && send_ev(tx, Some("response.function_call_arguments.done"), &json!({"type": "response.function_call_arguments.done", "item_id": item_id, "output_index": idx, "arguments": args}))
                    && send_ev(tx, Some("response.output_item.done"), &json!({"type": "response.output_item.done", "output_index": idx, "item": full_item}))
            }
        }
    }

    pub fn end(&mut self, end: &StreamEnd, tx: &Sender<Result<Event, Infallible>>) -> bool {
        if !self.close_open_msg(tx) {
            return false;
        }
        let usage = json!({
            "input_tokens": end.prompt_tokens, "output_tokens": end.completion_tokens,
            "total_tokens": end.prompt_tokens + end.completion_tokens,
        });
        let status = if end.finish == "length" { "incomplete" } else { "completed" };
        let mut r = self.resp_obj(status, Value::Array(self.done_items.clone()), usage);
        if status == "incomplete" {
            r["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        let ty = if status == "incomplete" { "response.incomplete" } else { "response.completed" };
        send_ev(tx, Some(ty), &json!({"type": ty, "response": r}))
    }

    pub fn error(tx: &Sender<Result<Event, Infallible>>, msg: &str) -> bool {
        let r = json!({"id": unique_id("resp"), "object": "response", "created_at": now_secs(), "status": "failed", "error": {"code": "server_error", "message": msg}, "output": []});
        send_ev(tx, Some("response.failed"), &json!({"type": "response.failed", "response": r}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_roundtrip_tool_flow() {
        let req = json!({
            "model": "m", "max_tokens": 256,
            "system": [{"type": "text", "text": "sys"}],
            "messages": [
                {"role": "user", "content": "广州天气"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "想一下"},
                    {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "curl x"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}
                ]}
            ],
            "tools": [{"name": "bash", "description": "run", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "disabled"}
        });
        let o = anthropic_to_openai(&req);
        assert_eq!(o["messages"][0]["role"], "system");
        assert_eq!(o["messages"][2]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(o["messages"][3]["role"], "tool");
        assert_eq!(o["messages"][3]["tool_call_id"], "toolu_1");
        assert_eq!(o["tools"][0]["function"]["name"], "bash");
        assert_eq!(o["chat_template_kwargs"]["enable_thinking"], false);

        let oresp = json!({
            "id": "chatcmpl-1", "model": "m",
            "choices": [{"message": {"role": "assistant", "content": "ok", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12}
        });
        let ar = openai_to_anthropic(&oresp);
        assert_eq!(ar["stop_reason"], "tool_use");
        assert_eq!(ar["content"][0]["type"], "text");
        assert_eq!(ar["content"][1]["type"], "tool_use");
        assert_eq!(ar["content"][1]["input"]["command"], "ls");
        assert_eq!(ar["usage"]["input_tokens"], 50);
    }

    #[test]
    fn responses_roundtrip_function_flow() {
        let req = json!({
            "model": "m", "instructions": "be brief",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "天气"}]},
                {"type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"广州\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "晴 25C"}
            ],
            "tools": [{"type": "function", "name": "weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "reasoning": {"effort": "none"}
        });
        let o = responses_to_openai(&req);
        assert_eq!(o["messages"][0]["role"], "system");
        assert_eq!(o["messages"][1]["role"], "user");
        assert_eq!(o["messages"][2]["tool_calls"][0]["function"]["name"], "weather");
        assert_eq!(o["messages"][3]["role"], "tool");
        assert_eq!(o["tools"][0]["function"]["name"], "weather");
        assert_eq!(o["chat_template_kwargs"]["enable_thinking"], false);
    }
}
