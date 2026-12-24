//! OpenAI request -> engine request translation (mirrors api_server.py).
//!
//! Keeps the fields the Qwen4 chat template needs for agent use: `tools`,
//! assistant `tool_calls` / `reasoning_content`, and `tool` result messages
//! (`tool_call_id`).

use serde_json::{json, Map, Value};

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
    }
}

/// Whether the request asks for tool calling (tools present and not disabled).
pub fn tools_enabled(body: &Value) -> bool {
    let has_tools = matches!(body.get("tools"), Some(Value::Array(a)) if !a.is_empty());
    if !has_tools {
        return false;
    }
    !matches!(body.get("tool_choice"), Some(Value::String(s)) if s == "none")
}

fn flatten_content(v: &Value) -> Result<String, String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            // OpenAI content parts -> flatten text
            let mut s = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    s.push_str(t);
                }
            }
            Ok(s)
        }
        _ => Err("message content must be a string".to_string()),
    }
}

fn reasoning_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let mut s = String::new();
            for p in parts {
                match p {
                    Value::String(t) => s.push_str(t),
                    other => {
                        if let Some(t) = other.get("text").and_then(Value::as_str) {
                            s.push_str(t);
                        }
                    }
                }
            }
            Some(s)
        }
        other => Some(other.to_string()),
    }
}

pub fn to_engine_request(body: &Value, default_max_tokens: u64) -> Result<Value, String> {
    let messages = match body.get("messages") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        Some(_) => return Err("`messages` must be a non-empty array".to_string()),
        None => return Err("`messages` must be a non-empty array".to_string()),
    };
    let mut clean: Vec<Value> = Vec::with_capacity(messages.len());
    for m in messages {
        let obj = m
            .as_object()
            .ok_or_else(|| "each message must be an object".to_string())?;
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(format!("unsupported role: {role:?}"));
        }
        let content = flatten_content(obj.get("content").unwrap_or(&Value::Null))?;
        let mut msg = Map::new();
        msg.insert("role".into(), json!(role));
        msg.insert("content".into(), json!(content));
        match role {
            "assistant" => {
                if let Some(rc) = obj.get("reasoning_content").or_else(|| obj.get("reasoning")) {
                    if let Some(s) = reasoning_text(rc) {
                        msg.insert("reasoning_content".into(), json!(s));
                    }
                }
                if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
                    let mut norm: Vec<Value> = Vec::new();
                    for tc in tcs {
                        let f = tc.get("function");
                        let name = f
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if name.is_empty() {
                            continue;
                        }
                        // OpenAI sends arguments as a JSON string; accept an
                        // object too and normalize to a string.
                        let args = match f.and_then(|f| f.get("arguments")) {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Null) | None => "{}".to_string(),
                            Some(other) => serde_json::to_string(other)
                                .unwrap_or_else(|_| "{}".to_string()),
                        };
                        let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                        norm.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }));
                    }
                    if !norm.is_empty() {
                        msg.insert("tool_calls".into(), Value::Array(norm));
                    }
                }
            }
            "tool" => {
                if let Some(id) = obj.get("tool_call_id").and_then(Value::as_str) {
                    msg.insert("tool_call_id".into(), json!(id));
                }
                if let Some(n) = obj.get("name").and_then(Value::as_str) {
                    msg.insert("name".into(), json!(n));
                }
            }
            _ => {}
        }
        clean.push(Value::Object(msg));
    }

    // Python: body.get("max_tokens") or body.get("max_completion_tokens") or default
    let pick = |k: &str| -> Option<u64> { body.get(k).filter(|v| truthy(v)).and_then(|v| v.as_u64()) };
    let max_tokens = pick("max_tokens")
        .or_else(|| pick("max_completion_tokens"))
        .unwrap_or(default_max_tokens);

    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.7);

    // Thinking is off unless the client asks for it.
    let ctk = body.get("chat_template_kwargs");
    let thinking = ctk
        .and_then(|v| v.get("enable_thinking"))
        .map(truthy)
        .or_else(|| body.get("enable_thinking").map(truthy))
        .unwrap_or(false);

    let mut req = Map::new();
    req.insert("messages".into(), Value::Array(clean));
    req.insert("max_tokens".into(), json!(max_tokens));
    req.insert("temperature".into(), json!(temperature));

    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".into(), json!(thinking));
    if let Some(e) = ctk
        .and_then(|v| v.get("reasoning_effort"))
        .or_else(|| body.get("reasoning_effort"))
        .and_then(Value::as_str)
    {
        kwargs.insert("reasoning_effort".into(), json!(e));
    }
    req.insert("chat_template_kwargs".into(), Value::Object(kwargs));

    if tools_enabled(body) {
        if let Some(Value::Array(tools)) = body.get("tools") {
            // tool_choice naming one function narrows the exposed tool list.
            let only = body
                .get("tool_choice")
                .and_then(|tc| tc.get("function"))
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str);
            let filtered: Vec<Value> = tools
                .iter()
                .filter(|t| match only {
                    Some(name) => {
                        t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str)
                            == Some(name)
                            || t.get("name").and_then(Value::as_str) == Some(name)
                    }
                    None => true,
                })
                .cloned()
                .collect();
            if !filtered.is_empty() {
                req.insert("tools".into(), Value::Array(filtered));
            }
        }
    }
    Ok(Value::Object(req))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_thinking_off() {
        let body = json!({"messages":[{"role":"user","content":"hi"}]});
        let req = to_engine_request(&body, 512).unwrap();
        assert_eq!(req["max_tokens"], 512);
        assert_eq!(req["temperature"], 0.7);
        assert_eq!(req["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(req["messages"][0]["content"], "hi");
        assert!(req.get("tools").is_none());
    }

    #[test]
    fn content_parts_flatten_and_thinking_can_be_enabled() {
        let body = json!({
            "messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url"},{"type":"text","text":"b"}]}],
            "max_tokens": 7,
            "temperature": 0.0,
            "chat_template_kwargs":{"enable_thinking": true}
        });
        let req = to_engine_request(&body, 512).unwrap();
        assert_eq!(req["messages"][0]["content"], "ab");
        assert_eq!(req["max_tokens"], 7);
        assert_eq!(req["temperature"], 0.0);
        assert_eq!(req["chat_template_kwargs"]["enable_thinking"], true);
    }

    #[test]
    fn rejects_bad_messages() {
        assert!(to_engine_request(&json!({}), 512).is_err());
        assert!(to_engine_request(&json!({"messages": []}), 512).is_err());
        assert!(to_engine_request(&json!({"messages": [{"role":"robot","content":"x"}]}), 512).is_err());
        assert!(to_engine_request(&json!({"messages": [{"role":"user","content": 3}]}), 512).is_err());
    }

    #[test]
    fn keeps_tools_tool_calls_and_tool_results() {
        let body = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "广州天气"},
                {"role": "assistant", "content": null, "reasoning_content": "想一想", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"curl x\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny 25C"},
                {"role": "developer", "content": "be brief"}
            ],
            "tools": [
                {"type": "function", "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}
            ]
        });
        let req = to_engine_request(&body, 4096).unwrap();
        assert_eq!(req["messages"].as_array().unwrap().len(), 5);
        assert_eq!(req["messages"][2]["content"], "");
        assert_eq!(req["messages"][2]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(req["messages"][3]["role"], "tool");
        assert_eq!(req["messages"][3]["tool_call_id"], "call_1");
        assert_eq!(req["messages"][4]["role"], "developer");
        assert_eq!(req["tools"].as_array().unwrap().len(), 2);
        assert_eq!(req["tools"][0]["function"]["name"], "bash");

        // tool_choice "none" drops tools; naming one filters the list.
        let mut b2 = body.clone();
        b2["tool_choice"] = json!("none");
        let r2 = to_engine_request(&b2, 4096).unwrap();
        assert!(r2.get("tools").is_none());
        assert!(!tools_enabled(&b2));

        let mut b3 = body.clone();
        b3["tool_choice"] = json!({"type": "function", "function": {"name": "web_search"}});
        let r3 = to_engine_request(&b3, 4096).unwrap();
        let tools = r3["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "web_search");
    }

    #[test]
    fn accepts_object_arguments_and_null_content() {
        let body = json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}
                ]},
                {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "ok"}]}
            ]
        });
        let req = to_engine_request(&body, 4096).unwrap();
        assert_eq!(req["messages"][0]["tool_calls"][0]["function"]["arguments"], "{\"a\":1}");
        assert_eq!(req["messages"][1]["content"], "ok");
    }
}
