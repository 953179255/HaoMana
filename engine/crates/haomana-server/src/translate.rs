//! OpenAI request -> engine request translation (mirrors api_server.py).

use serde_json::{json, Map, Value};

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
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
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(format!("unsupported role: {role:?}"));
        }
        let content_val = obj.get("content").cloned().unwrap_or(Value::Null);
        let content: String = match content_val {
            Value::String(s) => s,
            Value::Array(parts) => {
                // OpenAI content parts -> flatten text
                let mut s = String::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        s.push_str(t);
                    }
                }
                s
            }
            _ => return Err("message content must be a string".to_string()),
        };
        clean.push(json!({"role": role, "content": content}));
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
    let thinking = body
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .map(truthy)
        .or_else(|| body.get("enable_thinking").map(truthy))
        .unwrap_or(false);

    let mut req = Map::new();
    req.insert("messages".into(), Value::Array(clean));
    req.insert("max_tokens".into(), json!(max_tokens));
    req.insert("temperature".into(), json!(temperature));
    req.insert(
        "chat_template_kwargs".into(),
        json!({"enable_thinking": thinking}),
    );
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
        assert!(to_engine_request(&json!({"messages": [{"role":"tool","content":"x"}]}), 512).is_err());
        assert!(to_engine_request(&json!({"messages": [{"role":"user","content": 3}]}), 512).is_err());
    }
}
