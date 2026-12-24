//! Qwen4 tool-call parsing and streaming filter.
//!
//! The model's chat template teaches an XML tool-call format:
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
//! The engine emits that text on `content_delta`; this module turns it into
//! OpenAI `tool_calls` (non-stream and streaming) so agent clients can execute
//! the calls.

use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ToolCall {
    /// OpenAI `message.tool_calls[]` entry (non-stream response).
    pub fn to_openai(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }

    /// OpenAI streaming `delta.tool_calls[]` entry.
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

/// Parse one `<function=...>` block (the text between `<tool_call>` and
/// `</tool_call>`).
fn parse_block(body: &str) -> Option<ToolCall> {
    let fpos = body.find("<function=")?;
    let after = &body[fpos + "<function=".len()..];
    let gt = after.find('>')?;
    let name = after[..gt].trim();
    if name.is_empty() {
        return None;
    }
    let rest = &after[gt + 1..];
    let inner = match rest.find("</function>") {
        Some(e) => &rest[..e],
        None => rest,
    };
    let mut args = Map::new();
    let mut p = 0usize;
    while let Some(rel) = inner[p..].find("<parameter=") {
        let s = p + rel + "<parameter=".len();
        let Some(gt2) = inner[s..].find('>') else { break };
        let pname = inner[s..s + gt2].trim().to_string();
        let vstart = s + gt2 + 1;
        let Some(rel_end) = inner[vstart..].find("</parameter>") else {
            break;
        };
        let mut raw = &inner[vstart..vstart + rel_end];
        // The template writes "<parameter=name>\n" + value + "\n</parameter>".
        if let Some(r) = raw.strip_prefix('\n') {
            raw = r;
        }
        if let Some(r) = raw.strip_suffix('\n') {
            raw = r;
        }
        // Non-string values are rendered as JSON; strings are rendered raw.
        // Try JSON first, fall back to the raw string.
        let val = serde_json::from_str::<Value>(raw.trim())
            .unwrap_or_else(|_| Value::String(raw.to_string()));
        if !pname.is_empty() {
            args.insert(pname, val);
        }
        p = vstart + rel_end + "</parameter>".len();
    }
    Some(ToolCall {
        id: new_call_id(),
        name: name.to_string(),
        arguments: serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string()),
    })
}

/// Split a finished response into remaining text and parsed tool calls.
/// Only complete `<tool_call>...</tool_call>` blocks are consumed.
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let mut out = String::new();
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find(OPEN) {
        let start = pos + rel;
        let body_start = start + OPEN.len();
        let Some(rel_end) = text[body_start..].find(CLOSE) else {
            break;
        };
        let end = body_start + rel_end;
        out.push_str(&text[pos..start]);
        if let Some(c) = parse_block(&text[body_start..end]) {
            calls.push(c);
        }
        pos = end + CLOSE.len();
    }
    out.push_str(&text[pos..]);
    (out.trim().to_string(), calls)
}

/// Length of the longest suffix of `hay` that is a proper prefix of `OPEN`
/// (held back so a tag split across deltas is never emitted as content).
fn partial_prefix(hay: &str) -> usize {
    let max = OPEN.len() - 1;
    let n = hay.len().min(max);
    for k in (1..=n).rev() {
        let cut = hay.len() - k;
        if !hay.is_char_boundary(cut) {
            continue;
        }
        if hay.as_bytes()[cut..] == OPEN.as_bytes()[..k] {
            return k;
        }
    }
    0
}

/// Streaming filter: feeds raw content deltas, returns the text that is safe
/// to emit as `content` now, and collects tool calls as their blocks complete.
pub struct ToolStream {
    enabled: bool,
    acc: String,
    /// Byte offset in `acc` up to which the stream has been processed.
    emitted: usize,
    /// Inside a `<tool_call>` block; `emitted` points just past the tag.
    in_tool: bool,
    calls: Vec<ToolCall>,
    /// Whether any visible content has been emitted yet (for leading trim).
    started: bool,
}

impl ToolStream {
    pub fn new(enabled: bool) -> Self {
        ToolStream {
            enabled,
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
                    if let Some(c) = parse_block(&self.acc[self.emitted..end]) {
                        self.calls.push(c);
                    }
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
            let keep = partial_prefix(hay);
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

    /// End of generation: flush held-back content and return parsed calls.
    /// `finish` is the engine's finish reason; `cancelled`/`error`/`length`
    /// with an unterminated block give the raw text back as content.
    pub fn finish(&mut self, finish: &str) -> (String, Vec<ToolCall>) {
        if !self.enabled {
            let tail = self.acc[self.emitted..].to_string();
            self.emitted = self.acc.len();
            return (tail, Vec::new());
        }
        if self.in_tool {
            // Unterminated `<tool_call>`: the `<tool_call>` tag was consumed
            // while probing; put it back so nothing is lost.
            let mut tail = String::from(OPEN);
            tail.push_str(&self.acc[self.emitted..]);
            self.emitted = self.acc.len();
            self.in_tool = false;
            self.calls.clear();
            return (tail, Vec::new());
        }
        let tail = self.acc[self.emitted..].to_string();
        self.emitted = self.acc.len();
        if finish != "stop" && finish != "length" {
            return (tail, Vec::new());
        }
        (tail, std::mem::take(&mut self.calls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "好的，我来查一下。\n<tool_call>\n<function=bash>\n<parameter=command>\ncurl -s \"https://wttr.in/Guangzhou?format=j1\"\n</parameter>\n<parameter=timeout>\n15\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn parses_single_call_and_keeps_text() {
        let (text, calls) = parse_tool_calls(SAMPLE);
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
    fn parses_multiple_calls_and_json_values() {
        let s = "<tool_call>\n<function=f>\n<parameter=obj>\n{\"a\": 1, \"b\": [1, 2]}\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=text>\nhello\nworld\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(s);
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
    fn unterminated_block_stays_text() {
        let s = "hi <tool_call>\n<function=f>\n";
        let (text, calls) = parse_tool_calls(s);
        assert!(calls.is_empty());
        assert_eq!(text, s.trim());
    }

    #[test]
    fn stream_matches_non_stream_for_split_deltas() {
        let mut ts = ToolStream::new(true);
        let mut content = String::new();
        for ch in SAMPLE.chars() {
            content.push_str(&ts.push(&ch.to_string()));
        }
        let (tail, calls) = ts.finish("stop");
        content.push_str(&tail);
        assert_eq!(content.trim(), "好的，我来查一下。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        let (text2, calls2) = parse_tool_calls(SAMPLE);
        assert_eq!(text2, content.trim());
        assert_eq!(calls2[0].arguments, calls[0].arguments);
    }

    #[test]
    fn stream_passes_plain_text_untouched() {
        let mut ts = ToolStream::new(true);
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
        let mut ts = ToolStream::new(false);
        let out = ts.push(SAMPLE);
        let (tail, calls) = ts.finish("stop");
        assert_eq!(format!("{out}{tail}"), SAMPLE);
        assert!(calls.is_empty());
    }
}
