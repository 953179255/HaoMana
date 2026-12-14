//! CPU-only stand-in for the resident engine, used to exercise the Rust
//! server end-to-end without touching the GPU (worker protocol: `_ready`,
//! per-request JSON on stdin, JSONL events on stdout, `{"abort":true}`).

use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn main() {
    let abort = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<Value>();
    let abort_r = abort.clone();
    thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if v.get("abort").and_then(Value::as_bool) == Some(true) {
                abort_r.store(true, Ordering::SeqCst);
                continue;
            }
            if tx.send(v).is_err() {
                break;
            }
        }
    });

    let mut out = std::io::stdout();
    let _ = writeln!(out, "{{\"type\":\"_ready\"}}");
    let _ = out.flush();

    let phrase: Vec<char> = "这是 HaoMana 模拟引擎的流式回答。".chars().collect();
    for req in rx {
        abort.store(false, Ordering::SeqCst);
        let max_tokens = req
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(16)
            .min(48) as usize;
        let mut aborted = false;
        for i in 0..max_tokens.max(1) {
            if abort.load(Ordering::SeqCst) {
                let _ = writeln!(out, "{{\"type\":\"aborted\"}}");
                let _ = out.flush();
                aborted = true;
                break;
            }
            let ch = phrase[i % phrase.len()].to_string();
            let _ = writeln!(out, "{}", json!({"type": "content_delta", "text": ch}));
            let _ = out.flush();
            thread::sleep(Duration::from_millis(25));
        }
        if !aborted {
            let _ = writeln!(out, "{{\"type\":\"final\",\"finish_reason\":\"stop\"}}");
            let _ = out.flush();
        }
    }
}
