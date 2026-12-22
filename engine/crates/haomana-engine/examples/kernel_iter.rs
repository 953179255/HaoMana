//! kernel_iter: 多臂 ABBA 对照工装（ETK kernel-iteration 思路，HaoMana 版）.
//!
//! 每个臂 = 一组环境变量覆盖（例如 `HAOMANA_SYCL_DENSE=1` vs `0`）。工具以
//! ABBA（base → cand → cand → base）顺序反复启动 `gpu_gen.exe` 子进程，
//! 解析 `[gpu_gen] done` 行的 prefill/decode 耗时、输出 token 序列与缓存命中率，
//! 输出逐轮配对差表格，并用参考 token 文件做「精确 token 门」。
//!
//! 用法示例（不跑 GPU 也能检查计划）：
//!   kernel_iter --plan --bin target/release/examples/gpu_gen.exe \
//!     --model model.gguf --ple ple.gguf --tokens-file sky530_tokens.txt \
//!     --max-new 30 --arm base --arm sycl:HAOMANA_SYCL_DENSE=1 \
//!     --gate ref30.toks --rounds 3
//!
//! 解析已有日志（无 GPU）：
//!   kernel_iter --parse-only /tmp/hmopt/logs/cur_plain.out --gate ref30.toks
//!
//! 选项：
//!   --bin <exe>            子进程可执行文件（默认取 gpu_gen 相对路径）
//!   --model/--ple <gguf>   传给 gpu_gen
//!   --tokens-file <file>   传给 gpu_gen（精确 prompt token id）
//!   --max-new <n>          生成 token 数（默认 30）
//!   --mtp                  加 `--mtp`（MTP 解码臂需要）
//!   --extra <arg>          额外透传给 gpu_gen（可重复）
//!   --env K=V              所有臂共用的环境变量（可重复）
//!   --budget <MB>          等价于 --env HAOMANA_VRAM_BUDGET_MB=<MB>（未显式给定时）
//!   --arm name[=K=V,K=V]   臂定义（可重复；第一个或 --base 指定的为基线）
//!   --base <name>          基线臂名（默认第一个）
//!   --rounds <n>           ABBA 轮数（默认 3；快筛用 1）
//!   --gate <toksfile>      参考 token 序列（逐 token 精确门）
//!   --json <path>          写机器可读结果（简单 JSON 文本）
//!   --etk                  输出 ETK kernel-iter 协议行 `KI ...` / `KI_PAIR ...`
//!   --metric <m>           KI us 取 decode（us/token，默认）/prefill/total

use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Clone, Debug)]
struct Arm {
    name: String,
    env: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
struct Parsed {
    total_s: Option<f64>,
    prefill_s: Option<f64>,
    decode_s: Option<f64>,
    decode_tok: Option<usize>,
    decode_ms_tok: Option<f64>,
    hit_pct: Option<f64>,
    mtp_rounds: Option<usize>,
    tokens: Vec<u32>,
    has_done: bool,
}

impl Parsed {
    /// Decode time per generated token: prefer `decode_s / decode_tok`
    /// (sub-ms precision; the `done` line's own ms/tok is rounded to integers)
    /// and fall back to the printed integer.
    fn ms_per_tok(&self) -> Option<f64> {
        match (self.decode_s, self.decode_tok) {
            (Some(ds), Some(n)) if n > 0 => Some(ds * 1000.0 / n as f64),
            _ => self.decode_ms_tok,
        }
    }
}

fn parse_run_output(text: &str) -> Parsed {
    let mut p = Parsed::default();
    for line in text.lines() {
        if line.starts_with("[step ") {
            if let Some(pos) = line.find("next=") {
                let rest = &line[pos + 5..];
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(v) = digits.parse::<u32>() {
                    p.tokens.push(v);
                }
            }
        } else if line.contains("[gpu_gen] done") {
            p.has_done = true;
            if let Some(v) = field_after(line, "done ", "s total") {
                p.total_s = v.parse().ok();
            }
            if let Some(v) = field_after(line, "prefill ", "s (") {
                p.prefill_s = v.parse().ok();
            }
            if let Some(v) = field_after(line, "decode ", "s (") {
                p.decode_s = v.parse().ok();
            }
            if let Some(pos) = line.find("decode ") {
                let rest = &line[pos..];
                if let Some(open) = rest.find('(') {
                    if let Some(close) = rest[open..].find(')') {
                        let inside = &rest[open + 1..open + close];
                        let parts: Vec<&str> = inside.split(',').collect();
                        if let Some(a) = parts.first() {
                            if let Ok(n) = a.trim().split_whitespace().next().unwrap_or("").parse::<usize>() {
                                p.decode_tok = Some(n);
                            }
                        }
                        if let Some(b) = parts.get(1) {
                            if let Ok(ms) = b.trim().split_whitespace().next().unwrap_or("").parse::<f64>() {
                                p.decode_ms_tok = Some(ms);
                            }
                        }
                    }
                }
            }
        } else if line.contains("[gpu_gen] expert cache:") {
            if let Some(open) = line.find('(') {
                let rest = &line[open + 1..];
                let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
                p.hit_pct = num.parse().ok();
            }
        } else if line.contains("[gpu_gen] mtp rounds=") {
            if let Some(v) = field_after(line, "rounds=", " ") {
                p.mtp_rounds = v.parse().ok();
            }
        }
    }
    p
}

fn field_after<'a>(line: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let p = line.find(start)? + start.len();
    let rest = &line[p..];
    let e = rest.find(end)?;
    Some(rest[..e].trim())
}

fn read_tokens_file(path: &str) -> Result<Vec<u32>, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut out = Vec::new();
    for part in s.split(|c: char| c == ',' || c.is_whitespace()) {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v: u32 = t.parse().map_err(|_| format!("bad token id {t:?} in {path}"))?;
        out.push(v);
    }
    Ok(out)
}

#[derive(Clone)]
struct RunOutcome {
    arm: String,
    wall_s: f64,
    exit_ok: bool,
    parsed: Parsed,
    stderr_tail: String,
}

struct Spec {
    bin: String,
    model: String,
    ple: String,
    tokens_file: String,
    max_new: usize,
    mtp: bool,
    extra: Vec<String>,
    common_env: Vec<(String, String)>,
    rounds: usize,
    /// ETK kernel-iter protocol (`KI ...` / `KI_PAIR ...` lines on stdout).
    etk: bool,
    /// Which timing feeds the KI `us` field: decode (us/token), prefill (us)
    /// or total (us).
    metric: String,
}

fn run_once(spec: &Spec, arm: &Arm) -> RunOutcome {
    let mut cmd = Command::new(&spec.bin);
    cmd.arg("--model").arg(&spec.model);
    if !spec.ple.is_empty() {
        cmd.arg("--ple").arg(&spec.ple);
    }
    cmd.arg("--tokens-file").arg(&spec.tokens_file);
    cmd.arg("--max-new").arg(spec.max_new.to_string());
    cmd.arg("--greedy");
    if spec.mtp {
        cmd.arg("--mtp");
    }
    for e in &spec.extra {
        cmd.arg(e);
    }
    for (k, v) in &spec.common_env {
        cmd.env(k, v);
    }
    for (k, v) in &arm.env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null());
    let t = Instant::now();
    let out = cmd.output();
    let wall_s = t.elapsed().as_secs_f64();
    match out {
        Ok(o) => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            let stderr = String::from_utf8_lossy(&o.stderr);
            let mut combined = String::with_capacity(stdout.len() + stderr.len());
            combined.push_str(&stdout);
            combined.push('\n');
            combined.push_str(&stderr);
            let parsed = parse_run_output(&combined);
            let exit_ok = o.status.success() && parsed.has_done;
            let tail: String = stderr
                .lines()
                .rev()
                .take(3)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join(" | ");
            RunOutcome { arm: arm.name.clone(), wall_s, exit_ok, parsed, stderr_tail: tail }
        }
        Err(e) => RunOutcome {
            arm: arm.name.clone(),
            wall_s,
            exit_ok: false,
            parsed: Parsed::default(),
            stderr_tail: format!("spawn failed: {e}"),
        },
    }
}

fn gate_check(got: &[u32], reference: &[u32]) -> (bool, String) {
    let n = got.len().min(reference.len());
    for i in 0..n {
        if got[i] != reference[i] {
            return (
                false,
                format!("mismatch at token {i}: got {} expect {}", got[i], reference[i]),
            );
        }
    }
    if got.len() != reference.len() {
        return (
            false,
            format!("length {} != reference {}", got.len(), reference.len()),
        );
    }
    (true, format!("{} tokens identical", got.len()))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Timing (in microseconds) of one run for the ETK KI protocol.
fn metric_us(p: &Parsed, metric: &str) -> Option<f64> {
    match metric {
        "prefill" => p.prefill_s.map(|v| v * 1e6),
        "total" => p.total_s.map(|v| v * 1e6),
        _ => p.ms_per_tok().map(|v| v * 1000.0),
    }
}

fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

fn usage() -> ! {
    eprintln!(
        "usage: kernel_iter --arm base --arm cand:K=V --tokens-file <f> --max-new N [...]\n\
         see source header for all options"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut parse_only: Option<String> = None;
    let mut gate_file: Option<String> = None;
    let mut json_path: Option<String> = None;
    let mut plan_only = false;
    let mut arm_specs: Vec<String> = Vec::new();
    let mut base_name: Option<String> = None;
    let mut spec = Spec {
        bin: "target/release/examples/gpu_gen.exe".to_string(),
        model: String::new(),
        ple: String::new(),
        tokens_file: String::new(),
        max_new: 30,
        mtp: false,
        extra: Vec::new(),
        common_env: Vec::new(),
        rounds: 3,
        etk: false,
        metric: "decode".to_string(),
    };
    let mut bad = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--parse-only" => {
                i += 1;
                if i >= args.len() { bad = true; break; }
                parse_only = Some(args[i].clone());
            }
            "--plan" => plan_only = true,
            "--bin" => { i += 1; spec.bin = args.get(i).cloned().unwrap_or_default(); }
            "--model" => { i += 1; spec.model = args.get(i).cloned().unwrap_or_default(); }
            "--ple" => { i += 1; spec.ple = args.get(i).cloned().unwrap_or_default(); }
            "--tokens-file" => { i += 1; spec.tokens_file = args.get(i).cloned().unwrap_or_default(); }
            "--max-new" => { i += 1; spec.max_new = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0); }
            "--mtp" => spec.mtp = true,
            "--etk" => spec.etk = true,
            "--metric" => { i += 1; if let Some(v) = args.get(i) { spec.metric = v.clone(); } }
            "--extra" => { i += 1; if let Some(v) = args.get(i) { spec.extra.push(v.clone()); } }
            "--env" => {
                i += 1;
                if let Some(kv) = args.get(i) {
                    if let Some((k, v)) = kv.split_once('=') {
                        spec.common_env.push((k.to_string(), v.to_string()));
                    } else { bad = true; }
                }
            }
            "--budget" => {
                i += 1;
                if let Some(mb) = args.get(i) {
                    spec.common_env.push(("HAOMANA_VRAM_BUDGET_MB".into(), mb.clone()));
                }
            }
            "--arm" => { i += 1; if let Some(v) = args.get(i) { arm_specs.push(v.clone()); } }
            "--base" => { i += 1; base_name = args.get(i).cloned(); }
            "--rounds" => { i += 1; spec.rounds = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(3).max(1); }
            "--gate" => { i += 1; gate_file = args.get(i).cloned(); }
            "--json" => { i += 1; json_path = args.get(i).cloned(); }
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown arg {other}");
                bad = true;
            }
        }
        i += 1;
    }
    if bad {
        usage();
    }

    // Parse-only mode
    if let Some(path) = parse_only {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("read {path}: {e}");
            std::process::exit(2);
        });
        let p = parse_run_output(&text);
        println!(
            "[kernel_iter] {path}: total={:?}s prefill={:?}s decode={:?}s tok={:?} ms/tok={:?} hit={:?}% mtp_rounds={:?} tokens={}",
            p.total_s, p.prefill_s, p.decode_s, p.decode_tok, p.ms_per_tok(), p.hit_pct,
            p.mtp_rounds, p.tokens.len()
        );
        if let Some(g) = &gate_file {
            let reference = read_tokens_file(g).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
            let (ok, msg) = gate_check(&p.tokens, &reference);
            println!("[kernel_iter] gate {}: {msg}", if ok { "PASS" } else { "FAIL" });
            if !ok {
                std::process::exit(1);
            }
        }
        return;
    }

    if arm_specs.is_empty() {
        eprintln!("[kernel_iter] need at least one --arm");
        usage();
    }
    if spec.model.is_empty() || spec.tokens_file.is_empty() {
        eprintln!("[kernel_iter] need --model and --tokens-file");
        usage();
    }
    let mut arms: Vec<Arm> = Vec::new();
    for s in &arm_specs {
        // `name`, `name=K=V,K=V` or `name:K=V,K=V`
        let pos = s.char_indices().find(|(_, c)| *c == '=' || *c == ':').map(|(i, _)| i);
        let (name, envs) = match pos {
            Some(i) => (s[..i].to_string(), parse_env_list(&s[i + 1..])),
            None => (s.clone(), Vec::new()),
        };
        arms.push(Arm { name, env: envs });
    }
    let base_idx = match &base_name {
        Some(n) => match arms.iter().position(|a| &a.name == n) {
            Some(idx) => idx,
            None => {
                eprintln!("[kernel_iter] --base {n} not in --arm list");
                std::process::exit(2);
            }
        },
        None => 0,
    };
    let reference = gate_file.as_ref().map(|g| {
        read_tokens_file(g).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        })
    });

    // Print plan
    println!(
        "[kernel_iter] {} arm(s): {}; base={}; rounds={}; max_new={}{}",
        arms.len(),
        arms.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", "),
        arms[base_idx].name,
        spec.rounds,
        spec.max_new,
        if spec.mtp { " (MTP)" } else { "" }
    );
    for a in &arms {
        if !a.env.is_empty() {
            println!(
                "  arm {}: env {}",
                a.name,
                a.env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
            );
        }
    }
    if plan_only {
        let order = schedule(&arms, base_idx);
        println!("[kernel_iter] ABBA schedule per round: {}", order.iter().map(|&i| arms[i].name.as_str()).collect::<Vec<_>>().join(" -> "));
        println!("[kernel_iter] total child runs: {}", order.len() * spec.rounds);
        return;
    }
    if !std::path::Path::new(&spec.bin).exists() {
        eprintln!("[kernel_iter] binary not found: {}", spec.bin);
        std::process::exit(2);
    }

    let base = &arms[base_idx];
    let cands: Vec<usize> = (0..arms.len()).filter(|&k| k != base_idx).collect();
    if cands.is_empty() {
        eprintln!("[kernel_iter] need at least one non-base arm");
        std::process::exit(2);
    }

    // Per-candidate result accumulators.
    struct CandAcc {
        idx: usize,
        decode_diffs: Vec<f64>,
        prefill_diffs: Vec<f64>,
        cand_ms_tok: Vec<f64>,
        base_ms_tok: Vec<f64>,
        cand_prefill: Vec<f64>,
        base_prefill: Vec<f64>,
        cand_hit: Vec<f64>,
        gates: Vec<(bool, String)>,
    }
    let mut accs: Vec<CandAcc> = cands
        .iter()
        .map(|&k| CandAcc {
            idx: k,
            decode_diffs: Vec::new(),
            prefill_diffs: Vec::new(),
            cand_ms_tok: Vec::new(),
            base_ms_tok: Vec::new(),
            cand_prefill: Vec::new(),
            base_prefill: Vec::new(),
            cand_hit: Vec::new(),
            gates: Vec::new(),
        })
        .collect();

    let mut all_runs: Vec<RunOutcome> = Vec::new();
    let mut gate_failed = false;
    let mut pair_id = 0usize;

    for r in 0..spec.rounds {
        println!("[kernel_iter] === round {}/{} ===", r + 1, spec.rounds);
        for acc in accs.iter_mut() {
            let cand = arms[acc.idx].clone();
            pair_id += 1;
            // ABBA: base, cand, cand, base
            let seq = [&arms[base_idx], &cand, &cand, &arms[base_idx]];
            let roles = ["base1", "cand", "cand", "base2"];
            let mut outs: Vec<RunOutcome> = Vec::with_capacity(4);
            for (si, a) in seq.iter().enumerate() {
                eprint!("[kernel_iter] round {} arm {} ... ", r + 1, a.name);
                let o = run_once(&spec, a);
                eprintln!(
                    "{} {:.2}s total {:.2}s prefill {:?} ms/tok hit {:?}% tok {}",
                    if o.exit_ok { "ok" } else { "FAIL" },
                    o.wall_s,
                    o.parsed.prefill_s.unwrap_or(f64::NAN),
                    o.parsed.ms_per_tok().map(|v| format!("{v:.2}")).unwrap_or_else(|| "?".into()),
                    o.parsed.hit_pct,
                    o.parsed.tokens.len()
                );
                if !o.exit_ok {
                    eprintln!("    stderr: {}", o.stderr_tail);
                }
                let mut exact = o.exit_ok;
                if let Some(ref_toks) = &reference {
                    let (ok, msg) = gate_check(&o.parsed.tokens, ref_toks);
                    if !ok {
                        gate_failed = true;
                        exact = false;
                        eprintln!("    gate FAIL ({}): {msg}", a.name);
                    }
                    acc.gates.push((ok, format!("{}: {msg}", a.name)));
                }
                if spec.etk {
                    let us = metric_us(&o.parsed, &spec.metric).unwrap_or(f64::NAN);
                    let stall = if o.exit_ok { 0 } else { 1 };
                    println!(
                        "KI v=1 L={} P={} arm={} us={:.3} p10={:.3} p90={:.3} exact={} role={} metric={} stall={}",
                        r + 1,
                        pair_id,
                        a.name,
                        us,
                        us,
                        us,
                        if exact { 1 } else { 0 },
                        roles[si],
                        spec.metric,
                        stall
                    );
                }
                outs.push(o);
            }
            all_runs.extend(outs.iter().cloned());

            if spec.etk {
                let b_us: Vec<f64> = [&outs[0], &outs[3]]
                    .iter()
                    .filter_map(|o| metric_us(&o.parsed, &spec.metric))
                    .collect();
                let c_us: Vec<f64> = [&outs[1], &outs[2]]
                    .iter()
                    .filter_map(|o| metric_us(&o.parsed, &spec.metric))
                    .collect();
                let pair_exact = reference
                    .as_ref()
                    .map(|ref_toks| {
                        [&outs[0], &outs[1], &outs[2], &outs[3]]
                            .iter()
                            .all(|o| o.exit_ok && gate_check(&o.parsed.tokens, ref_toks).0)
                    })
                    .unwrap_or(false);
                if b_us.len() == 2 && c_us.len() == 2 {
                    let bm = 0.5 * (b_us[0] + b_us[1]);
                    let cm = 0.5 * (c_us[0] + c_us[1]);
                    println!(
                        "KI_PAIR v=1 L={} P={} arm={} base={} us_base={:.3} us_cand={:.3} ratio={:.6} exact={} metric={}",
                        r + 1,
                        pair_id,
                        cand.name,
                        arms[base_idx].name,
                        bm,
                        cm,
                        cm / bm,
                        if pair_exact { 1 } else { 0 },
                        spec.metric
                    );
                } else {
                    println!(
                        "KI_PAIR v=1 L={} P={} arm={} base={} us_base=nan us_cand=nan ratio=nan exact=0 metric={} failed=1",
                        r + 1,
                        pair_id,
                        cand.name,
                        arms[base_idx].name,
                        spec.metric
                    );
                }
            }

            // Pair summary: base = mean(outs[0], outs[3]); cand = mean(outs[1], outs[2]).
            let b_dec: Vec<f64> = [&outs[0], &outs[3]]
                .iter()
                .filter_map(|o| o.parsed.ms_per_tok())
                .collect();
            let c_dec: Vec<f64> = [&outs[1], &outs[2]]
                .iter()
                .filter_map(|o| o.parsed.ms_per_tok())
                .collect();
            if b_dec.len() == 2 && c_dec.len() == 2 {
                let bm = 0.5 * (b_dec[0] + b_dec[1]);
                let cm = 0.5 * (c_dec[0] + c_dec[1]);
                acc.base_ms_tok.push(bm);
                acc.cand_ms_tok.push(cm);
                acc.decode_diffs.push(cm - bm);
                println!(
                    "  paired decode ms/tok: base {:.2} cand {:.2} diff {:+.2} ms/tok",
                    bm, cm, cm - bm
                );
            } else {
                println!("  paired decode ms/tok: incomplete (a run failed)");
            }
            let b_pre: Vec<f64> = [&outs[0], &outs[3]]
                .iter()
                .filter_map(|o| o.parsed.prefill_s)
                .collect();
            let c_pre: Vec<f64> = [&outs[1], &outs[2]]
                .iter()
                .filter_map(|o| o.parsed.prefill_s)
                .collect();
            if b_pre.len() == 2 && c_pre.len() == 2 {
                let bm = 0.5 * (b_pre[0] + b_pre[1]);
                let cm = 0.5 * (c_pre[0] + c_pre[1]);
                acc.base_prefill.push(bm);
                acc.cand_prefill.push(cm);
                acc.prefill_diffs.push(cm - bm);
                println!("  paired prefill s:     base {:.3} cand {:.3} diff {:+.3} s", bm, cm, cm - bm);
            }
            for o in [&outs[1], &outs[2]] {
                if let Some(h) = o.parsed.hit_pct {
                    acc.cand_hit.push(h);
                }
            }
        }
    }

    println!("\n[kernel_iter] === summary ===");
    let mut dec_exit = if gate_failed { 1 } else { 0 };
    for acc in &accs {
        let name = &arms[acc.idx].name;
        let wins = acc.decode_diffs.iter().filter(|d| **d < 0.0).count();
        let mean_diff = if acc.decode_diffs.is_empty() {
            f64::NAN
        } else {
            acc.decode_diffs.iter().sum::<f64>() / acc.decode_diffs.len() as f64
        };
        println!(
            "arm {name}: decode base med {:.2} ms/tok -> cand med {:.2} ms/tok, paired diff mean {:+.2} (min {:+.2} max {:+.2}), cand faster {}/{} rounds",
            median(acc.base_ms_tok.clone()),
            median(acc.cand_ms_tok.clone()),
            mean_diff,
            acc.decode_diffs.iter().cloned().fold(f64::INFINITY, f64::min),
            acc.decode_diffs.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            wins,
            acc.decode_diffs.len()
        );
        if !acc.prefill_diffs.is_empty() {
            let mp = acc.prefill_diffs.iter().sum::<f64>() / acc.prefill_diffs.len() as f64;
            println!(
                "  prefill: base med {:.3} s -> cand med {:.3} s, paired diff mean {:+.3} s",
                median(acc.base_prefill.clone()),
                median(acc.cand_prefill.clone()),
                mp
            );
        }
        if !acc.cand_hit.is_empty() {
            println!(
                "  expert cache hit: cand {}% (base {}%)",
                median(acc.cand_hit.clone()),
                all_runs
                    .iter()
                    .filter(|o| o.arm == base.name)
                    .filter_map(|o| o.parsed.hit_pct)
                    .collect::<Vec<_>>()
                    .first()
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "?".into())
            );
        }
        if !acc.gates.is_empty() {
            let fails: Vec<&(bool, String)> = acc.gates.iter().filter(|(ok, _)| !ok).collect();
            if fails.is_empty() {
                println!("  gate: PASS ({} checks)", acc.gates.len());
            } else {
                for (_, msg) in fails.iter().take(3) {
                    println!("  gate: FAIL {msg}");
                }
                dec_exit = 1;
            }
        }
    }
    if reference.is_none() {
        println!("  gate: (no --gate reference given)");
    }

    if let Some(p) = json_path {
        let mut j = String::from("{\n  \"arms\": [\n");
        for (k, acc) in accs.iter().enumerate() {
            let comma = if k + 1 == accs.len() { "" } else { "," };
            j.push_str(&format!(
                "    {{\"name\": \"{}\", \"decode_ms_tok_base_median\": {}, \"decode_ms_tok_cand_median\": {}, \"paired_decode_diff_mean\": {}, \"paired_prefill_diff_mean\": {}, \"gate_ok\": {}}}{}\n",
                arms[acc.idx].name,
                median(acc.base_ms_tok.clone()),
                median(acc.cand_ms_tok.clone()),
                if acc.decode_diffs.is_empty() { f64::NAN } else { acc.decode_diffs.iter().sum::<f64>() / acc.decode_diffs.len() as f64 },
                if acc.prefill_diffs.is_empty() { f64::NAN } else { acc.prefill_diffs.iter().sum::<f64>() / acc.prefill_diffs.len() as f64 },
                acc.gates.iter().all(|(ok, _)| *ok),
                comma
            ));
        }
        j.push_str("  ]\n}\n");
        if let Err(e) = std::fs::write(&p, j) {
            eprintln!("[kernel_iter] write {p}: {e}");
        } else {
            println!("[kernel_iter] wrote {p}");
        }
    }
    if dec_exit != 0 {
        std::process::exit(dec_exit);
    }
}

/// Per-round order: for each candidate, base -> cand -> cand -> base.
fn schedule(arms: &[Arm], base_idx: usize) -> Vec<usize> {
    let mut v = Vec::new();
    for k in 0..arms.len() {
        if k == base_idx {
            continue;
        }
        v.extend_from_slice(&[base_idx, k, k, base_idx]);
    }
    v
}

fn parse_env_list(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((k, v)) = p.split_once('=') {
            out.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}
