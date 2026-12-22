//! Hydration correctness check: in one model process, prefill a prompt, save a
//! session snapshot, generate N greedy tokens (A), then restore the snapshot
//! into a fresh Session and generate N tokens again (B). With the expert cache
//! frozen (`HAOMANA_CACHE_FREEZE=1` + `HAOMANA_PFILL_NO_FILL=1`) both runs see
//! the same cache mapping, so any A/B token difference is a missing or wrong
//! piece of hydrated state.
//!
//! Usage: hydrate_check <model.gguf> <ple.gguf> <tokens-file> <n-gen> <snapshot-path>

use haomana_engine::gpu::GpuModel;
use haomana_engine::Session;
use std::time::Instant;

fn argmax(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as i32)
        .unwrap_or(0)
}

fn gen(model: &GpuModel, s: &mut Session, logits0: &[f32], n: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(n);
    let mut logits = logits0.to_vec();
    for _ in 0..n {
        let t = argmax(&logits);
        out.push(t);
        logits = model.forward_token(s, t).expect("forward_token");
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: hydrate_check <model> <ple> <tokens-file> <n-gen> <snapshot>");
        std::process::exit(2);
    }
    let prompt: Vec<i32> = std::fs::read_to_string(&a[3])
        .unwrap()
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let ngen: usize = a[4].parse().unwrap();
    let snap = std::path::Path::new(&a[5]);
    let model = GpuModel::load_with_spec_for_prompt(&a[1], Some(a[2].as_str()), 8192, None, None, None, prompt.len())
        .expect("load");
    let mut s1 = Session::new(&model.model);
    let t0 = Instant::now();
    let logits0 = model.prefill_tokens(&mut s1, &prompt).expect("prefill");
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ts = Instant::now();
    let st = model.save_session(&s1, &logits0, snap).expect("save_session");
    let save_ms = ts.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[hydrate-check] prefill {:.1} ms; save {} MiB in {:.1} ms ({} tokens)",
        prefill_ms,
        st.bytes / 1048576,
        save_ms,
        st.tokens
    );
    let a_toks = gen(&model, &mut s1, &logits0, ngen);
    let mut s2 = Session::new(&model.model);
    let tl = Instant::now();
    let (logits2, st2) = model.load_session(&mut s2, snap).expect("load_session");
    let load_ms = tl.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[hydrate-check] load {} MiB in {:.1} ms ({} tokens) = {:.1}x faster than prefill",
        st2.bytes / 1048576,
        load_ms,
        st2.tokens,
        prefill_ms / load_ms.max(0.001)
    );
    let b_toks = gen(&model, &mut s2, &logits2, ngen);
    if a_toks == b_toks {
        println!("[hydrate-check] PASS: {} tokens identical", ngen);
    } else {
        let k = a_toks.iter().zip(b_toks.iter()).position(|(x, y)| x != y).unwrap_or(ngen);
        println!(
            "[hydrate-check] FAIL at token {k}: A={:?} B={:?}\nA={:?}\nB={:?}",
            &a_toks[k..],
            &b_toks[k..],
            a_toks,
            b_toks
        );
        std::process::exit(1);
    }
}
