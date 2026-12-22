//! GPU (Level Zero) generation with the HaoMana Rust engine.
//!
//! Same CLI as cpu_gen but runs all matvecs through the AOT device kernels:
//!   gpu_gen --model trunk.gguf [--ple shard2.gguf] (--tokens "1,2,3" | --prompt "text")
//!           [--max-new 16] [--greedy] [--temp 0.7] [--seed 1] [--dump-logits out.f32]

use haomana_engine::gpu::GpuModel;
use haomana_engine::Session;
use std::io::Write;
use std::time::Instant;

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
    static SAMPLE_IDX: std::cell::RefCell<Vec<usize>> = std::cell::RefCell::new(Vec::new());
}

fn sample(logits: &[f32], temp: f32, greedy: bool, rng: &mut Rng) -> usize {
    if greedy || temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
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
                return idx[j];
            }
        }
        idx[probs.len() - 1]
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path = String::new();
    let mut ple_path: Option<String> = None;
    let mut tokens_arg: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut max_new: usize = 8;
    let mut greedy = false;
    let mut temp = 0.7f32;
    let mut seed: u64 = 1;
    let mut dump: Option<String> = None;
    let mut mtp_flag = false;
    let mut mtp_dir_arg: Option<String> = None;
    let mut mtp_drafts: Option<usize> = None;
    let mut dflash_dir_arg: Option<String> = None;
    let mut dflash_eval: usize = 0;
    let mut save_session: Option<String> = None;
    let mut load_session: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_path = args[i].clone(); }
            "--ple" => { i += 1; ple_path = Some(args[i].clone()); }
            "--tokens" => { i += 1; tokens_arg = Some(args[i].clone()); }
            "--tokens-file" => {
                i += 1;
                let s = std::fs::read_to_string(&args[i]).expect("read tokens file");
                tokens_arg = Some(s);
            }
            "--prompt" => { i += 1; prompt = Some(args[i].clone()); }
            "--max-new" => { i += 1; max_new = args[i].parse().unwrap(); }
            "--greedy" => greedy = true,
            "--temp" => { i += 1; temp = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--dump-logits" => { i += 1; dump = Some(args[i].clone()); }
            "--mtp" => mtp_flag = true,
            "--mtp-dir" => { i += 1; mtp_dir_arg = Some(args[i].clone()); }
            "--mtp-drafts" => { i += 1; mtp_drafts = Some(args[i].parse().unwrap()); }
            "--dflash" => { i += 1; dflash_dir_arg = Some(args[i].clone()); }
            "--dflash-eval" => { i += 1; dflash_eval = args[i].parse().unwrap(); }
            "--save-session" => { i += 1; save_session = Some(args[i].clone()); }
            "--load-session" => { i += 1; load_session = Some(args[i].clone()); }
            other => { eprintln!("unknown arg {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    // Tokenize before loading so the engine can size its prefill arena to the
    // prompt length (short prompts leave the spare VRAM to the expert cache).
    let prompt_ids: Vec<i32> = if let Some(t) = tokens_arg {
        t.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
    } else if let Some(p) = prompt.as_deref() {
        let g = haomana_gguf::Gguf::open(&model_path).expect("open model for tokenizer");
        let tok = haomana_gguf::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
        tok.encode(p).into_iter().map(|v| v as i32).collect()
    } else {
        eprintln!("need --tokens or --prompt");
        std::process::exit(2);
    };
    let t0 = Instant::now();
    let mtp_dir = if let Some(d) = mtp_dir_arg {
        Some(std::path::PathBuf::from(d))
    } else {
        haomana_engine::gpu::resolve_mtp_dir(std::path::Path::new(&model_path), mtp_flag)
    };
    let dflash_dir = if let Some(d) = dflash_dir_arg {
        Some(std::path::PathBuf::from(d))
    } else {
        haomana_engine::gpu::resolve_dflash_dir(std::path::Path::new(&model_path), false)
    };
    let ctx_cap: usize = std::env::var("HAOMANA_MAX_SEQ")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(8192);
    let model = GpuModel::load_with_spec_for_prompt(
        &model_path,
        ple_path.as_deref(),
        ctx_cap,
        mtp_dir.as_deref(),
        mtp_drafts,
        dflash_dir.as_deref(),
        prompt_ids.len(),
    )
    .expect("load gpu model");
    eprintln!("[gpu_gen] loaded in {:.2}s", t0.elapsed().as_secs_f32());
    let cfg = model.model.cfg.clone();
    println!("[gpu_gen] prompt {} tokens: {:?}", prompt_ids.len(), prompt_ids);
    let mut sess = Session::new(&model.model);
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1));
    let mut produced = Vec::new();
    let start = Instant::now();
    let mut prefill_s = 0f64;
    let mut decode_s = 0f64;
    let mut decode_n = 0usize;
    let mut logits = Vec::new();
    let mut hydrated = false;
    if let Some(ref p) = load_session {
        let ts = Instant::now();
        match model.load_session(&mut sess, std::path::Path::new(p)) {
            Ok((l, st)) => {
                logits = l;
                prefill_s = ts.elapsed().as_secs_f64();
                hydrated = true;
                eprintln!(
                    "[gpu_gen] hydrated {} tokens from {p} in {:.1} ms ({:.1} MiB, {:.2} s wall)",
                    st.tokens,
                    st.io_ms,
                    st.bytes as f64 / 1048576.0,
                    prefill_s
                );
            }
            Err(e) => {
                eprintln!("[gpu_gen] hydration failed ({e}); falling back to full prefill");
            }
        }
    }
    if !prompt_ids.is_empty() && !hydrated {
        let ts = Instant::now();
        logits = model.prefill_tokens(&mut sess, &prompt_ids).expect("prefill");
        prefill_s = ts.elapsed().as_secs_f64();
        if let Some(ref p) = dump {
            let mut f = std::fs::File::create(p).expect("dump");
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            f.write_all(&bytes).unwrap();
            println!("[gpu_gen] dumped last prefill logits -> {p}");
        }
    }
    if let Some(ref p) = save_session {
        if sess.pos > 0 && !logits.is_empty() {
            let ts = Instant::now();
            match model.save_session(&sess, &logits, std::path::Path::new(p)) {
                Ok(st) => eprintln!(
                    "[gpu_gen] saved session {} tokens to {p} in {:.1} ms ({:.1} MiB)",
                    st.tokens,
                    ts.elapsed().as_secs_f64() * 1e3,
                    st.bytes as f64 / 1048576.0
                ),
                Err(e) => eprintln!("[gpu_gen] save session failed: {e}"),
            }
        }
    }
    if dflash_eval > 0 && model.dflash_loaded() && !logits.is_empty() {
        // Offline draft acceptance evaluation against the plain greedy target:
        // keep the DFlash context updated by plain forward_token, and compare
        // each draft block's predictions with the reference continuation.
        let mut pending = sample(&logits, 0.0, true, &mut rng) as i32;
        let mut seq: Vec<i32> = prompt_ids.clone();
        seq.push(pending);
        let mut drafts_all: Vec<Vec<i32>> = Vec::with_capacity(dflash_eval);
        let t_eval = Instant::now();
        for step in 0..dflash_eval {
            let pos = sess.pos;
            let drafts = model.dflash_draft_block(pending, pos).expect("dflash draft block");
            drafts_all.push(drafts);
            logits = model.forward_token(&mut sess, pending).expect("ref forward");
            pending = sample(&logits, 0.0, true, &mut rng) as i32;
            seq.push(pending);
            if step == 0 {
                eprintln!("[dflash-eval] first pos={pos} anchor={} drafts={:?}", seq[prompt_ids.len()], drafts_all[0]);
            }
        }
        let eval_s = t_eval.elapsed().as_secs_f64();
        let maxd = drafts_all.first().map(|v| v.len()).unwrap_or(0);
        let mut correct = vec![0usize; maxd];
        let mut prefix_hist = vec![0usize; maxd + 1];
        let mut prefix_sum = 0usize;
        let n = drafts_all.len();
        for i in 0..n {
            let anchor_idx = prompt_ids.len() + i;
            let mut a = 0usize;
            for j in 0..maxd {
                let exp = seq.get(anchor_idx + 1 + j).copied();
                if exp == Some(drafts_all[i][j]) {
                    correct[j] += 1;
                }
                if a == j && exp == Some(drafts_all[i][j]) {
                    a += 1;
                }
            }
            prefix_hist[a] += 1;
            prefix_sum += a;
        }
        let rates: Vec<String> = (0..maxd)
            .map(|j| format!("{:.1}%", 100.0 * correct[j] as f64 / n.max(1) as f64))
            .collect();
        eprintln!(
            "[dflash-eval] steps={} block={} maxd={} elapsed={:.2}s per-pos={:?} rates={:?} hist={:?} avg_accepted={:.2} AL={:.2}",
            n,
            maxd + 1,
            maxd,
            eval_s,
            correct,
            rates,
            prefix_hist,
            prefix_sum as f64 / n.max(1) as f64,
            1.0 + prefix_sum as f64 / n.max(1) as f64,
        );
        return;
    }
    let use_spec = (model.dflash_loaded() || model.mtp_loaded()) && (greedy || temp <= 0.0) && !prompt_ids.is_empty() && !logits.is_empty();
    if std::env::var_os("HAOMANA_LAUNCH_PROF").is_some() {
        let _ = model.launch_prof_take();
    }
    if use_spec {
        let use_dflash = model.dflash_loaded();
        if use_dflash {
            model.dflash_spec_begin(&sess).expect("dflash spec begin");
        } else {
            model.spec_begin(&sess).expect("spec begin");
        }
        let mut next_id = sample(&logits, temp, greedy, &mut rng);
        let mut step = 0usize;
        let mut rounds = 0usize;
        'spec: while produced.len() < max_new {
            let ts = Instant::now();
            let out = if use_dflash {
                model.dflash_spec_step(&mut sess, next_id as i32).expect("dflash spec step")
            } else {
                model.spec_step(&mut sess, next_id as i32).expect("spec step")
            };
            decode_s += ts.elapsed().as_secs_f64();
            rounds += 1;
            for &id in out.emitted.iter() {
                let idu = id as u32;
                println!(
                    "[step {}] pos={} next={} ({:?})",
                    step,
                    sess.pos,
                    idu,
                    model.model.tok.token_text(idu).unwrap_or("?")
                );
                step += 1;
                produced.push(idu);
                decode_n += 1;
                if Some(idu) == model.model.tok.eos_id || produced.len() >= max_new {
                    break 'spec;
                }
            }
            next_id = out.next_token as usize;
        }
        if use_dflash {
            eprintln!(
                "[gpu_gen] dflash rounds={} emitted={} {}",
                rounds,
                produced.len(),
                model.dflash_stats_line().unwrap_or_default()
            );
        } else {
            eprintln!("[gpu_gen] mtp rounds={} emitted={}", rounds, produced.len());
        }
    } else {
        for step in 0..max_new {
            let next_id = sample(&logits, temp, greedy, &mut rng);
            println!(
                "[step {}] pos={} next={} ({:?})",
                step,
                sess.pos.saturating_sub(1),
                next_id,
                model.model.tok.token_text(next_id as u32).unwrap_or("?")
            );
            produced.push(next_id as u32);
            if Some(next_id as u32) == model.model.tok.eos_id {
                break;
            }
            if produced.len() >= max_new {
                break;
            }
            let ts = Instant::now();
            logits = model.forward_token(&mut sess, next_id as i32).expect("forward");
            if std::env::var_os("HAOMANA_STEP_TOPLOG").is_some() {
                let mut top: Vec<(f32, u32)> = Vec::new();
                for (i, &v) in logits.iter().enumerate() {
                    if top.len() < 5 {
                        top.push((v, i as u32));
                        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                    } else if v > top[4].0 {
                        top[4] = (v, i as u32);
                        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                    }
                }
                eprintln!("[decode-toplog] pos={} top={:?}", sess.pos - 1, top);
            }
            decode_s += ts.elapsed().as_secs_f64();
            decode_n += 1;
        }
    }
    let total = start.elapsed().as_secs_f32();
    let text = model.model.tok.decode(&produced);
    println!(
        "\n[gpu_gen] done {:.2}s total; prefill {:.2}s ({} tok, {:.0} ms/tok), decode {:.2}s ({} tok, {:.0} ms/tok)",
        total,
        prefill_s,
        prompt_ids.len(),
        prefill_s * 1e3 / prompt_ids.len().max(1) as f64,
        decode_s,
        decode_n,
        if decode_n > 0 { decode_s * 1e3 / decode_n as f64 } else { 0.0 }
    );
    println!("---\n{text}\n---");
    let (h, m) = model.cache_stats();
    println!("[gpu_gen] expert cache: {} hits / {} misses ({:.1}% hit)", h, m, 100.0 * h as f64 / (h + m).max(1) as f64);
    if let Some(line) = model.stats_take() {
        println!("[gpu-stats] {line}");
    }
    if std::env::var_os("HAOMANA_LAUNCH_PROF").is_some() {
        let v = model.launch_prof_take();
        let tot: u64 = v.iter().map(|x| x.1).sum();
        let n = decode_n.max(1) as f64;
        println!("[launch-prof] decode tokens={} total={} per_tok={:.1}", decode_n, tot, tot as f64 / n);
        for (name, cnt) in v {
            println!("[launch-prof]   {:24} {:8} ({:.2}/tok)", name, cnt, cnt as f64 / n);
        }
    }
    let _ = cfg;
    if let Ok(ms) = std::env::var("HAOMANA_GEN_HOLD_MS") {
        if let Ok(ms) = ms.trim().parse::<u64>() {
            eprintln!("[gpu_gen] holding process for {ms} ms (idle trimmer test)");
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}
