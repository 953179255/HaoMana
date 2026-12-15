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

fn sample(logits: &[f32], temp: f32, greedy: bool, rng: &mut Rng) -> usize {
    if greedy || temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(20);
    let mx = logits[idx[0]];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - mx) / temp).exp()).collect();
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
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_path = args[i].clone(); }
            "--ple" => { i += 1; ple_path = Some(args[i].clone()); }
            "--tokens" => { i += 1; tokens_arg = Some(args[i].clone()); }
            "--prompt" => { i += 1; prompt = Some(args[i].clone()); }
            "--max-new" => { i += 1; max_new = args[i].parse().unwrap(); }
            "--greedy" => greedy = true,
            "--temp" => { i += 1; temp = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--dump-logits" => { i += 1; dump = Some(args[i].clone()); }
            other => { eprintln!("unknown arg {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    let t0 = Instant::now();
    let model = GpuModel::load(&model_path, ple_path.as_deref()).expect("load gpu model");
    eprintln!("[gpu_gen] loaded in {:.2}s", t0.elapsed().as_secs_f32());
    let cfg = model.model.cfg.clone();
    let prompt_ids: Vec<i32> = if let Some(t) = tokens_arg {
        t.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect()
    } else if let Some(p) = prompt {
        model.model.tok.encode(&p).into_iter().map(|v| v as i32).collect()
    } else {
        eprintln!("need --tokens or --prompt");
        std::process::exit(2);
    };
    println!("[gpu_gen] prompt {} tokens: {:?}", prompt_ids.len(), prompt_ids);
    let mut sess = Session::new(&model.model);
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1));
    let mut next: i32 = 0;
    let mut produced = Vec::new();
    let start = Instant::now();
    let mut prefill_s = 0f64;
    let mut decode_s = 0f64;
    let mut decode_n = 0usize;
    for step in 0..prompt_ids.len() + max_new {
        let tok = if step < prompt_ids.len() { prompt_ids[step] } else { next };
        let ts = Instant::now();
        let logits = model.forward_token(&mut sess, tok).expect("forward");
        let dt = ts.elapsed().as_secs_f32();
        if step < prompt_ids.len() {
            prefill_s += dt as f64;
        } else {
            decode_s += dt as f64;
            decode_n += 1;
        }
        let next_id = sample(&logits, temp, greedy || step < prompt_ids.len() - 1, &mut rng);
        if step < prompt_ids.len() - 1 {
            continue;
        }
        if step == prompt_ids.len() - 1 {
            if let Some(ref p) = dump {
                let mut f = std::fs::File::create(p).expect("dump");
                let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&bytes).unwrap();
                println!("[gpu_gen] dumped last prefill logits -> {p} ({:.1} ms)", dt * 1e3);
            }
        }
        println!(
            "[step {}] pos={} tok={} next={} ({:?}) {:.3}s",
            step,
            sess.pos - 1,
            tok,
            next_id,
            model.model.tok.token_text(next_id as u32).unwrap_or("?"),
            dt
        );
        if step >= prompt_ids.len() - 1 {
            produced.push(next_id as u32);
            if Some(next_id as u32) == model.model.tok.eos_id {
                break;
            }
            if produced.len() >= max_new {
                break;
            }
            next = next_id as i32;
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
    let _ = cfg;
}
