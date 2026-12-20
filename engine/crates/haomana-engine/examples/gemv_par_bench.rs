//! Parallel scaling of the IQ4_XS GEMV kernel over mmap'd random expert slices.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let layers = 40usize;
    let ff = 512usize;
    let n = 2048usize;
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    for l in 0..layers {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
    }
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let nu = 10usize;
    let mut rng = 0x12345678u64;
    let mut rnd = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut experts: Vec<Vec<usize>> = Vec::new();
    let threads = rayon::current_num_threads();
    let same = std::env::var_os("SAME").is_some();
    for round in 0..4 {
        // fresh random experts every round (cold in L3)
        if !(same && round > 0) {
        experts.clear();
        for _ in 0..layers {
            let mut u = Vec::new();
            while u.len() < nu {
                let e = (rnd() % 256) as usize;
                if !u.contains(&e) {
                    u.push(e);
                }
            }
            experts.push(u);
        }
        }
        let t = Instant::now();
        let mut out = vec![vec![0f32; nu * 2 * ff]; layers];
        for l in 0..layers {
            let es = &experts[l];
            let g_ = &gates[l];
            let u_ = &ups[l];
            let cr: usize = std::env::var("CHUNK_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(ff);
            let nch = ff / cr;
            let rb = (n / 256) * 136;
            let mut outs: Vec<Vec<f32>> = vec![vec![0f32; nu * 2 * ff]; 1];
            let op = outs[0].as_mut_ptr() as usize;
            (0..nu * 2 * nch).into_par_iter().for_each(|ci| {
                let u = ci / (2 * nch);
                let rem = ci % (2 * nch);
                let mat = rem / nch;
                let r0 = (rem % nch) * cr;
                let e = es[u];
                let w = if mat == 0 { g_ } else { u_ };
                let slice = w.rows_bytes(e * ff, ff);
                let sub = unsafe { std::slice::from_raw_parts(slice.as_ptr().add(r0 * rb), cr * rb) };
                let out = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(mat * ff + r0), cr) };
                cpu_gemv::gemv_iq4_xs_q8(sub, cr, &xq, out);
            });
            std::hint::black_box(&outs);
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let bytes = (layers * nu * 2 * ff * (n / 256) * 136) as f64;
        println!("round{round} threads={threads} gemv: {ms:.1} ms -> {:.2} GB/s (out {:.2})", bytes / 1e9 / (ms / 1e3), out[0][0]);
        let t = Instant::now();
        let mut acc = 0u64;
        for l in 0..layers {
            let es = &experts[l];
            let g_ = &gates[l];
            let u_ = &ups[l];
            let s: u64 = (0..nu * 2).into_par_iter().map(|ci| {
                let e = es[ci / 2];
                let w = if ci % 2 == 0 { g_ } else { u_ };
                let slice = w.rows_bytes(e * ff, ff);
                let mut a = 0u64;
                let mut i = 0;
                while i + 64 <= slice.len() {
                    a ^= unsafe { (slice.as_ptr().add(i) as *const u64).read_unaligned() };
                    i += 64;
                }
                a
            }).sum();
            acc ^= s;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("round{round} threads={threads} raw : {ms:.1} ms -> {:.2} GB/s (acc={acc:x})", bytes / 1e9 / (ms / 1e3));

        // Mimic cpu_mt_bench exactly: per-layer fresh output buffer + separate layer barriers.
        let t = Instant::now();
        let mut rg = 0.0f64;
        for l in 0..layers {
            let es = &experts[l];
            let g_ = &gates[l];
            let u_ = &ups[l];
            let tgt: usize = std::env::var("TGT_G").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
            let target = tgt.div_ceil((nu * 2).min(32)).max(1);
            let mut chunks = 1usize;
            while chunks * 2 <= target && ff % (chunks * 2) == 0 {
                chunks *= 2;
            }
            let chunk = (ff / chunks).max(1);
            let gcp = ff / chunk;
            let mut gu: Vec<f32> = vec![0f32; nu * 2 * ff];
            let gp = gu.as_mut_ptr() as usize;
            let t0 = Instant::now();
            (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                let u = ci / (2 * gcp);
                let rem = ci % (2 * gcp);
                let mat = rem / gcp;
                let r0 = (rem % gcp) * chunk;
                let e = es[u];
                let w = if mat == 0 { g_ } else { u_ };
                let slice = w.rows_bytes(e * ff, ff);
                let ptr = slice.as_ptr() as usize;
                let rb = (n / 256) * 136;
                let sub = unsafe { std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb) };
                let idx = mat * ff + r0;
                let out = unsafe { std::slice::from_raw_parts_mut((gp as *mut f32).add(idx), chunk) };
                cpu_gemv::gemv_iq4_xs_q8(sub, chunk, &xq, out);
            });
            rg += t0.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&gu);
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("round{round} threads={threads} mt-like: total={ms:.1}ms par={rg:.1}ms -> {:.2} GB/s (out {:.2})", bytes / 1e9 / (ms / 1e3), 0.0);
    }
}
