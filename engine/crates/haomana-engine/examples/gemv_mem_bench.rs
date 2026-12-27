//! Isolate memory vs compute for the verify-window CPU miss path:
//! same 40-layer x 14-expert slices from the mmap; compare raw xor scan,
//! single-token GEMV, and shared-weight multi-token GEMV.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open(&std::env::args().nth(1).unwrap_or_else(|| "G:/AI/strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into())).expect("open");
    let ff = 512usize;
    let n = 2048usize;
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for l in 0..40 {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
        downs.push(Weight::new(&g, &format!("blk.{l}.ffn_down_exps.weight")).unwrap());
    }
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|t| (0..n).map(|i| ((i + t * 17) as f32 * 0.0013).sin()).collect())
        .collect();
    let xqs: Vec<cpu_gemv::Q8Vec> = xs.iter().map(|x| cpu_gemv::quantize_q8(x)).collect();
    let nu = 14usize;
    // raw scan
    for mode in ["raw", "gemv"] {
        let mut tot = 0f64;
        let reps = 3;
        for rep in 0..reps {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for layer in 0..40usize {
                let seed = rep * 131 + layer * 17;
                if mode == "raw" {
                    let exps: Vec<usize> = (0..nu).map(|u| (u * 37 + seed) % 256).collect();
                    // 2 matrices per expert
                    let mut parts: Vec<(usize, usize)> = Vec::new();
                    for &e in exps.iter() {
                        for w in [&gates[layer], &ups[layer]] {
                            let s = w.rows_bytes(e * ff, ff);
                            parts.push((s.as_ptr() as usize, s.len()));
                        }
                        let s = downs[layer].rows_bytes(e * n, n);
                        parts.push((s.as_ptr() as usize, s.len()));
                    }
                    let a: u64 = parts.par_iter().map(|&(p, len)| {
                        let mut s = 0u64;
                        let mut i = 0usize;
                        while i + 64 <= len {
                            unsafe {
                                s ^= (((p + i) as *const u64)).read_unaligned();
                                s ^= (((p + i + 32) as *const u64)).read_unaligned();
                            }
                            i += 64;
                        }
                        s
                    }).sum();
                    acc ^= a;
                } else {
                    let exps: Vec<usize> = (0..nu).map(|u| (u * 37 + seed) % 256).collect();
                    let mut gu = vec![0f32; nu * 2 * ff];
                    let gub = gu.as_mut_ptr() as usize;
                    let chunk = 64usize;
                    let gcp = ff / chunk;
                    (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                        let u = ci / (2 * gcp);
                        let rem = ci % (2 * gcp);
                        let mat = rem / gcp;
                        let r0 = (rem % gcp) * chunk;
                        let e = exps[u];
                        let w = if mat == 0 { &gates[layer] } else { &ups[layer] };
                        let slice = w.rows_bytes(e * ff + r0, chunk);
                        let idx = u * 2 * ff + mat * ff + r0;
                        let out = unsafe { std::slice::from_raw_parts_mut((gub as *mut f32).add(idx), chunk) };
                        cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xqs[0], out);
                    });
                    let mut dn = vec![0f32; nu * n];
                    let dnb = dn.as_mut_ptr() as usize;
                    let dchunk = 64usize;
                    let dcp = n / dchunk;
                    (0..nu * dcp).into_par_iter().for_each(|ci| {
                        let u = ci / dcp;
                        let r0 = (ci % dcp) * dchunk;
                        let e = exps[u];
                        let slice = downs[layer].rows_bytes(e * n + r0, dchunk);
                        let idx = u * n + r0;
                        let out = unsafe { std::slice::from_raw_parts_mut((dnb as *mut f32).add(idx), dchunk) };
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, &xqs[0], out);
                    });
                    std::hint::black_box(&gu);
                    std::hint::black_box(&dn);
                }
            }
            std::hint::black_box(acc);
            tot += t0.elapsed().as_secs_f64() * 1e3;
        }
        let ms = tot / reps as f64;
        let bytes = 40.0 * nu as f64 * (2.0 * ff as f64 * 1088.0 + n as f64 * 288.0);
        println!("{mode}: 40 layers {ms:.1} ms -> {:.1} GB/s (threads={})", bytes / 1e6 / ms, rayon::current_num_threads());
    }
}
