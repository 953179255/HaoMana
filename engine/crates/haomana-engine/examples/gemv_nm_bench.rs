//! Time the CPU miss-compute pattern for small nm (1..4 experts per layer):
//! gu (2*512 rows IQ4_XS) + down (2048 rows Q4_K) using rayon par chunks.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let ff = 512usize;
    let n = 2048usize;
    let gate = Weight::new(&g, "blk.5.ffn_gate_exps.weight").unwrap();
    let up = Weight::new(&g, "blk.5.ffn_up_exps.weight").unwrap();
    let down = Weight::new(&g, "blk.5.ffn_down_exps.weight").unwrap();
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let grb = (n / 256) * 136;
    let drb = (n / 256) * 144; // down_rb = 288 (n=2048, 144 per 256)
    let _ = drb;
    let drb = 288usize;
    for nm in [1usize, 2, 3, 4, 8, 12] {
        let exps: Vec<usize> = (0..nm).map(|i| (i * 37 + 11) % 256).collect();
        for min_chunk in [128usize, 64, 32] {
            let reps = 30;
            let t = Instant::now();
            for _ in 0..reps {
                let chunk = {
                    let target = (16 * rayon::current_num_threads()).div_ceil((nm * 2).min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && ff % (chunks * 2) == 0 && ff / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (ff / chunks).max(1)
                };
                let gcp = ff / chunk;
                let mut gu = vec![0f32; nm * 2 * ff];
                let gb = gu.as_mut_ptr() as usize;
                (0..nm * 2 * gcp).into_par_iter().for_each(|ci| {
                    let u = ci / (2 * gcp);
                    let rem = ci % (2 * gcp);
                    let mat = rem / gcp;
                    let r0 = (rem % gcp) * chunk;
                    let e = exps[u];
                    let w = if mat == 0 { &gate } else { &up };
                    let slice = w.rows_bytes(e * ff, ff);
                    let sub = unsafe { std::slice::from_raw_parts(slice.as_ptr().add(r0 * grb), chunk * grb) };
                    let out = unsafe { std::slice::from_raw_parts_mut((gb as *mut f32).add(mat * ff + r0), chunk) };
                    cpu_gemv::gemv_iq4_xs_q8(sub, chunk, &xq, out);
                });
                let dchunk = {
                    let target = (16 * rayon::current_num_threads()).div_ceil(nm.min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && n % (chunks * 2) == 0 && n / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (n / chunks).max(1)
                };
                let act_q: Vec<Vec<f32>> = (0..nm).map(|u| {
                    let b = u * 2 * ff;
                    (0..ff).map(|j| (haomana_engine::weight::silu(gu[b + j]) * gu[b + ff + j])).collect()
                }).collect();
                let aq: Vec<cpu_gemv::Q8Vec> = act_q.iter().map(|a| cpu_gemv::quantize_q8(a)).collect();
                let dcp = n / dchunk;
                let mut dn = vec![0f32; nm * n];
                let db = dn.as_mut_ptr() as usize;
                (0..nm * dcp).into_par_iter().for_each(|ci| {
                    let u = ci / dcp;
                    let r0 = (ci % dcp) * dchunk;
                    let e = exps[u];
                    let slice = down.rows_bytes(e * n, n);
                    let sub = unsafe { std::slice::from_raw_parts(slice.as_ptr().add(r0 * drb), dchunk * drb) };
                    let out = unsafe { std::slice::from_raw_parts_mut((db as *mut f32).add(u * n + r0), dchunk) };
                    cpu_gemv::gemv_q4_k_q8(sub, dchunk, &aq[u], out);
                });
                std::hint::black_box(&dn);
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let bytes = (nm * (2 * ff * grb + n * drb)) as f64;
            println!("nm={nm} minchunk={min_chunk} threads={} : {:.3} ms ({:.1} GB/s)", rayon::current_num_threads(), ms, bytes / 1e6 / ms);
        }
    }
}
