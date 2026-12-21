//! Micro-benchmark for CPU miss-path GEMV: measures effective DRAM bandwidth of
//! `gemv_iq4_xs_q8` / `gemv_q4_k_q8` over cold experts (cycling through many
//! experts so the data is not hot in L3), with the same rayon chunking as the
//! engine's `cpu_experts_partial`.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into());
    let g = Gguf::open(&path).expect("open");
    let gate = Weight::new(&g, "blk.0.ffn_gate_exps.weight").unwrap();
    let up = Weight::new(&g, "blk.0.ffn_up_exps.weight").unwrap();
    let down = Weight::new(&g, "blk.0.ffn_down_exps.weight").unwrap();
    let ff = 512usize;
    let n = 2048usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let acts: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
    let aq = cpu_gemv::quantize_q8(&acts);
    println!("threads={}", rayon::current_num_threads());

    for (label, chunk, use_q4) in [
        ("gu c16", 16usize, false),
        ("gu c32", 32, false),
        ("gu c64", 64, false),
        ("gu c128", 128, false),
        ("dn c16", 16, true),
        ("dn c32", 32, true),
        ("dn c64", 64, true),
        ("dn c128", 128, true),
    ] {
        let mut times: Vec<f64> = Vec::new();
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let bytes_mat: usize = if use_q4 { n * 288 } else { ff * 1088 };
        for _ in 0..160 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let ex = (rng % 256) as usize;
            let t = Instant::now();
            if use_q4 {
                let mut buf = vec![0f32; n];
                buf.par_chunks_mut(chunk).enumerate().for_each(|(ci, co)| {
                    let r0 = ci * chunk;
                    let sl = down.rows_bytes(ex * n + r0, co.len());
                    cpu_gemv::gemv_q4_k_q8(sl, co.len(), &aq, co);
                });
                std::hint::black_box(buf[0]);
            } else {
                let mut buf = vec![0f32; 2 * ff];
                let gcp = ff.div_ceil(chunk);
                buf.par_chunks_mut(chunk).enumerate().for_each(|(ci, co)| {
                    let m = ci / gcp;
                    let r0 = (ci % gcp) * chunk;
                    let sl = if m == 0 {
                        gate.rows_bytes(ex * ff + r0, co.len())
                    } else {
                        up.rows_bytes(ex * ff + r0, co.len())
                    };
                    cpu_gemv::gemv_iq4_xs_q8(sl, co.len(), &xq, co);
                });
                std::hint::black_box(buf[0]);
            }
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        let p10 = times[times.len() / 10];
        let p90 = times[times.len() * 9 / 10];
        let total_bytes = if use_q4 { bytes_mat } else { 2 * bytes_mat } as f64;
        let gb = total_bytes / (med * 1e3);
        println!(
            "{label:<8} med={:.1}us p10={:.1} p90={:.1} -> {:.1} GB/s ({:.2} MB)",
            med, p10, p90, gb, total_bytes / 1e6
        );
    }
}
