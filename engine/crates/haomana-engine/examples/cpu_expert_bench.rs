//! Benchmark the CPU MoE expert path (IQ4_XS gate/up + Q4_K down) on one expert.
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
    let acts: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
    let e = 3usize;
    for _ in 0..3 {
        // warm
        let _ = cpu_gemv::dot_iq4_xs_row(gate.row_slice(e * ff), &x);
    }
    for iter in 0..3 {
        let t = Instant::now();
        let gu: Vec<f32> = (0..2 * ff)
            .into_par_iter()
            .map(|r| {
                if r < ff {
                    cpu_gemv::dot_iq4_xs_row(gate.row_slice(e * ff + r), &x)
                } else {
                    cpu_gemv::dot_iq4_xs_row(up.row_slice(e * ff + r - ff), &x)
                }
            })
            .collect();
        let t_gu = t.elapsed();
        let t2 = Instant::now();
        let dn: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|r| cpu_gemv::dot_q4_k_row(down.row_slice(e * n + r), &acts))
            .collect();
        let t_dn = t2.elapsed();
        // chunked: 16 chunks of rows, each computed serially inside
        let t3 = Instant::now();
        let mut out = vec![0f32; 2 * ff];
        out.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
            for (j, o) in chunk.iter_mut().enumerate() {
                let r = ci * 64 + j;
                *o = if r < ff {
                    cpu_gemv::dot_iq4_xs_row(gate.row_slice(e * ff + r), &x)
                } else {
                    cpu_gemv::dot_iq4_xs_row(up.row_slice(e * ff + r - ff), &x)
                };
            }
        });
        let t_gu2 = t3.elapsed();
        let t4 = Instant::now();
        let mut out2 = vec![0f32; n];
        out2.par_chunks_mut(128).enumerate().for_each(|(ci, chunk)| {
            for (j, o) in chunk.iter_mut().enumerate() {
                *o = cpu_gemv::dot_q4_k_row(down.row_slice(e * n + ci * 128 + j), &acts);
            }
        });
        let t_dn2 = t4.elapsed();
        let t5 = Instant::now();
        let mut s = 0f32;
        for r in 0..2 * ff {
            s += if r < ff {
                cpu_gemv::dot_iq4_xs_row(gate.row_slice(e * ff + r), &x)
            } else {
                cpu_gemv::dot_iq4_xs_row(up.row_slice(e * ff + r - ff), &x)
            };
        }
        let t_ser = t5.elapsed();
        println!(
            "it{iter}: gu_par={:.2}ms down_par={:.2}ms | gu_chunk={:.2}ms down_chunk={:.2}ms | serial1024={:.2}ms (gu={:.2} dn={:.2} s={:.1})",
            t_gu.as_secs_f64() * 1e3, t_dn.as_secs_f64() * 1e3,
            t_gu2.as_secs_f64() * 1e3, t_dn2.as_secs_f64() * 1e3,
            t_ser.as_secs_f64() * 1e3,
            gu[0] + gu[ff], dn[0] + out[0] + out2[0], s
        );
        // q8-activation integer path
        let t6 = Instant::now();
        let xq = cpu_gemv::quantize_q8(&x);
        let aq = cpu_gemv::quantize_q8(&acts);
        let gu_q: Vec<f32> = (0..2 * ff)
            .into_par_iter()
            .map(|r| {
                if r < ff {
                    cpu_gemv::dot_iq4_xs_row_q8(gate.row_slice(e * ff + r), &xq)
                } else {
                    cpu_gemv::dot_iq4_xs_row_q8(up.row_slice(e * ff + r - ff), &xq)
                }
            })
            .collect();
        let t_guq = t6.elapsed();
        let t7 = Instant::now();
        let dn_q: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|r| cpu_gemv::dot_q4_k_row_q8(down.row_slice(e * n + r), &aq))
            .collect();
        let t_dnq = t7.elapsed();
        let maxdiff = gu_q.iter().zip(gu.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)
            .max(dn_q.iter().zip(dn.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
        println!(
            "it{iter}: q8 gu_par={:.2}ms down_par={:.2}ms maxdiff={:.4e}",
            t_guq.as_secs_f64() * 1e3, t_dnq.as_secs_f64() * 1e3, maxdiff
        );
    }
}
