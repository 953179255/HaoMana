//! Micro-benchmark for the CPU MoE expert path (chunked rayon, q8 activations).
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
    let e = 3usize;

    // null dispatch: same shape of rayon work, negligible compute
    for _ in 0..3 {
        let mut out = vec![0f32; 32];
        out.par_chunks_mut(1).enumerate().for_each(|(i, c)| c[0] = i as f32);
    }
    for it in 0..3 {
        let t = Instant::now();
        for _ in 0..100 {
            let mut out = vec![0f32; 32];
            out.par_chunks_mut(1).enumerate().for_each(|(i, c)| c[0] = i as f32);
        }
        let null_ms = t.elapsed().as_secs_f64() * 1e3 / 100.0;

        // single-expert gu/down with chunked code, q8
        let xq = cpu_gemv::quantize_q8(&x);
        let acts: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
        let aq = cpu_gemv::quantize_q8(&acts);
        let t = Instant::now();
        let mut gu = vec![0f32; 2 * ff];
        for _ in 0..50 {
            let chunk = 32usize;
            gu.par_chunks_mut(chunk).enumerate().for_each(|(ci, chunk_out)| {
                let m = ci / (ff / chunk);
                let r0 = (ci % (ff / chunk)) * chunk;
                if m == 0 {
                    cpu_gemv::gemv_iq4_xs_q8(gate.rows_bytes(e * ff + r0, chunk), chunk, &xq, chunk_out);
                } else {
                    cpu_gemv::gemv_iq4_xs_q8(up.rows_bytes(e * ff + r0, chunk), chunk, &xq, chunk_out);
                }
            });
        }
        let gu_ms = t.elapsed().as_secs_f64() * 1e3 / 50.0;
        let t = Instant::now();
        let mut dn = vec![0f32; n];
        for _ in 0..50 {
            let dchunk = 64usize;
            dn.par_chunks_mut(dchunk).enumerate().for_each(|(ci, chunk_out)| {
                let r0 = ci * dchunk;
                cpu_gemv::gemv_q4_k_q8(down.rows_bytes(e * n + r0, dchunk), dchunk, &aq, chunk_out);
            });
        }
        let dn_ms = t.elapsed().as_secs_f64() * 1e3 / 50.0;
        // serial
        let t = Instant::now();
        for _ in 0..20 {
            for r in 0..ff {
                let v = cpu_gemv::dot_iq4_xs_row_q8(gate.row_slice(e * ff + r), &xq);
                gu[r] = v;
                gu[ff + r] = cpu_gemv::dot_iq4_xs_row_q8(up.row_slice(e * ff + r), &xq);
            }
        }
        let gu_ser = t.elapsed().as_secs_f64() * 1e3 / 20.0;
        let t = Instant::now();
        for _ in 0..20 {
            for r in 0..n {
                dn[r] = cpu_gemv::dot_q4_k_row_q8(down.row_slice(e * n + r), &aq);
            }
        }
        let dn_ser = t.elapsed().as_secs_f64() * 1e3 / 20.0;
        // chunk size sweep for gu
        let mut sweep = String::new();
        for chunk in [8usize, 16, 32, 64] {
            let t = Instant::now();
            for _ in 0..30 {
                gu.par_chunks_mut(chunk).enumerate().for_each(|(ci, chunk_out)| {
                    let m = ci / (ff / chunk);
                    let r0 = (ci % (ff / chunk)) * chunk;
                    if m == 0 {
                        cpu_gemv::gemv_iq4_xs_q8(gate.rows_bytes(e * ff + r0, chunk), chunk, &xq, chunk_out);
                    } else {
                        cpu_gemv::gemv_iq4_xs_q8(up.rows_bytes(e * ff + r0, chunk), chunk, &xq, chunk_out);
                    }
                });
            }
            sweep.push_str(&format!(" c{chunk}={:.3}", t.elapsed().as_secs_f64() * 1e3 / 30.0));
        }

        // random-expert sweep: reveals cold page-cache / disk effects
        {
            let mut times: Vec<f64> = Vec::new();
            let mut rng: u64 = 0x9e3779b97f4a7c15;
            let xq2 = cpu_gemv::quantize_q8(&x);
            let aq2 = cpu_gemv::quantize_q8(&acts);
            for _ in 0..200 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let ex = (rng % 256) as usize;
                let t = Instant::now();
                let mut gu2 = vec![0f32; 2 * ff];
                gu2.par_chunks_mut(32).enumerate().for_each(|(ci, chunk_out)| {
                    let m = ci / (ff / 32);
                    let r0 = (ci % (ff / 32)) * 32;
                    if m == 0 {
                        cpu_gemv::gemv_iq4_xs_q8(gate.rows_bytes(ex * ff + r0, 32), 32, &xq2, chunk_out);
                    } else {
                        cpu_gemv::gemv_iq4_xs_q8(up.rows_bytes(ex * ff + r0, 32), 32, &xq2, chunk_out);
                    }
                });
                let mut dn2 = vec![0f32; n];
                dn2.par_chunks_mut(64).enumerate().for_each(|(ci, chunk_out)| {
                    cpu_gemv::gemv_q4_k_q8(down.rows_bytes(ex * n + ci * 64, 64), 64, &aq2, chunk_out);
                });
                times.push(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(gu2[0] + dn2[0]);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
            println!(
                "random-expert total ms: min={:.3} p25={:.3} med={:.3} p75={:.3} p95={:.3} max={:.3} mean={:.3}",
                times[0], q(0.25), q(0.5), q(0.75), q(0.95), times[times.len()-1],
                times.iter().sum::<f64>() / times.len() as f64
            );
        }
        if it == 0 {
        println!(
            "it{it}: threads={} null={:.3}ms gu={:.3}ms dn={:.3}ms | serial gu={:.3} dn={:.3} | sweep{}{} (gu0={:.2} dn0={:.2})",
            rayon::current_num_threads(),
            null_ms, gu_ms, dn_ms, gu_ser, dn_ser, sweep,
            if it == 0 { "" } else { "" },
            gu[0], dn[0]
        );
        }
    }
}
