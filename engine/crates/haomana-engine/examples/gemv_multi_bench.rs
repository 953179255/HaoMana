//! Compare single-token vs multi-token CPU GEMV for the verify-window shape:
//! 40 layers, ~14 unique experts/layer, ~19 pairs (some shared by 2-3 tokens).
//! Reads slices from the GGUF mmap exactly like the engine's CPU miss path.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let ff = 512usize;
    let n = 2048usize;
    let grb = (n / 256) * 136;
    let drb = 288usize;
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

    for (name, shares) in [
        ("all-single 14", vec![1usize; 14]),
        ("mix 9x1+5x2 (np=19)", {
            let mut v = vec![1usize; 14];
            for i in 0..5 {
                v[i * 3] = 2;
            }
            v
        }),
        ("all-2tok 14 (np=28)", vec![2usize; 14]),
        ("all-3tok 14 (np=42)", vec![3usize; 14]),
        ("1 expert x3", vec![3usize]),
        ("2 experts x3", vec![3usize, 3]),
    ] {
        let nu = shares.iter().filter(|let nu = shares.len();let nu = shares.len();s| s > 0).count(); let _ = shares.len();
        let np: usize = shares.iter().sum();
        for min_chunk in [128usize, 64, 32] {
            let reps = 5;
            let mut tot = 0f64;
            for rep in 0..reps {
                let t0 = Instant::now();
                let chunk = {
                    let target = (16usize * 16).div_ceil((nu.max(1) * 2).min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && ff % (chunks * 2) == 0 && ff / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (ff / chunks).max(1)
                };
                let dchunk = {
                    let target = (16usize * 16).div_ceil(nu.max(1).min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && n % (chunks * 2) == 0 && n / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (n / chunks).max(1)
                };
                let mut pbase = vec![0usize; nu + 1];
                for u in 0..nu {
                    pbase[u + 1] = pbase[u] + shares[u];
                }
                for layer in 0..40 {
                    let seed = rep * 131 + layer * 17;
                    let bases: Vec<(usize, usize)> = (0..nu)
                        .map(|u| (layer, (u * 37 + seed) % 256))
                        .collect();
                    let gcp = ff / chunk;
                    let mut gu = vec![0f32; np * 2 * ff];
                    let gub = gu.as_mut_ptr() as usize;
                    (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                        let u = ci / (2 * gcp);
                        let rem = ci % (2 * gcp);
                        let mat = rem / gcp;
                        let r0 = (rem % gcp) * chunk;
                        let (l, e) = bases[u];
                        let w = if mat == 0 { &gates[l] } else { &ups[l] };
                        let slice = w.rows_bytes(e * ff + r0, chunk);
                        let nq = shares[u];
                        let p0 = pbase[u];
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for j in 0..nq {
                            qrefs.push(&xqs[j % 3]);
                            let pid = p0 + j;
                            let idx = pid * 2 * ff + mat * ff + r0;
                            outs.push(unsafe {
                                std::slice::from_raw_parts_mut((gub as *mut f32).add(idx), chunk)
                            });
                        }
                        if nq == 1 {
                            cpu_gemv::gemv_iq4_xs_q8(slice, chunk, qrefs[0], outs[0]);
                        } else {
                            cpu_gemv::gemv_iq4_xs_q8_multi(slice, chunk, &qrefs, &mut outs);
                        }
                    });
                    let mut dn = vec![0f32; np * n];
                    let dnb = dn.as_mut_ptr() as usize;
                    let dcp = n / dchunk;
                    let acts: Vec<cpu_gemv::Q8Vec> = (0..np)
                        .map(|p| cpu_gemv::quantize_q8(&xs[p % 3]))
                        .collect();
                    (0..nu * dcp).into_par_iter().for_each(|ci| {
                        let u = ci / dcp;
                        let r0 = (ci % dcp) * dchunk;
                        let (l, e) = bases[u];
                        let slice = downs[l].rows_bytes(e * n + r0, dchunk);
                        let nq = shares[u];
                        let p0 = pbase[u];
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for j in 0..nq {
                            qrefs.push(&acts[p0 + j]);
                            let pid = p0 + j;
                            let idx = pid * n + r0;
                            outs.push(unsafe {
                                std::slice::from_raw_parts_mut((dnb as *mut f32).add(idx), dchunk)
                            });
                        }
                        if nq == 1 {
                            cpu_gemv::gemv_q4_k_q8(slice, dchunk, qrefs[0], outs[0]);
                        } else {
                            cpu_gemv::gemv_q4_k_q8_multi(slice, dchunk, &qrefs, &mut outs);
                        }
                    });
                    std::hint::black_box(&gu);
                    std::hint::black_box(&dn);
                }
                tot += t0.elapsed().as_secs_f64() * 1e3;
            }
            let ms = tot / reps as f64;
            let bytes = 40.0 * nu as f64 * (2.0 * ff as f64 * grb as f64 + n as f64 * drb as f64);
            println!(
                "{name:24} min_chunk={min_chunk:3} nu={nu:2} np={np:2}: 40 layers {ms:6.1} ms -> {:.1} GB/s",
                bytes / 1e6 / ms
            );
        }
    }
}
