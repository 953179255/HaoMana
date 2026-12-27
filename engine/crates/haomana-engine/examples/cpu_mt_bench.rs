//! Realistic CPU expert-miss benchmark mirroring `cpu_experts_partial_mt`:
//! 40 layers per round, ~7 unique missed experts per layer, 3 tokens per
//! expert (np~21 pairs), random experts across all 40 layers (cold in L3).
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into());
    let nu_t: usize = std::env::var("NU").ok().and_then(|s| s.parse().ok()).unwrap_or(7);
    let tok_n: usize = std::env::var("TOKS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let g = Gguf::open(&path).expect("open");
    let layers = 40usize;
    let ff = 512usize;
    let n = 2048usize;
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for l in 0..layers {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
        downs.push(Weight::new(&g, &format!("blk.{l}.ffn_down_exps.weight")).unwrap());
    }
    let xs: Vec<cpu_gemv::Q8Vec> = (0..tok_n)
        .map(|t| {
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001 + t as f32 * 0.37).sin()).collect();
            cpu_gemv::quantize_q8(&x)
        })
        .collect();
    let mut rng = 0x12345678u64;
    let mut rnd = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let tgt_g: usize = std::env::var("TGT_G").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let tgt_d: usize = std::env::var("TGT_D").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let mut rounds_ms = Vec::new();
    let mut tot_g = 0f64;
    let mut tot_a = 0f64;
    let mut tot_d = 0f64;
    let warm = std::env::var_os("WARM").is_some();
    let warm_sets: Vec<Vec<usize>> = (0..layers)
        .map(|_| {
            let mut u: Vec<usize> = Vec::new();
            while u.len() < nu_t {
                let e = (rnd() % 256) as usize;
                if !u.contains(&e) {
                    u.push(e);
                }
            }
            u
        })
        .collect();
    for r in 0..=rounds {
        let rt = Instant::now();
        let mut rg = 0f64;
        let mut ra = 0f64;
        let mut rd = 0f64;
        for l in 0..layers {
            let uniq: Vec<usize> = if warm {
                warm_sets[l].clone()
            } else {
                let mut u: Vec<usize> = Vec::new();
                while u.len() < nu_t {
                    let e = (rnd() % 256) as usize;
                    if !u.contains(&e) {
                        u.push(e);
                    }
                }
                u
            };
            let nu = uniq.len();
            let np = nu * tok_n;
            let bases: Vec<(usize, usize, usize)> = uniq
                .iter()
                .map(|&e| {
                    (
                        gates[l].rows_bytes(e * ff, ff).as_ptr() as usize,
                        ups[l].rows_bytes(e * ff, ff).as_ptr() as usize,
                        downs[l].rows_bytes(e * n, n).as_ptr() as usize,
                    )
                })
                .collect();
            let gate_rb = gates[l].row_bytes;
            let up_rb = ups[l].row_bytes;
            let down_rb = downs[l].row_bytes;
            let chunk = {
                let target = tgt_g.div_ceil((nu * 2).min(32)).max(1);
                let mut chunks = 1usize;
                while chunks * 2 <= target && ff % (chunks * 2) == 0 {
                    chunks *= 2;
                }
                (ff / chunks).max(1)
            };
            let gcp = ff / chunk;
            let mut gu: Vec<f32> = vec![0f32; np * 2 * ff];
            let gp = gu.as_mut_ptr() as usize;
            let t0 = Instant::now();
            {
                let bases = &bases;
                let xs = &xs;
                (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                    let u = ci / (2 * gcp);
                    let rem = ci % (2 * gcp);
                    let mat = rem / gcp;
                    let r0 = (rem % gcp) * chunk;
                    let (gptr, uptr, _) = bases[u];
                    let (ptr, rb) = if mat == 0 { (gptr, gate_rb) } else { (uptr, up_rb) };
                    let slice = unsafe { std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb) };
                    let t0 = u * tok_n;
                    if tok_n == 1 {
                        let idx = t0 * 2 * ff + mat * ff + r0;
                        let out = unsafe { std::slice::from_raw_parts_mut((gp as *mut f32).add(idx), chunk) };
                        cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xs[0], out);
                    } else {
                        let qrefs: Vec<&cpu_gemv::Q8Vec> = (0..tok_n).map(|t| &xs[t]).collect();
                        let mut outs: Vec<&mut [f32]> = (0..tok_n)
                            .map(|t| {
                                let idx = (t0 + t) * 2 * ff + mat * ff + r0;
                                unsafe { std::slice::from_raw_parts_mut((gp as *mut f32).add(idx), chunk) }
                            })
                            .collect();
                        cpu_gemv::gemv_iq4_xs_q8_multi(slice, chunk, &qrefs, &mut outs);
                    }
                });
            }
            rg += t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let act_qs: Vec<cpu_gemv::Q8Vec> = (0..np)
                .into_par_iter()
                .map(|pid| {
                    let gb = pid * 2 * ff;
                    let acts: Vec<f32> = (0..ff)
                        .map(|j| {
                            let gv = gu[gb + j];
                            let uv = gu[gb + ff + j];
                            let b = (haomana_engine::weight::silu(gv) * uv).to_bits();
                            let r = b + 0x7fff + ((b >> 16) & 1);
                            f32::from_bits(r & 0xffff_0000)
                        })
                        .collect();
                    cpu_gemv::quantize_q8(&acts)
                })
                .collect();
            ra += t1.elapsed().as_secs_f64() * 1e3;
            let dchunk = {
                let target = tgt_d.div_ceil(nu.min(32)).max(1);
                let mut chunks = 1usize;
                while chunks * 2 <= target && n % (chunks * 2) == 0 {
                    chunks *= 2;
                }
                (n / chunks).max(1)
            };
            let dcp = n / dchunk;
            let mut dn: Vec<f32> = vec![0f32; np * n];
            let dp = dn.as_mut_ptr() as usize;
            let t2 = Instant::now();
            {
                let bases = &bases;
                let act_qs = &act_qs;
                (0..nu * dcp).into_par_iter().for_each(|ci| {
                    let u = ci / dcp;
                    let r0 = (ci % dcp) * dchunk;
                    let (_, _, dptr) = bases[u];
                    let slice = unsafe {
                        std::slice::from_raw_parts((dptr + r0 * down_rb) as *const u8, dchunk * down_rb)
                    };
                    let t0 = u * tok_n;
                    if tok_n == 1 {
                        let idx = t0 * n + r0;
                        let out = unsafe { std::slice::from_raw_parts_mut((dp as *mut f32).add(idx), dchunk) };
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, &act_qs[0], out);
                    } else {
                        let qrefs: Vec<&cpu_gemv::Q8Vec> = (0..tok_n).map(|t| &act_qs[t0 + t]).collect();
                        let mut outs: Vec<&mut [f32]> = (0..tok_n)
                            .map(|t| {
                                let idx = (t0 + t) * n + r0;
                                unsafe { std::slice::from_raw_parts_mut((dp as *mut f32).add(idx), dchunk) }
                            })
                            .collect();
                        cpu_gemv::gemv_q4_k_q8_multi(slice, dchunk, &qrefs, &mut outs);
                    }
                });
            }
            rd += t2.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&dn);
        }
        let ms = rt.elapsed().as_secs_f64() * 1e3;
        if r > 0 {
            rounds_ms.push(ms);
            tot_g += rg;
            tot_a += ra;
            tot_d += rd;
        }
    }
    rounds_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = rounds_ms[rounds_ms.len() / 2];
    println!(
        "nu={nu_t} toks={tok_n} rounds={rounds} round_ms med={med:.2} | per-round gu={:.2} acts={:.2} dn={:.2} | effective {:.1} GB/s",
        tot_g / rounds as f64,
        tot_a / rounds as f64,
        tot_d / rounds as f64,
        (layers as f64 * nu_t as f64 * 1.62 / (med / 1e3)) / 1024.0
    );
}
