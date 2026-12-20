//! Correct-shape CPU GEMV miss-path bandwidth from a 16 GiB anon buffer:
//! gu (IQ4_XS 512x2048, k=2048) and dn (Q4_K 2048x512, k=512).
use haomana_engine::cpu_gemv::{self, Q8Vec};
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let ff = 512usize;
    let n = 2048usize;
    let grb = 1088usize; // n/256*136
    let drb = 288usize;  // ff/256*144
    let gb = ff * grb;
    let db = n * drb;
    let sb = 2 * gb + db;
    let nslots = 40 * 256;
    let total = nslots * sb;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(total).expect("reserve");
    buf.resize(total, 0u8);
    {
        let p = buf.as_mut_ptr() as usize;
        let fill = |slot: usize| unsafe {
            let d = (p + slot * sb) as *mut u8;
            let mut r = slot.wrapping_mul(2654435761) as u64 | 1;
            let mut o = 0usize;
            while o + 136 <= 2 * gb {
                *d.add(o) = 0x00; *d.add(o + 1) = 0x20; *d.add(o + 2) = 0x55; *d.add(o + 3) = 0x55;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..8 { *d.add(o + j) = 0x11; }
                for j in 8..136 { *d.add(o + j) = (r >> 33) as u8; }
                o += 136;
            }
            let mut o = 2 * gb;
            while o + 144 <= sb {
                *d.add(o) = 0x00; *d.add(o + 1) = 0x20; *d.add(o + 2) = 0x00; *d.add(o + 3) = 0x20;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..16 { *d.add(o + j) = 0x11; }
                for j in 16..144 { *d.add(o + j) = (r >> 33) as u8; }
                o += 144;
            }
        };
        (0..nslots).into_par_iter().for_each(|s| fill(s));
    }
    let base = buf.as_ptr() as usize;
    let xg: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0013).sin()).collect();
    let xd: Vec<f32> = (0..ff).map(|i| (i as f32 * 0.0021).cos()).collect();
    let qg = cpu_gemv::quantize_q8(&xg);
    let qd = cpu_gemv::quantize_q8(&xd);
    let nu = 14usize;
    for min_chunk in [64usize, 32] {
        for (what, bytes_per_exp, total_bytes) in [("gu", 2.0 * gb as f64, 2.0 * gb as f64), ("dn", db as f64, db as f64), ("both", sb as f64, sb as f64)] {
            let reps = 3;
            let mut tot = 0f64;
            let mut sink = 0f64;
            for rep in 0..reps {
                let t0 = Instant::now();
                for layer in 0..40usize {
                    let seed = rep * 131 + layer * 17;
                    let slots: Vec<usize> = (0..nu).map(|u| layer * 256 + (u * 37 + seed) % 256).collect();
                    if what == "gu" || what == "both" {
                        let chunk = min_chunk.max(if ff / 64 >= min_chunk { 64 } else { 32 });
                        let chunk = {
                            let mut c = 1usize;
                            while c * 2 <= 8 && ff % (c * 2) == 0 && ff / (c * 2) >= min_chunk { c *= 2; }
                            ff / c
                        };
                        let gcp = ff / chunk;
                        let mut gu = vec![0f32; nu * 2 * ff];
                        let gub = gu.as_mut_ptr() as usize;
                        (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                            let u = ci / (2 * gcp);
                            let rem = ci % (2 * gcp);
                            let mat = rem / gcp;
                            let r0 = (rem % gcp) * chunk;
                            let sp = base + slots[u] * sb + mat * gb + r0 * grb;
                            let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, chunk * grb) };
                            let idx = u * 2 * ff + mat * ff + r0;
                            let out = unsafe { std::slice::from_raw_parts_mut((gub as *mut f32).add(idx), chunk) };
                            cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &qg, out);
                        });
                        sink += gu[0] as f64;
                        let _ = chunk;
                    }
                    if what == "dn" || what == "both" {
                        let dchunk = {
                            let mut c = 1usize;
                            while c * 2 <= 32 && n % (c * 2) == 0 && n / (c * 2) >= min_chunk { c *= 2; }
                            n / c
                        };
                        let dcp = n / dchunk;
                        let mut dn = vec![0f32; nu * n];
                        let dnb = dn.as_mut_ptr() as usize;
                        (0..nu * dcp).into_par_iter().for_each(|ci| {
                            let u = ci / dcp;
                            let r0 = (ci % dcp) * dchunk;
                            let sp = base + slots[u] * sb + 2 * gb + r0 * drb;
                            let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, dchunk * drb) };
                            let idx = u * n + r0;
                            let out = unsafe { std::slice::from_raw_parts_mut((dnb as *mut f32).add(idx), dchunk) };
                            cpu_gemv::gemv_q4_k_q8(slice, dchunk, &qd, out);
                        });
                        sink += dn[0] as f64;
                    }
                }
                tot += t0.elapsed().as_secs_f64() * 1e3;
            }
            let ms = tot / reps as f64;
            println!("min_chunk={min_chunk:2} {what:5}: 40 layers {ms:6.1} ms -> {:.1} GB/s ({sink:.1})", 40.0 * nu as f64 * total_bytes / 1e6 / ms);
            let _ = bytes_per_exp;
        }
    }
}
