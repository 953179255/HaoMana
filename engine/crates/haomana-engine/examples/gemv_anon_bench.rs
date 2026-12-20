//! CPU GEMV miss-path kernel speed on random expert blobs in an ANON buffer
//! (not mmap): 40 layers x 14 unique experts, chunk 64, single-token q8.
use haomana_engine::cpu_gemv;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let ff = 512usize;
    let n = 2048usize;
    let grb = (n / 256) * 136; // 1088
    let gb = ff * grb;
    let db = n * 288;
    let sb = 2 * gb + db;
    let total = 40 * 256 * sb;
    println!("anon total {:.2} GiB", total as f64 / 1073741824.0);
    let t = Instant::now();
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(total).expect("reserve");
    buf.resize(total, 0u8);
    // fill headers: iq4 d=0.01 etc
    {
        let p = buf.as_mut_ptr() as usize;
        let nslots = 40 * 256;
        let fill = |slot: usize| unsafe {
            let d = (p + slot * sb) as *mut u8;
            let mut r = slot.wrapping_mul(2654435761) as u64 | 1;
            for off in (0..sb).step_by(136).take(0) {}
            // gate/up: every 136 bytes a header
            let mut o = 0usize;
            while o + 136 <= 2 * gb {
                *d.add(o) = 0x00;
                *d.add(o + 1) = 0x20;
                *d.add(o + 2) = 0x55;
                *d.add(o + 3) = 0x55;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..8 {
                    *d.add(o + j) = 0x11;
                }
                for j in 8..136 {
                    *d.add(o + j) = (r >> 33) as u8;
                }
                o += 136;
            }
            let mut o = 2 * gb;
            while o + 144 <= sb {
                *d.add(o) = 0x00;
                *d.add(o + 1) = 0x20;
                *d.add(o + 2) = 0x00;
                *d.add(o + 3) = 0x20;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..16 {
                    *d.add(o + j) = 0x11;
                }
                for j in 16..144 {
                    *d.add(o + j) = (r >> 33) as u8;
                }
                o += 144;
            }
        };
        (0..nslots).into_par_iter().for_each(|s| fill(s));
    }
    println!("filled in {:.2}s", t.elapsed().as_secs_f32());
    let base = buf.as_ptr() as usize;
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|t| (0..n).map(|i| ((i + t * 17) as f32 * 0.0013).sin()).collect())
        .collect();
    let xqs: Vec<cpu_gemv::Q8Vec> = xs.iter().map(|x| cpu_gemv::quantize_q8(x)).collect();
    let nu = 14usize;
    for min_chunk in [128usize, 64, 32] {
        let reps = 3;
        let mut tot = 0f64;
        let mut sink = 0f64;
        for rep in 0..reps {
            let t0 = Instant::now();
            for layer in 0..40usize {
                let seed = rep * 131 + layer * 17;
                let slots: Vec<usize> = (0..nu).map(|u| layer * 256 + (u * 37 + seed) % 256).collect();
                let chunk = {
                    let target = (16usize * 16).div_ceil((nu.max(1) * 2).min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && ff % (chunks * 2) == 0 && ff / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (ff / chunks).max(1)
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
                    cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xqs[0], out);
                });
                let dchunk = {
                    let target = (16usize * 16).div_ceil(nu.max(1).min(128)).max(1);
                    let mut chunks = 1usize;
                    while chunks * 2 <= target && n % (chunks * 2) == 0 && n / (chunks * 2) >= min_chunk {
                        chunks *= 2;
                    }
                    (n / chunks).max(1)
                };
                let dcp = n / dchunk;
                let mut dn = vec![0f32; nu * n];
                let dnb = dn.as_mut_ptr() as usize;
                (0..nu * dcp).into_par_iter().for_each(|ci| {
                    let u = ci / dcp;
                    let r0 = (ci % dcp) * dchunk;
                    let sp = base + slots[u] * sb + 2 * gb + r0 * 288;
                    let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, dchunk * 288) };
                    let idx = u * n + r0;
                    let out = unsafe { std::slice::from_raw_parts_mut((dnb as *mut f32).add(idx), dchunk) };
                    cpu_gemv::gemv_q4_k_q8(slice, dchunk, &xqs[0], out);
                });
                sink += gu[0] as f64 + dn[0] as f64;
            }
            tot += t0.elapsed().as_secs_f64() * 1e3;
        }
        let ms = tot / reps as f64;
        let bytes = 40.0 * nu as f64 * sb as f64;
        println!("anon gemv min_chunk={min_chunk:3}: 40 layers {ms:.1} ms -> {:.1} GB/s ({sink:.3})", bytes / 1e6 / ms);
    }
}
