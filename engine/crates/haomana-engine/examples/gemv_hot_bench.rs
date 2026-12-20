//! Hot-cache (compute-bound) vs streaming (DRAM) speed of the Q4_K and IQ4_XS
//! CPU GEMV kernels, single thread and via rayon.
use haomana_engine::cpu_gemv;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let ff = 512usize;
    let n = 2048usize;
    let grb = 1088usize;
    let gb = ff * grb;
    let db = n * 288;
    let sb = 2 * gb + db;
    let mut buf = vec![0u8; 64 * sb]; // 64 experts ~ 104 MB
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
        (0..64).into_par_iter().for_each(|s| fill(s));
    }
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0013).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let aq = {
        let a: Vec<f32> = (0..ff).map(|i| (i as f32 * 0.002).cos()).collect();
        cpu_gemv::quantize_q8(&a)
    };
    // single-thread hot: one expert repeated (fits L2/L3 partially)
    for (name, bytes_per_expert, rep_experts) in [("IQ4 gu (1 expert)", gb, 1usize), ("Q4K dn (1 expert)", db, 1)] {
        let mut out = vec![0f32; 512];
        let slice: &[u8] = if name.starts_with("IQ4") { &buf[0..gb] } else { &buf[2 * gb..2 * gb + db] };
        let reps = 200;
        let t = Instant::now();
        for _ in 0..reps {
            if name.starts_with("IQ4") {
                cpu_gemv::gemv_iq4_xs_q8(slice, 512, &xq, &mut out);
            } else {
                let mut dout = vec![0f32; n];
                cpu_gemv::gemv_q4_k_q8(slice, n, &aq, &mut dout);
                std::hint::black_box(&dout);
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("{name}: 1 thread hot {:.3} ms/expert -> {:.1} GB/s ({} bytes)", ms / reps as f64, bytes_per_expert as f64 / 1e6 / (ms / reps as f64), bytes_per_expert);
        let _ = rep_experts;
    }
    // multi-thread hot: 16 threads each working on separate 1-expert slices, repeated
    for (name, which) in [("IQ4 gu 16t hot", 0), ("Q4K dn 16t hot", 1)] {
        let reps = 30;
        let t = Instant::now();
        for _ in 0..reps {
            if which == 0 {
                (0..16usize).into_par_iter().for_each(|t| {
                    let s = &buf[(t % 64) * sb..(t % 64) * sb + gb];
                    let mut out = vec![0f32; 512];
                    cpu_gemv::gemv_iq4_xs_q8(s, 512, &xq, &mut out);
                    std::hint::black_box(&out);
                });
            } else {
                (0..16usize).into_par_iter().for_each(|t| {
                    let b = (t % 64) * sb + 2 * gb;
                    let s = &buf[b..b + db];
                    let mut out = vec![0f32; n];
                    cpu_gemv::gemv_q4_k_q8(s, n, &aq, &mut out);
                    std::hint::black_box(&out);
                });
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let bytes = 16.0 * if which == 0 { gb as f64 } else { db as f64 };
        println!("{name}: {:.3} ms -> {:.1} GB/s", ms, bytes / 1e6 / ms);
    }
    // streaming: 16 threads x 14 experts x 4 layers from a ring of 64 experts (DRAM)
    for (name, which) in [("IQ4 gu 16t stream64", 0), ("Q4K dn 16t stream64", 1)] {
        let reps = 5;
        let mut tot = 0f64;
        for rep in 0..reps {
            let t = Instant::now();
            for layer in 0..4usize {
                if which == 0 {
                    let chunk = 128usize;
                    let gcp = ff / chunk;
                    (0..14 * 2 * gcp).into_par_iter().for_each(|ci| {
                        let u = ci / (2 * gcp);
                        let rem = ci % (2 * gcp);
                        let mat = rem / gcp;
                        let r0 = (rem % gcp) * chunk;
                        let slot = (u * 37 + layer * 11 + rep * 13) % 64;
                        let sp = buf.as_ptr() as usize + slot * sb + mat * gb + r0 * grb;
                        let s = unsafe { std::slice::from_raw_parts(sp as *const u8, chunk * grb) };
                        let mut out = vec![0f32; chunk];
                        cpu_gemv::gemv_iq4_xs_q8(s, chunk, &xq, &mut out);
                        std::hint::black_box(&out);
                    });
                } else {
                    let chunk = 128usize;
                    let dcp = n / chunk;
                    (0..14 * dcp).into_par_iter().for_each(|ci| {
                        let u = ci / dcp;
                        let r0 = (ci % dcp) * chunk;
                        let slot = (u * 37 + layer * 11 + rep * 13) % 64;
                        let sp = buf.as_ptr() as usize + slot * sb + 2 * gb + r0 * 288;
                        let s = unsafe { std::slice::from_raw_parts(sp as *const u8, chunk * 288) };
                        let mut out = vec![0f32; chunk];
                        cpu_gemv::gemv_q4_k_q8(s, chunk, &aq, &mut out);
                        std::hint::black_box(&out);
                    });
                }
            }
            tot += t.elapsed().as_secs_f64() * 1e3;
        }
        let ms = tot / reps as f64;
        let bytes = 4.0 * 14.0 * if which == 0 { 2.0 * gb as f64 } else { db as f64 };
        println!("{name}: {:.2} ms -> {:.1} GB/s", ms, bytes / 1e6 / ms);
    }
}
