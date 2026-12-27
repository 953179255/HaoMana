//! Hot-cache (L2/L3-resident) throughput of the CPU IQ4_XS / Q4_K GEMV
//! kernels: isolates compute/issue from DRAM bandwidth.
use haomana_engine::cpu_gemv;
use std::time::Instant;

fn main() {
    let n = 2048usize;
    let ff = 512usize;
    let rb_g = (n / 256) * 136;
    let rb_d = (n / 256) * 144;
    // 64 gate rows (87 KB) and 64 down rows (92 KB): L2-resident.
    let mut wg = vec![0u8; 64 * rb_g];
    let mut wd = vec![0u8; 64 * rb_d];
    let mut seed = 1u64;
    for b in wg.iter_mut().chain(wd.iter_mut()) {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (seed >> 40) as u8;
    }
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0013).sin()).collect();
    let qx = cpu_gemv::quantize_q8(&x);
    let xd: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
    let qd = cpu_gemv::quantize_q8(&xd);
    let mut out = vec![0f32; 64];
    let reps = 20000usize;
    // warm
    for _ in 0..1000 {
        cpu_gemv::gemv_iq4_xs_q8(&wg, 64, &qx, &mut out);
        cpu_gemv::gemv_q4_k_q8(&wd, 64, &qd, &mut out);
    }
    let t = Instant::now();
    for _ in 0..reps {
        cpu_gemv::gemv_iq4_xs_q8(&wg, 64, &qx, &mut out);
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let bytes = (64 * rb_g) as f64;
    println!("hot iq4_xs n=64 k=2048: {us:.2} us -> {:.1} GB/s", bytes / 1e9 / (us / 1e6));
    let t = Instant::now();
    for _ in 0..reps {
        cpu_gemv::gemv_q4_k_q8(&wd, 64, &qd, &mut out);
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let bytes = (64 * rb_d) as f64;
   println!("hot q4_k n=64 k=2048: {us:.2} us -> {:.1} GB/s", bytes / 1e9 / (us / 1e6));
    std::hint::black_box(&out);
}
