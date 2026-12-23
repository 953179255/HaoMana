//! Micro-benchmark of the GR up-mix ESIMD kernels (Q6_K, K=256, hc=4, n=2048).
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    let n = 2048usize;
    let hc = 4usize;
    let w = be.alloc_device(hc * n * 210 + 256).expect("w");
    let lo = be.alloc_device(258 * 4).expect("lo");
    let xn = be.alloc_device(hc * n * 4 + 64).expect("xn");
    let mixed = be.alloc_device(n * 4 + 64).expect("mixed");
    let zeros = vec![0x11u8; hc * n * 210 + 256];
    be.copy_h2d(w, zeros.as_ptr(), zeros.len()).unwrap();
    be.copy_h2d(lo, vec![0.01f32; 258].as_ptr() as *const u8, 258 * 4).unwrap();
    be.copy_h2d(xn, vec![0.5f32; hc * n + 16].as_ptr() as *const u8, (hc * n + 16) * 4).unwrap();
    be.sync_inner().unwrap();
    let kgs = n.div_ceil(64);
    for (name, r) in [("esimd_gr_up_mix", 1usize), ("esimd_gr_up_mix2", 2), ("esimd_gr_up_mix4", 4)] {
        let grid = (8 * kgs.div_ceil(r)).max(1) as u32;
        let iters = 50;
        let args = [
            KernelArg::Ptr(mixed),
            KernelArg::Ptr(lo),
            KernelArg::Ptr(w),
            KernelArg::Ptr(xn),
            KernelArg::U32(n as u32),
            KernelArg::U32(hc as u32),
            KernelArg::U32(14),
            KernelArg::U32(1),
            KernelArg::U32(0),
            KernelArg::U32(0),
        ];
        for g in std::env::args().skip(1) {
            let _ = g;
        }
        // warmup
        be.launch_wg(name, &args, [grid, 1, 1], 32).unwrap();
        be.sync_inner().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            be.launch_wg(name, &args, [grid, 1, 1], 32).unwrap();
        }
        be.sync_inner().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let mut out = [0u8; 16];
        be.copy_d2h(out.as_mut_ptr(), mixed, 16).unwrap();
        let m0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        println!("{name} grid={grid} {us:.2} us/launch (sample mixed[0]={m0})");
    }
}
