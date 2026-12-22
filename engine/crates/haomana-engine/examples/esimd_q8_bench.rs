//! Microbenchmark for single-token Q8_0 ESIMD GEMV kernels on a large decode
//! projection shape (default N=8192, K=2048 like gdn.out / qsa.o).
//! Usage: esimd_q8_bench [N] [K] [reps]
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(8192);
    let k: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
    let rb = (k / 32) * 34;
    let mut w = vec![0u8; rb * n + 128];
    let mut seed = 0x1234_5678_9abc_def0u64;
    for blk in w[64..64 + rb * n].chunks_mut(34) {
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for v in blk[2..].iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (seed >> 40) as u8;
        }
    }
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
    let d_w = be.alloc_device(w.len()).unwrap();
    let d_x = be.alloc_device(k * 4).unwrap();
    let d_y = be.alloc_device(n * 4).unwrap();
    be.copy_h2d(d_w, w.as_ptr(), w.len()).unwrap();
    be.copy_h2d(d_x, x.as_ptr() as *const u8, k * 4).unwrap();
    be.sync_inner().unwrap();
    let nk: u64 = (n as u64) | ((k as u64) << 32);
    let wptr = d_w + 64;
    let runs: [(&str, u32, u32); 2] = [
        ("esimd_q8_k1", n.div_ceil(32) as u32, 1u32 << 8),
        ("esimd_q8_r2", n.div_ceil(64) as u32, 0),
    ];
    let bytes = (n * rb) as f64;
    for (name, grid, fk) in runs {
        // warmup
        for _ in 0..3 {
            be.launch_wg(
                name,
                &[
                    KernelArg::Ptr(d_y),
                    KernelArg::Ptr(d_x),
                    KernelArg::Ptr(wptr),
                    KernelArg::U64(nk),
                    KernelArg::U32(fk),
                    KernelArg::F32(0.0),
                ],
                [grid, 1, 1],
                32,
            )
            .unwrap();
        }
        be.sync_inner().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            be.launch_wg(
                name,
                &[
                    KernelArg::Ptr(d_y),
                    KernelArg::Ptr(d_x),
                    KernelArg::Ptr(wptr),
                    KernelArg::U64(nk),
                    KernelArg::U32(fk),
                    KernelArg::F32(0.0),
                ],
                [grid, 1, 1],
                32,
            )
            .unwrap();
        }
        be.sync_inner().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        println!(
            "{name}: {us:.1} us/launch -> {:.1} GB/s ({:.2} MB, grid {grid})",
            bytes / 1e9 / (us / 1e6),
            bytes / 1e6
        );
    }
}
