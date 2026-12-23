//! Probe the software grid barrier used by fused decode mega-kernels:
//! verifies cross-work-group memory visibility and finds the largest
//! co-resident grid (a barrier over non-resident WGs times out).
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    if std::env::args().nth(1).as_deref() == Some("probe") {
        let grid: u32 = 32;
        let cells = grid as usize * 4 + 8;
        let out = be.alloc_device(cells * 4).unwrap();
        let bar = be.alloc_device(64).unwrap();
        let z = vec![0u8; 64];
        let zero32 = vec![0u32; 16];
        for mode in 0u32..3 {
            be.copy_h2d_async(bar, z.as_ptr(), 64).unwrap();
            be.copy_h2d_async(bar + 16, zero32.as_ptr() as *const u8, 4).unwrap();
            be.sync_inner().unwrap();
            be.launch_wg(
                "esimd_grid_atomic_probe",
                &[
                    KernelArg::Ptr(out),
                    KernelArg::Ptr(bar),
                    KernelArg::U32(mode),
                ],
                [grid, 1, 1],
                32,
            )
            .unwrap();
            let mut buf = vec![0u32; cells];
            be.copy_d2h_async(buf.as_mut_ptr() as *mut u8, out, cells * 4).unwrap();
            let mut barh = vec![0u32; 16];
            be.copy_d2h_async(barh.as_mut_ptr() as *mut u8, bar, 64).unwrap();
            be.sync_inner().unwrap();
            println!("mode {mode}: bar0={} vals={:?}", barh[0], &buf[..grid as usize * 4]);
        }
        return;
    }
    let grids: Vec<u32> = match std::env::args().nth(1) {
        Some(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        None => vec![32, 64, 96, 128, 160, 192, 224, 256],
    };
    let iters: u32 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let opts: u32 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let pre_mode: u32 = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let post_mode: u32 = std::env::args()
        .nth(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let kind = std::env::args().nth(6).unwrap_or_default();
    let tree = kind == "tree";
    let fast = kind.starts_with("fast") || kind == "addonly";
    let fmode: u32 = match kind.as_str() {
        "fast2" => 2,
        "fast3" => 3,
        "addonly" => 1,
        _ => 0,
    };
    let kname = if fast {
        "esimd_grid_fast_test"
    } else if tree {
        "esimd_grid_tree_test"
    } else {
        "esimd_grid_sync_test"
    };
    let max_spins: u32 = 1_000_000;
    for grid in grids {
        let cells = grid as usize * 32 + grid as usize + 8;
        let out = be.alloc_device(cells * 4).expect("alloc out");
        let bar = be.alloc_device(4096).expect("alloc bar");
        let zeros = vec![0u8; 2048];
        let mut buf = vec![0u32; cells];
        let mut ok_all = true;
        let mut base: u32 = 0;
        let mut ms = 0.0f64;
        let rounds = 3;
        for r in 0..rounds {
            be.copy_h2d_async(bar, zeros.as_ptr(), 2048).unwrap();
            be.append_barrier().unwrap();
            be.sync_inner().unwrap();
            base = 0;
            let t = Instant::now();
            let mut args = vec![
                KernelArg::Ptr(out),
                KernelArg::Ptr(bar),
                KernelArg::U32(base),
                KernelArg::U32(grid),
                KernelArg::U32(iters),
                KernelArg::U32(max_spins),
            ];
            if fast {
                args.push(KernelArg::U32(pre_mode));
                args.push(KernelArg::U32(post_mode));
                args.push(KernelArg::U32(fmode));
            } else if tree {
                args.push(KernelArg::U32(pre_mode));
                args.push(KernelArg::U32(post_mode));
            } else {
                args.push(KernelArg::U32(opts));
                args.push(KernelArg::U32(pre_mode));
                args.push(KernelArg::U32(post_mode));
            }
            be.launch_wg(kname, &args, [grid, 1, 1], 32).expect("launch");
            be.append_barrier().unwrap();
            be.copy_d2h_async(buf.as_mut_ptr() as *mut u8, out, cells * 4).unwrap();
            be.sync_inner().unwrap();
            ms = t.elapsed().as_secs_f64() * 1e3;
            base += grid * iters;
            let tail = &buf[grid as usize * 32..grid as usize * 32 + grid as usize];
            let bad = tail.iter().filter(|&&v| v != 1).count();
            let n2 = tail.iter().filter(|&&v| v == 2).count();
            let n3 = tail.iter().filter(|&&v| v == 3).count();
            if bad > 0 {
                ok_all = false;
            }
            if r == 0 {
                let mut bh = vec![0u32; 16];
                be.copy_d2h_async(bh.as_mut_ptr() as *mut u8, bar, 64).unwrap();
                be.sync_inner().unwrap();
                println!(
                    "grid={grid} rounds={rounds} iters={iters} ok={} bad={} (timeout={n2} stale={n3}) total={:.3}ms {:.2}us/barrier bar0={} tail={:?} head={:?}",
                    if bad == 0 { "PASS" } else { "FAIL" },
                    bad,
                    ms,
                    ms * 1000.0 / iters as f64,
                    bh[0],
                    &tail[..tail.len().min(16)],
                    &buf[..8]
                );
            }
        }
        let _ = ok_all;
        let _ = be.free(out);
        let _ = be.free(bar);
    }
}
