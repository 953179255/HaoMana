//! Time the single-token decode routed MoE kernels (hm_moe_gu_routed_v2,
//! hm_moe_down_routed_v2) in isolation at decode geometry: 8 experts from VRAM,
//! K=2048/512. Reports per-launch kernel time and effective GB/s.
//! Usage: dec_moe_bench [experts] [iters] [mode: vram|pinned] [reps]
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let nexp: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let iters: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let mode = argv.get(3).cloned().unwrap_or_else(|| "vram".into());
    let (n, ff) = (2048usize, 512usize);
    let (gate_rb, down_rb) = (1088usize, 288usize);
    let gb = ff * gate_rb;
    let db = n * down_rb;
    let stride = 138 * 1024usize;
    // alloc per-expert blobs of slot_bytes = 2*gb + db (aligned)
    let slot = 2 * gb + db;
    let total = nexp * slot;
    let mk_blob = || -> Vec<u8> {
        let mut v = vec![0u8; total];
        // fill finite headers: IQ4_XS blocks d=0x3c00 (1.0), scale 0x11 etc.
        for off in (0..total).step_by(136) {
            if off + 136 <= total {
                v[off] = 0x00;
                v[off + 1] = 0x3c;
                v[off + 2] = 0xaa;
                v[off + 3] = 0xaa;
                for j in 4..8 {
                    v[off + j] = 0x11;
                }
                for j in 8..136 {
                    v[off + j] = 0x88;
                }
            }
        }
        v
    };
    let blob = mk_blob();
    let (base, dev_base) = if mode == "pinned" {
        let p = be.alloc_host_pinned(total).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(blob.as_ptr(), p as *mut u8, total);
        }
        (p, p)
    } else {
        let d = be.alloc_device(total).unwrap();
        be.copy_h2d(d, blob.as_ptr(), total).unwrap();
        be.synchronize().unwrap();
        (d, d)
    };
    let x = be.alloc_device(n * 4).unwrap();
    let xv = vec![0f32; n];
    be.copy_h2d(x, xv.as_ptr() as *const u8, n * 4).unwrap();
    let y = be.alloc_device((2 * nexp * ff + nexp * n) as usize * 4).unwrap();
    let acts = be.alloc_device(nexp * ff * 4).unwrap();
    let shared_w = be.alloc_device(ff * down_rb).unwrap();
    let mut bases = vec![0u64; nexp];
    for e in 0..nexp {
        bases[e] = dev_base + (e * slot) as u64;
    }
    let d_bases = be.alloc_device(nexp * 8).unwrap();
    be.copy_h2d(d_bases, bases.as_ptr() as *const u8, nexp * 8).unwrap();
    let _ = base;
    be.synchronize().unwrap();
    let gu_grid = ((nexp * 2 * ff) as f32 / (256.0 * 4.0)).ceil() as u32;
    let gu_grid = gu_grid.max(1);
    // warmup
    for _ in 0..3 {
        be.launch_wg(
            "hm_moe_gu_routed_v2",
            &[
                KernelArg::Ptr(y),
                KernelArg::Ptr(x),
                KernelArg::Ptr(d_bases),
                KernelArg::U32(n as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(nexp as u32),
                KernelArg::U32((ff * gate_rb) as u32),
                KernelArg::U32(gate_rb as u32),
            ],
            [512, 1, 1],
            256,
        )
        .unwrap();
        be.launch_wg(
            "hm_moe_down_routed_v2",
            &[
                KernelArg::Ptr(y),
                KernelArg::Ptr(acts),
                KernelArg::Ptr(d_bases),
                KernelArg::U32((2 * gb) as u32),
                KernelArg::Ptr(shared_w),
                KernelArg::U32(down_rb as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(n as u32),
                KernelArg::U32(nexp as u32),
                KernelArg::U32(down_rb as u32),
            ],
            [((nexp + 1) * n / 32) as u32, 1, 1],
            256,
        )
        .unwrap();
    }
    be.sync_inner().unwrap();
    let reps = 5usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        be.launch_wg(
            "hm_moe_gu_routed_v2",
            &[
                KernelArg::Ptr(y),
                KernelArg::Ptr(x),
                KernelArg::Ptr(d_bases),
                KernelArg::U32(n as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(nexp as u32),
                KernelArg::U32((ff * gate_rb) as u32),
                KernelArg::U32(gate_rb as u32),
            ],
            [512, 1, 1],
            256,
        )
        .unwrap();
    }
    be.sync_inner().unwrap();
    let gu_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters {
        be.launch_wg(
            "hm_moe_down_routed_v2",
            &[
                KernelArg::Ptr(y),
                KernelArg::Ptr(acts),
                KernelArg::Ptr(d_bases),
                KernelArg::U32((2 * gb) as u32),
                KernelArg::Ptr(shared_w),
                KernelArg::U32(down_rb as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(n as u32),
                KernelArg::U32(nexp as u32),
                KernelArg::U32(down_rb as u32),
            ],
            [((nexp + 1) * n / 32) as u32, 1, 1],
            256,
        )
        .unwrap();
    }
    be.sync_inner().unwrap();
    let dn_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let _ = reps;
    let gu_bytes = (nexp * 2 * gb) as f64;
    let dn_bytes = (nexp * db) as f64;
    println!(
        "mode={mode} exp={nexp} gu: {gu_ms:.3} ms ({:.1} GB/s) down: {dn_ms:.3} ms ({:.1} GB/s) total {:.3} ms",
        gu_bytes / 1e6 / gu_ms,
        dn_bytes / 1e6 / dn_ms,
        gu_ms + dn_ms
    );
}
