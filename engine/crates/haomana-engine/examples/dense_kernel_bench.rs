//! Cold-cache (VRAM-streamed) microbenchmark for the single-token dense GEMV
//! kernels used by the decode path: small/medium Q8_0 projections and the
//! Q5_K gate/up batch. Cycles over many weight copies so each launch misses
//! L2, unlike `esimd_q8_bench` (which re-reads one hot buffer).
//! Usage: dense_kernel_bench [mode: all|q8small|q8med|q5k] [reps]
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

#[repr(C)]
#[derive(Clone, Copy)]
struct BatchDesc {
    y: u64,
    x: u64,
    w: u64,
    k: u32,
    n: u32,
    row_bytes: u32,
    ty: u32,
    row_start: u32,
    flags: u32,
    aux: u32,
    y_pos_stride: u32,
    pad: u32,
}

fn main() {
    let be = L0Backend::new().unwrap();
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("all");
    let reps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(12);

    let xmax = 8192usize;
    let x: Vec<f32> = (0..xmax).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
    let d_x = be.alloc_device(xmax * 4).unwrap();
    be.copy_h2d(d_x, x.as_ptr() as *const u8, xmax * 4).unwrap();
    let d_y = be.alloc_device(16384 * 4).unwrap();

    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut fill = |buf: &mut [u8]| {
        for b in buf.chunks_mut(32) {
            for v in b.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = (seed >> 40) as u8;
            }
        }
    };

    if mode == "all" || mode == "q8small" {
        // hc_attn_down: Q8_0 n=256 k=8192 (2.23 MB)
        let (n, k) = (256usize, 8192usize);
        let rb = (k / 32) * 34;
        let sz = n * rb;
        let copies = 24usize;
        let mut bufs = Vec::new();
        let mut ws = Vec::new();
        for _ in 0..copies {
            let mut w = vec![0u8; sz + 64];
            fill(&mut w[64..]);
            let d = be.alloc_device(w.len()).unwrap();
            be.copy_h2d(d, w.as_ptr(), w.len()).unwrap();
            bufs.push(d + 64);
            ws.push(w);
        }
        be.sync_inner().unwrap();
        let nk: u64 = (n as u64) | ((k as u64) << 32);
        let bytes = (n * rb) as f64;
        let run_single = |name: &str, grid: u32, local: u32, wsel: &dyn Fn(usize) -> u64| -> (f64, f64) {
            let args = |wp: u64| -> Vec<KernelArg> {
                vec![
                    KernelArg::Ptr(d_y),
                    KernelArg::Ptr(d_x),
                    KernelArg::Ptr(wp),
                    KernelArg::U64(nk),
                    KernelArg::U32(if name == "esimd_q8_k1" { 1u32 << 8 } else { 0 }),
                    KernelArg::F32(0.0),
                ]
            };
            for c in 0..4 {
                be.launch_wg(name, &args(wsel(c)), [grid, 1, 1], local).unwrap();
            }
            be.sync_inner().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for c in 0..copies {
                    be.launch_wg(name, &args(wsel(c)), [grid, 1, 1], local).unwrap();
                }
            }
            be.sync_inner().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / (reps * copies) as f64;
            (us, bytes / 1e9 / (us / 1e6))
        };
        for (name, grid) in [("esimd_q8_k1", n.div_ceil(32) as u32), ("esimd_q8_r2", n.div_ceil(64) as u32)] {
            let (us, gbs) = run_single(name, grid, 32, &|c| bufs[c]);
            println!("[q8small N={n} K={k} cold x{copies}] {name}: {us:.1} us -> {gbs:.0} GB/s");
        }
        // batch kernels with ks sweep (single descriptor n=256)
        let mut descs = Vec::new();
        for c in 0..copies {
            descs.push(BatchDesc {
                y: d_y,
                x: d_x,
                w: bufs[c],
                k: k as u32,
                n: n as u32,
                row_bytes: rb as u32,
                ty: 8,
                row_start: 0,
                flags: 0,
                aux: 0,
                y_pos_stride: 0,
                pad: 0,
            });
        }
        let mut desc_dev = Vec::new();
        for v in &descs {
            let mut b = vec![0u8; 64];
            let p = v as *const BatchDesc as *const u8;
            unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 64) };
            let d = be.alloc_device(64).unwrap();
            be.copy_h2d(d, b.as_ptr(), 64).unwrap();
            desc_dev.push(d);
        }
        be.sync_inner().unwrap();
        for ks in [1u32, 2, 4, 8, 16] {
            let rows_per_wg = 32 / ks;
            let grid = (n.div_ceil(rows_per_wg as usize)).max(1) as u32;
            let pack: u64 = 1 | ((ks as u64) << 8) | (0u64 << 14) | ((n as u64) << 34);
            let args = |dp: u64| -> Vec<KernelArg> {
                let mut v = vec![KernelArg::Ptr(dp), KernelArg::U64(pack)];
                for _ in 0..8 {
                    v.push(KernelArg::Ptr(d_y));
                }
                v
            };
            for c in 0..4 {
                be.launch_wg("esimd_batch_q8", &args(desc_dev[c]), [grid, 1, 1], 32).unwrap();
            }
            be.sync_inner().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for c in 0..copies {
                    be.launch_wg("esimd_batch_q8", &args(desc_dev[c]), [grid, 1, 1], 32).unwrap();
                }
            }
            be.sync_inner().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / (reps * copies) as f64;
            println!(
                "[q8small batch ks={ks} grid={grid}] {us:.1} us -> {:.0} GB/s",
                bytes / 1e9 / (us / 1e6)
            );
        }
    }

    if mode == "all" || mode == "q8med" {
        // ssm_out / attn_output: Q8_0 n=2048 k=4096 (8.9 MB)
        let (n, k) = (2048usize, 4096usize);
        let rb = (k / 32) * 34;
        let sz = n * rb;
        let copies = 8usize;
        let mut bufs = Vec::new();
        let mut ws = Vec::new();
        for _ in 0..copies {
            let mut w = vec![0u8; sz + 64];
            fill(&mut w[64..]);
            let d = be.alloc_device(w.len()).unwrap();
            be.copy_h2d(d, w.as_ptr(), w.len()).unwrap();
            bufs.push(d + 64);
            ws.push(w);
        }
        be.sync_inner().unwrap();
        let nk: u64 = (n as u64) | ((k as u64) << 32);
        let bytes = (n * rb) as f64;
        for (name, grid) in [("esimd_q8_k1", n.div_ceil(32) as u32), ("esimd_q8_r2", n.div_ceil(64) as u32)] {
            let args = |wp: u64| -> Vec<KernelArg> {
                vec![
                    KernelArg::Ptr(d_y),
                    KernelArg::Ptr(d_x),
                    KernelArg::Ptr(wp),
                    KernelArg::U64(nk),
                    KernelArg::U32(if name == "esimd_q8_k1" { 1u32 << 8 } else { 0 }),
                    KernelArg::F32(0.0),
                ]
            };
            for c in 0..2 {
                be.launch_wg(name, &args(bufs[c]), [grid, 1, 1], 32).unwrap();
            }
            be.sync_inner().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for c in 0..copies {
                    be.launch_wg(name, &args(bufs[c]), [grid, 1, 1], 32).unwrap();
                }
            }
            be.sync_inner().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / (reps * copies) as f64;
            println!("[q8med N={n} K={k} cold x{copies}] {name}: {us:.1} us -> {:.0} GB/s", bytes / 1e9 / (us / 1e6));
        }
    }

    if mode == "all" || mode == "q5k" {
        // gdn batch Q5_K: qkv (8192x2048) + gate (4096x2048) = 17.3 MB, two descs
        let k = 2048usize;
        let rb = (k / 256) * 176;
        let ns = [8192usize, 4096usize];
        let sz = (ns[0] + ns[1]) * rb;
        let copies = 4usize;
        let mut bufs = Vec::new();
        let mut ws = Vec::new();
        for _ in 0..copies {
            let mut w = vec![0u8; sz + 64];
            fill(&mut w[64..]);
            let d = be.alloc_device(w.len()).unwrap();
            be.copy_h2d(d, w.as_ptr(), w.len()).unwrap();
            bufs.push(d + 64);
            ws.push(w);
        }
        be.sync_inner().unwrap();
        let bytes = sz as f64;
        let mut desc_devs = Vec::new();
        for c in 0..copies {
            let mut descs = [BatchDesc {
                y: d_y, x: d_x, w: bufs[c], k: k as u32, n: ns[0] as u32, row_bytes: rb as u32,
                ty: 13, row_start: 0, flags: 0, aux: 0, y_pos_stride: 0, pad: 0,
            }, BatchDesc {
                y: d_y + 32768, x: d_x, w: bufs[c] + (ns[0] * rb) as u64, k: k as u32, n: ns[1] as u32,
                row_bytes: rb as u32, ty: 13, row_start: 0, flags: 0, aux: 0, y_pos_stride: 0, pad: 0,
            }];
            let mut bytes64 = [0u8; 128];
            unsafe {
                std::ptr::copy_nonoverlapping(descs.as_mut_ptr() as *const u8, bytes64.as_mut_ptr(), 128);
            }
            let d = be.alloc_device(128).unwrap();
            be.copy_h2d(d, bytes64.as_ptr(), 128).unwrap();
            desc_devs.push(d);
        }
        be.sync_inner().unwrap();
        let total_n: usize = ns.iter().sum();
        for (label, name, ks, r2) in [
            ("q5k (r1, ks=1)", "esimd_batch_q5k", 1u32, false),
            ("q5k_r2 (ks=1)", "esimd_batch_q5k_r2", 1u32, true),
            ("q5k (r1, ks=2)", "esimd_batch_q5k", 2u32, false),
        ] {
            let pairs: usize = ns.iter().map(|n| (n + 1) / 2).sum();
            let grid = if r2 {
                (pairs.div_ceil(32)).max(1) as u32
            } else {
                let rows_per_wg = 32 / ks as usize;
                (total_n.div_ceil(rows_per_wg)).max(1) as u32
            };
            let pack: u64 = 2 | ((ks as u64) << 8) | ((total_n as u64) << 34);
            let args = |dp: u64| -> Vec<KernelArg> {
                let mut v = vec![KernelArg::Ptr(dp), KernelArg::U64(pack)];
                for j in 0..8 {
                    v.push(KernelArg::Ptr(if j == 1 { d_y + 32768 } else { d_y }));
                }
                v
            };
            for c in 0..2 {
                be.launch_wg(name, &args(desc_devs[c]), [grid, 1, 1], 32).unwrap();
            }
            be.sync_inner().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for c in 0..copies {
                    be.launch_wg(name, &args(desc_devs[c]), [grid, 1, 1], 32).unwrap();
                }
            }
            be.sync_inner().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / (reps * copies) as f64;
            println!("[q5k {label} grid={grid}] {us:.1} us -> {:.0} GB/s ({:.1} MB)", bytes / 1e9 / (us / 1e6), bytes / 1e6);
        }
    }
}
