//! Microbenchmark of the streaming MoE prefetch pattern (mmap -> pinned -> VRAM).
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Layer {
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    gb: usize,
    ub: usize,
    db: usize,
}
unsafe impl Send for Layer {}
unsafe impl Sync for Layer {}

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let layers_n = 40usize;
    let names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let mut ws: Vec<Vec<Weight>> = Vec::new();
    for l in 0..layers_n {
        ws.push(names.iter().map(|n| Weight::new(&g, &format!("blk.{l}.{n}")).unwrap()).collect());
    }
    let layer_bytes: usize = ws[0].iter().map(|w| w.rows_bytes(0, w.nrows).len()).sum();
    let n_exp = 256usize;
    let mut layers: Vec<Layer> = Vec::new();
    for l in 0..layers_n {
        let gl = ws[l][0].rows_bytes(0, ws[l][0].nrows).len();
        let ul = ws[l][1].rows_bytes(0, ws[l][1].nrows).len();
        let dl = ws[l][2].rows_bytes(0, ws[l][2].nrows).len();
        layers.push(Layer {
            gate: ws[l][0].rows_bytes(0, ws[l][0].nrows).as_ptr(),
            up: ws[l][1].rows_bytes(0, ws[l][1].nrows).as_ptr(),
            down: ws[l][2].rows_bytes(0, ws[l][2].nrows).as_ptr(),
            gb: gl / n_exp,
            ub: ul / n_exp,
            db: dl / n_exp,
        });
    }
    let be = L0Backend::new().expect("l0");
    let dev = be.alloc_device(layer_bytes).expect("dev");
    let pin = be.alloc_host_pinned(layer_bytes).expect("pin");
    let pin_base = pin;
    // warm page cache
    let t = Instant::now();
    let mut acc = 0u64;
    for l in 0..layers_n {
        for w in &ws[l] {
            let b = w.rows_bytes(0, w.nrows);
            let mut i = 0usize;
            while i < b.len() {
                acc ^= b[i] as u64;
                i += 4096;
            }
        }
    }
    println!("warm {:.0}ms acc={acc:x}", t.elapsed().as_secs_f64() * 1e3);

    let n_reg = |ly: &Layer| {
        let g_reg = n_exp * ly.gb;
        let u_reg = n_exp * ly.ub;
        (g_reg, u_reg, n_exp * ly.db)
    };

    let chunk_e: usize = std::env::var("CHUNK_E").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let piece: usize = std::env::var("PIECE_KB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096) * 1024;
    // Mode 0: engine pattern (thread + per-chunk par_iter of 4MB pieces), pipelined DMA
    // Mode 1: host copy with one par_iter over all pieces, then DMA all
    // Mode 2: host copy chunked par_iter without thread (sync), then DMA
    // Mode 3: pure H2D from pinned (no host copy)
    for mode in 0..4 {
        let mut tot = 0.0f64;
        let mut host = 0.0f64;
        let mut dma = 0.0f64;
        for l in 0..layers_n {
            let ly = &layers[l];
            let (g_reg, u_reg, d_reg) = n_reg(ly);
            let gate_p = ly.gate as usize;
            let up_p = ly.up as usize;
            let down_p = ly.down as usize;
            let t0 = Instant::now();
            if mode == 0 {
                let chunks: Vec<(usize, usize)> =
                    (0..n_exp).step_by(chunk_e).map(|e0| (e0, (e0 + chunk_e).min(n_exp))).collect();
                let ready = AtomicUsize::new(0);
                std::thread::scope(|sc| {
                    let chunks_ref = &chunks;
                    let ready_ref = &ready;
                    sc.spawn(move || {
                        use rayon::prelude::*;
                        for (ci, &(e0, e1)) in chunks_ref.iter().enumerate() {
                            let ng = e1 - e0;
                            let gm = e0 * ly.gb;
                            let um = e0 * ly.ub;
                            let dm = e0 * ly.db;
                            let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
                            let mut add = |src: usize, dst: usize, len: usize| {
                                let mut p = 0usize;
                                while p < len {
                                    let n = (len - p).min(piece);
                                    tasks.push((src + p, dst + p, n));
                                    p += n;
                                }
                            };
                            add(gate_p + gm, (pin_base + gm as u64) as usize, ng * ly.gb);
                            add(up_p + um, (pin_base + (g_reg + um) as u64) as usize, ng * ly.ub);
                            add(down_p + dm, (pin_base + (g_reg + u_reg + dm) as u64) as usize, ng * ly.db);
                            tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                                std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                            });
                            ready_ref.store(ci + 1, Ordering::Release);
                        }
                    });
                    for (ci, &(e0, e1)) in chunks.iter().enumerate() {
                        while ready.load(Ordering::Acquire) <= ci {
                            std::hint::spin_loop();
                        }
                        let ng = e1 - e0;
                        let gm = e0 * ly.gb;
                        let um = e0 * ly.ub;
                        let dm = e0 * ly.db;
                        be.copy_h2d_async_copyq(dev + gm as u64, (pin_base + gm as u64) as *const u8, ng * ly.gb).unwrap();
                        be.copy_h2d_async_copyq(dev + (g_reg + um) as u64, (pin_base + (g_reg + um) as u64) as *const u8, ng * ly.ub).unwrap();
                        be.copy_h2d_async_copyq(dev + (g_reg + u_reg + dm) as u64, (pin_base + (g_reg + u_reg + dm) as u64) as *const u8, ng * ly.db).unwrap();
                    }
                });
                be.copyq_sync().unwrap();
                tot += t0.elapsed().as_secs_f64() * 1e3;
            } else if mode == 1 || mode == 2 {
                let t1 = Instant::now();
                {
                    use rayon::prelude::*;
                    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
                    let piece = 4 * 1024 * 1024usize;
                    let mut add = |src: usize, dst: usize, len: usize| {
                        let mut p = 0usize;
                        while p < len {
                            let n = (len - p).min(piece);
                            tasks.push((src + p, dst + p, n));
                            p += n;
                        }
                    };
                    add(gate_p, pin_base as usize, g_reg);
                    add(up_p, (pin_base + g_reg as u64) as usize, u_reg);
                    add(down_p, (pin_base + (g_reg + u_reg) as u64) as usize, d_reg);
                    tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                        std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                    });
                }
                host += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = Instant::now();
                be.copy_h2d_async_copyq(dev, pin_base as *const u8, g_reg).unwrap();
                be.copy_h2d_async_copyq(dev + g_reg as u64, (pin_base + g_reg as u64) as *const u8, u_reg).unwrap();
                be.copy_h2d_async_copyq(dev + (g_reg + u_reg) as u64, (pin_base + (g_reg + u_reg) as u64) as *const u8, d_reg).unwrap();
                be.copyq_sync().unwrap();
                dma += t2.elapsed().as_secs_f64() * 1e3;
                tot += t0.elapsed().as_secs_f64() * 1e3;
            } else {
                be.copy_h2d_async_copyq(dev, pin_base as *const u8, g_reg).unwrap();
                be.copy_h2d_async_copyq(dev + g_reg as u64, (pin_base + g_reg as u64) as *const u8, u_reg).unwrap();
                be.copy_h2d_async_copyq(dev + (g_reg + u_reg) as u64, (pin_base + (g_reg + u_reg) as u64) as *const u8, d_reg).unwrap();
                be.copyq_sync().unwrap();
                tot += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        println!(
            "mode{mode}: {:.0}ms total, {:.2}ms/layer ({:.1} GB/s) host={:.0} dma={:.0}",
            tot,
            tot / layers_n as f64,
            (layer_bytes * layers_n) as f64 / 1e9 / (tot / 1e3),
            host,
            dma
        );
    }
    let _ = be.free(dev);
    let _ = be.free(pin);
}
