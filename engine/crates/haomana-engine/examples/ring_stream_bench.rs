//! Stream one 416 MiB layer mmap -> pinned ring -> VRAM with a ring of
//! configurable size: tests whether small rings (L3-resident pinned writes)
//! speed up the concurrent host-copy + copy-engine DMA pattern.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

struct Layer {
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    gb: usize,
    ub: usize,
    db: usize,
    total: usize,
}
unsafe impl Send for Layer {}
unsafe impl Sync for Layer {}

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let mut ws: Vec<Vec<Weight>> = Vec::new();
    for l in 0..40 {
        ws.push(names.iter().map(|n| Weight::new(&g, &format!("blk.{l}.{n}")).unwrap()).collect());
    }
    let n_exp = 256usize;
    let mut layers: Vec<Layer> = Vec::new();
    for l in 0..40 {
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
            total: gl + ul + dl,
        });
    }
    let layer_bytes = layers[0].total;
    // warm page cache
    let mut acc = 0u64;
    for l in 0..40 {
        for w in &ws[l] {
            let b = w.rows_bytes(0, w.nrows);
            let mut i = 0usize;
            while i < b.len() { acc ^= unsafe { *b.as_ptr().add(i) } as u64; i += 4096; }
        }
    }
    println!("warm acc={acc:x} layer={:.1} MiB", layer_bytes as f64 / 1048576.0);
    let be = L0Backend::new().expect("l0");
    let dev = be.alloc_device(layer_bytes).expect("dev");

    for ring_mb in [16usize, 32, 48, 64, 96, 128, 416] {
        let ring = ring_mb * 1024 * 1024;
        let pin = be.alloc_host_pinned(ring).expect("pin");
        let nslots = ring / (32 * layers[0].gb.max(layers[0].ub).max(layers[0].db)); // approximate
        let _ = nslots;
        let mut tot = 0.0f64;
        for l in 0..40 {
            let ly = &layers[l];
            let t0 = Instant::now();
            // Expert chunk = 32 experts -> bytes per chunk (gate+up+down interleaved per expert into ring)
            // Layout in ring: sequential stream of (gate_chunk, up_chunk, down_chunk) pieces.
            let chunk_e = if ring >= 64 * 1024 * 1024 { 32usize } else { 8usize };
            let chunk_bytes = chunk_e * (ly.gb + ly.ub + ly.db);
            // number of ring slots (must be >= 2 for overlap)
            let nslots = (ring / chunk_bytes).max(1);
            let g_reg = n_exp * ly.gb;
            let u_reg = n_exp * ly.ub;
            let d_reg = n_exp * ly.db;
            let mut tasks: Vec<(usize, usize, usize, usize, usize)> = Vec::new(); // (chunk idx, ring off, src, len, kind)
            // Build chunk list: each chunk copies 32 experts' gate, up, down into ring slot
            let nchunks = n_exp / chunk_e;
            let ready = AtomicUsize::new(0);
            let done_dma = Mutex::new(0usize);
            // copy thread: for each chunk, copy into slot ci % nslots, wait until that slot's previous DMA is done
            let g_p = ly.gate as usize;
            let u_p = ly.up as usize;
            let d_p = ly.down as usize;
            let gb = ly.gb;
            let ub = ly.ub;
            let db = ly.db;
            let pin_base = pin;
            let ready_ref = &ready;
            let done_ref = &done_dma;
            let be_ref = &be;
            let dev_base = dev;
            std::thread::scope(|sc| {
                sc.spawn(move || {
                    for ci in 0..nchunks {
                        // wait for slot free: DMA for chunk ci-nslots finished
                        if ci >= nslots {
                            loop {
                                let d = *done_ref.lock().unwrap();
                                if d >= ci - nslots + 1 { break; }
                                std::hint::spin_loop();
                            }
                        }
                        let slot = (ci % nslots) as u64 * chunk_bytes as u64;
                        let e0 = ci * chunk_e;
                        let gm = e0 * gb;
                        let um = e0 * ub;
                        let dm = e0 * db;
                        unsafe {
                            std::ptr::copy_nonoverlapping((g_p + gm) as *const u8, (pin_base + slot) as *mut u8, chunk_e * gb);
                            std::ptr::copy_nonoverlapping((u_p + um) as *const u8, (pin_base + slot + (chunk_e * gb) as u64) as *mut u8, chunk_e * ub);
                            std::ptr::copy_nonoverlapping((d_p + dm) as *const u8, (pin_base + slot + (chunk_e * (gb + ub)) as u64) as *mut u8, chunk_e * db);
                        }
                        ready_ref.store(ci + 1, Ordering::Release);
                    }
                });
                // main: issue DMA per chunk into dev at proper offsets
                for ci in 0..nchunks {
                    while ready.load(Ordering::Acquire) <= ci { std::hint::spin_loop(); }
                    let slot = (ci % nslots) as u64 * chunk_bytes as u64;
                    let e0 = ci * chunk_e;
                    let gm = e0 * gb;
                    let um = e0 * ub;
                    let dm = e0 * db;
                    be_ref.copy_h2d_async_copyq(dev_base + gm as u64, (pin_base + slot) as *const u8, chunk_e * gb).unwrap();
                    be_ref.copy_h2d_async_copyq(dev_base + (g_reg + um) as u64, (pin_base + slot + (chunk_e * gb) as u64) as *const u8, chunk_e * ub).unwrap();
                    be_ref.copy_h2d_async_copyq(dev_base + (g_reg + u_reg + dm) as u64, (pin_base + slot + (chunk_e * (gb + ub)) as u64) as *const u8, chunk_e * db).unwrap();
                    // track completion: wait for copies older than nslots
                    be_ref.copyq_sync().unwrap();
                    *done_ref.lock().unwrap() = ci + 1;
                }
            });
            tot += t0.elapsed().as_secs_f64() * 1e3;
        }
        println!("ring={ring_mb}MB: {:.1} ms/layer ({:.2} GB/s)", tot / 40.0, (layer_bytes * 40) as f64 / 1e9 / (tot / 1e3));
        let _ = be.free(pin);
    }
    let _ = be.free(dev);
}
