//! Async pageable (mmap) H2D copies on the copy queue: does the driver
//! pipeline its internal bounce when many copies are queued back-to-back?
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let mut ws = Vec::new();
    for n in names { ws.push(Weight::new(&g, &format!("blk.0.{n}")).unwrap()); }
    let srcs: Vec<&[u8]> = ws.iter().map(|w| w.rows_bytes(0, w.nrows)).collect();
    let total: usize = srcs.iter().map(|s| s.len()).sum();
    // warm page cache
    let mut acc = 0u64;
    for s in &srcs { let mut i = 0usize; while i < s.len() { acc ^= unsafe { *s.as_ptr().add(i) } as u64; i += 4096; } }
    println!("total={total} ({:.1} MiB) acc={acc:x}", total as f64 / 1048576.0);
    let be = L0Backend::new().expect("l0");
    let dev = be.alloc_device(total).expect("dev");
    let pin = be.alloc_host_pinned(total).expect("pin");
    // warm pinned copy
    unsafe { std::ptr::copy_nonoverlapping(srcs[0].as_ptr(), pin as *mut u8, 64 * 1024 * 1024); }

    let run = |mode: u32, chunk: usize| {
        let t = Instant::now();
        let mut off = 0usize;
        // piece together contiguous regions from the three tensors
        let mut regions: Vec<(usize, usize)> = Vec::new(); // (src addr, len)
        for s in &srcs {
            let mut p = 0usize;
            while p < s.len() { let n = chunk.min(s.len() - p); regions.push((s.as_ptr() as usize + p, n)); p += n; }
        }
        for &(src, len) in &regions {
            let dst = dev + off as u64;
            match mode {
                0 => { // direct pageable, copy queue
                    be.copy_h2d_async_copyq(dst, src as *const u8, len).unwrap();
                }
                1 => { // pinned, copy queue
                    be.copy_h2d_async_copyq(dst, (pin as usize + off) as *const u8, len).unwrap();
                }
                _ => { // direct pageable, compute queue
                    be.copy_h2d_async(dst, src as *const u8, len).unwrap();
                }
            }
            off += len;
        }
        if mode == 2 { be.sync_inner().unwrap(); } else { be.copyq_sync().unwrap(); }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("mode={mode} chunk={}KB: {:.1} ms -> {:.2} GB/s", chunk / 1024, ms, total as f64 / 1e9 / (ms / 1e3));
    };
    for chunk in [1usize << 20, 4 << 20, 16 << 20, 64 << 20] {
        run(1, chunk);
        run(0, chunk);
        run(2, chunk);
    }
    let _ = be.free(dev);
    let _ = be.free(pin);
}
