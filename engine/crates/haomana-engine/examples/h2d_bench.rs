//! Pinned host -> device copy bandwidth (compute queue vs copy queue) and
//! host RAM memcpy bandwidth.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    let bytes = 415usize * 1024 * 1024; // one layer of experts
    let dev = be.alloc_device(bytes).expect("dev");
    let pin = be.alloc_host_pinned(bytes).expect("pin");
    let src = vec![1u8; bytes];
    // warm
    be.copy_h2d_async(dev, pin as *const u8, 64 * 1024 * 1024).unwrap();
    be.sync_inner().unwrap();
    for r in 0..2 {
        let t = Instant::now();
        let chunk = 32usize * 1024 * 1024;
        let mut off = 0usize;
        while off < bytes {
            let n = chunk.min(bytes - off);
            be.copy_h2d_async(dev + off as u64, (pin + off as u64) as *const u8, n).unwrap();
            off += n;
        }
        be.sync_inner().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("h2d compute-queue run{r}: {ms:.1} ms = {:.2} GB/s", bytes as f64 / 1e9 / (ms / 1e3));
    }
    if be.has_copy_queue() {
        for r in 0..2 {
            let t = Instant::now();
            let chunk = 32usize * 1024 * 1024;
            let mut off = 0usize;
            while off < bytes {
                let n = chunk.min(bytes - off);
                be.copy_h2d_async_copyq(dev + off as u64, (pin + off as u64) as *const u8, n).unwrap();
                off += n;
            }
            be.copyq_sync().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("h2d copy-queue run{r}: {ms:.1} ms = {:.2} GB/s", bytes as f64 / 1e9 / (ms / 1e3));
        }
    }
    // host RAM -> pinned memcpy (single thread and 8 threads)
    {
        let dst = unsafe { std::slice::from_raw_parts_mut(pin as *mut u8, bytes) };
        let t = Instant::now();
        dst.copy_from_slice(&src);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("memcpy 1 thread: {ms:.1} ms = {:.2} GB/s (read+write)", bytes as f64 * 2.0 / 1e9 / (ms / 1e3));
    }
    {
        use rayon::prelude::*;
        let t = Instant::now();
        let piece = 4 * 1024 * 1024usize;
        let tasks: Vec<(usize, usize)> = (0..bytes).step_by(piece).map(|o| (o, piece.min(bytes - o))).collect();
        tasks.par_iter().for_each(|&(o, n)| unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(o), (pin as *mut u8).add(o), n);
        });
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("memcpy rayon {}t: {ms:.1} ms = {:.2} GB/s (read+write)", rayon::current_num_threads(), bytes as f64 * 2.0 / 1e9 / (ms / 1e3));
    }
    let _ = be.free(dev);
    let _ = be.free(pin);
}
