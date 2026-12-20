//! Simple multi-threaded streaming read bandwidth over a large buffer.
use rayon::prelude::*;
use std::time::Instant;
fn main() {
    let mb: usize = std::env::var("MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let buf = vec![1u8; mb * 1024 * 1024];
    let t = rayon::current_num_threads();
    let chunk = buf.len() / t;
    let scan = || -> u64 {
        buf.par_chunks(chunk).map(|c| {
            let mut a = 0u64;
            let p = c.as_ptr();
            let mut i = 0usize;
            while i + 32 <= c.len() {
                unsafe { a ^= (p.add(i) as *const u64).read_unaligned(); }
                i += 32;
            }
            a
        }).sum()
    };
    let s = scan();
    let reps = 4;
    let t0 = Instant::now();
    let mut acc = s;
    for _ in 0..reps { acc ^= scan(); }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let gbs = (mb as f64 * (reps + 1) as f64 / 1024.0) / (ms / 1e3);
    println!("threads={t} {mb}MB: {ms:.1} ms -> {gbs:.1} GB/s (acc {acc:x})");
}
