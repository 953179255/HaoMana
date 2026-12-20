//! Probe total pinned host memory capacity with several chunks.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;
fn main() {
    let be = L0Backend::new().expect("l0");
    let chunk_mb: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let max_chunks: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut ptrs = Vec::new();
    let t = Instant::now();
    let mut total = 0usize;
    for i in 0..max_chunks {
        match be.alloc_host_pinned(chunk_mb * 1024 * 1024) {
            Ok(p) => {
                unsafe {
                    let mut o = 0usize;
                    while o < chunk_mb * 1024 * 1024 {
                        *((p as usize + o) as *mut u8) = (o & 0xff) as u8;
                        o += 4096;
                    }
                }
                ptrs.push(p);
                total += chunk_mb;
                println!("chunk {i}: {chunk_mb} MiB ok (total {total} MiB, {:.1}s)", t.elapsed().as_secs_f32());
            }
            Err(e) => { println!("chunk {i}: failed at total {total} MiB: {e}"); break; }
        }
    }
    println!("total pinned: {total} MiB");
    for p in ptrs { let _ = be.free(p); }
}
