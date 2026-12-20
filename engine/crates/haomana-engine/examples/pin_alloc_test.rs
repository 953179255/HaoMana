use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;
fn main() {
    let be = L0Backend::new().expect("l0");
    let gib: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let bytes = gib * 1024 * 1024 * 1024;
    let t = Instant::now();
    match be.alloc_host_pinned(bytes) {
        Ok(p) => {
            println!("pinned {gib} GiB ok at 0x{p:x} in {:.2}s", t.elapsed().as_secs_f32());
            // touch a page every 2MB to confirm commit
            let t2 = Instant::now();
            unsafe {
                let mut i = 0usize;
                while i < bytes {
                    *((p as usize + i) as *mut u8) = (i & 0xff) as u8;
                    i += 2 * 1024 * 1024;
                }
            }
            println!("touched in {:.2}s", t2.elapsed().as_secs_f32());
            let _ = be.free(p);
        }
        Err(e) => println!("pinned {gib} GiB failed: {e}"),
    }
}
