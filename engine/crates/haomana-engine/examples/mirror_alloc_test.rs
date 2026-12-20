//! Test: allocate a full pinned expert mirror (40*256 slots of 1.62 MiB in
//! chunked pinned allocations) + device cache allocation + kernel run.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    let args: Vec<String> = std::env::args().collect();
    let chunk_slots: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let total_slots: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10240);
    let slot_bytes = 1620 * 1024usize;
    let dev_mb: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3800);
    let t0 = Instant::now();
    let mut chunks = Vec::new();
    let mut done = 0usize;
    while done < total_slots {
        let ns = chunk_slots.min(total_slots - done);
        match be.alloc_host_pinned(ns * slot_bytes) {
            Ok(p) => {
                // touch pages
                unsafe {
                    let mut o = 0;
                    while o < ns * slot_bytes {
                        *((p as usize + o) as *mut u8) = 1;
                        o += 4096;
                    }
                }
                chunks.push(p);
                done += ns;
                if done % 1024 == 0 || done == total_slots {
                    println!("pinned {done}/{total_slots} slots ({:.2} GiB) in {:.2}s", (done * slot_bytes) as f64 / 1073741824.0, t0.elapsed().as_secs_f32());
                }
            }
            Err(e) => {
                println!("pinned alloc failed at {done} slots: {e}");
                break;
            }
        }
    }
    let t1 = Instant::now();
    match be.alloc_device(dev_mb * 1024 * 1024) {
        Ok(d) => {
            println!("device alloc {dev_mb} MiB ok in {:.2}s", t1.elapsed().as_secs_f32());
            // run a kernel reading pinned memory
            let src = chunks[0];
            let host = be.alloc_host_pinned(4096).unwrap();
            unsafe {
                for i in 0..1024 {
                    *((host as usize + i * 4) as *mut f32) = i as f32;
                }
            }
            match be.launch("hm_bf16_round", &[KernelArg::Ptr(host), KernelArg::U32(1024)], [4, 1, 1]) {
                Ok(_) => {
                    let _ = be.sync_inner();
                    let v = unsafe { *((host as usize + 4) as *const f32) };
                    println!("kernel on pinned ok: v={v}");
                }
                Err(e) => println!("kernel failed: {e}"),
            }
            let _ = be.free(d);
            let _ = be.free(host);
            let _ = src;
        }
        Err(e) => println!("device alloc {dev_mb} MiB FAILED: {e}"),
    }
    for p in chunks {
        let _ = be.free(p);
    }
}
