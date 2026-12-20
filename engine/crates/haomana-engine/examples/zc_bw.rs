//! Zero-copy GPU read bandwidth from pinned host memory (and VRAM) using the
//! existing hm_gemv_bf16 kernel: w [N][K] bf16, x [K] f32, y [N] f32.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    eprintln!("l0 ok");
    let k = 8192usize;
    let n = 2048usize;
    let wbytes = n * k * 2; // 32 MiB
    let iters = 8usize;
    let pin = be.alloc_host_pinned(wbytes).expect("pin");
    eprintln!("pin ok {pin:x}");
    unsafe { std::ptr::write_bytes(pin as *mut u8, 0x3c, wbytes); }
    let devw = be.alloc_device(wbytes).expect("devw");
    be.copy_h2d(devw, pin as *const u8, wbytes).expect("h2d");
    let xv = vec![0f32; k];
    let x = be.alloc_device(k * 4).expect("x");
    be.copy_h2d(x, xv.as_ptr() as *const u8, k * 4).expect("x h2d");
    let y = be.alloc_device(n * 4).expect("y");
    eprintln!("setup done");

    let run = |wp: u64, label: &str| {
        // warmup
        be.launch("hm_gemv_bf16", &[KernelArg::Ptr(y), KernelArg::Ptr(x), KernelArg::Ptr(wp), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32, 1, 1]).unwrap();
        be.synchronize().unwrap();
        eprintln!("warm {label} ok");
        let t = Instant::now();
        for _ in 0..iters {
            be.launch("hm_gemv_bf16", &[KernelArg::Ptr(y), KernelArg::Ptr(x), KernelArg::Ptr(wp), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32, 1, 1]).unwrap();
        }
        be.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let gbs = (wbytes * iters) as f64 / 1e9 / (ms / 1e3);
        println!("{label}: {:.1} ms for {} x {:.1} MiB -> {:.2} GB/s", ms, iters, wbytes as f64 / 1048576.0, gbs);
    };
    run(devw, "vram    ");
    run(pin, "pinned  ");
    // Also test larger pinned allocation (256 MiB) across slices to check scaling
    let big = 256usize * 1024 * 1024;
    let pin2 = be.alloc_host_pinned(big).expect("pin2");
    unsafe { std::ptr::write_bytes(pin2 as *mut u8, 0x3c, big); }
    let slices = big / wbytes;
    let t = Instant::now();
    for s in 0..slices {
        be.launch("hm_gemv_bf16", &[KernelArg::Ptr(y), KernelArg::Ptr(x), KernelArg::Ptr(pin2 + (s * wbytes) as u64), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32, 1, 1]).unwrap();
    }
    be.synchronize().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("pinned256: {:.1} ms for {} x 32 MiB -> {:.2} GB/s", ms, slices, (big as f64) / 1e9 / (ms / 1e3));
    // Multi-launch single 256 MiB buffer as n=16384 rows (one launch)
    let n2 = big / (k * 2);
    let y2 = be.alloc_device(n2 * 4).expect("y2");
    be.synchronize().unwrap();
    let t = Instant::now();
    be.launch("hm_gemv_bf16", &[KernelArg::Ptr(y2), KernelArg::Ptr(x), KernelArg::Ptr(pin2), KernelArg::U32(n2 as u32), KernelArg::U32(k as u32)], [n2 as u32, 1, 1]).unwrap();
    be.synchronize().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("pinned256 one launch: {:.1} ms -> {:.2} GB/s", ms, (big as f64) / 1e9 / (ms / 1e3));
    let _ = be.free(y2);
    let _ = be.free(pin2);
    let _ = be.free(y);
    let _ = be.free(x);
    let _ = be.free(devw);
    let _ = be.free(pin);
}
