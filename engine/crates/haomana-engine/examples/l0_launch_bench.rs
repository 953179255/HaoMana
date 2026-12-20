//! Host-side cost of appending kernels/copies to the immediate L0 list.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().expect("l0");
    let buf = be.alloc_device(4096).expect("alloc");
    let host = be.alloc_host_pinned(4096).expect("host");
    // warm up
    for _ in 0..100 {
        be.launch("hm_zero", &[KernelArg::Ptr(buf), KernelArg::U32(16)], [1, 1, 1]).unwrap();
    }
    be.sync_inner().unwrap();
    let n = 20000;
    let t = Instant::now();
    for _ in 0..n {
        be.launch("hm_zero", &[KernelArg::Ptr(buf), KernelArg::U32(16)], [1, 1, 1]).unwrap();
    }
    let launch_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    let t = Instant::now();
    be.sync_inner().unwrap();
    let drain_ms = t.elapsed().as_secs_f64() * 1e3;

    // with a barrier between each launch
    let t = Instant::now();
    for _ in 0..n {
        be.launch("hm_zero", &[KernelArg::Ptr(buf), KernelArg::U32(16)], [1, 1, 1]).unwrap();
        be.append_barrier().unwrap();
    }
    let launch_bar_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    be.sync_inner().unwrap();

    let t = Instant::now();
    for _ in 0..n {
        be.copy_d2d_async(buf, buf, 64).unwrap();
    }
    let copy_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    be.sync_inner().unwrap();

    // launch_wg variant (mutex + map lookup)
    let t = Instant::now();
    for _ in 0..n {
        be.launch_wg("hm_zero", &[KernelArg::Ptr(buf), KernelArg::U32(16)], [1, 1, 1], 64).unwrap();
    }
    let lwg_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    be.sync_inner().unwrap();
    let _ = host;
    println!(
        "launch={launch_us:.3}us launch+bar={launch_bar_us:.3}us copy_d2d={copy_us:.3}us launch_wg={lwg_us:.3}us drain={drain_ms:.2}ms"
    );
}
