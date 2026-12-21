//! Phase 0 check for the SYCL kernel DLL (`kernels/build_sycl.bat`).
//!
//! 1) loads haomana_kernels.dll and prints its ABI version
//! 2) attaches a SYCL queue to the host L0 backend's immediate compute list
//! 3) runs the probe kernel `y = a*x + b` and compares against the CPU
//! 4) optional microbench: `--bench <us>` measures probe latency on the
//!    attached command list (sync with `sync_inner` / device timestamp).
//!
//! Usage:
//!   sycl_check              # load + interop init + numeric probe
//!   sycl_check --load-only  # just LoadLibrary + symbol resolution (no GPU)
//!   sycl_check --standalone # use the DLL's own default-device queue instead
//!   sycl_check --bench 200  # also time the probe kernel (200 iterations)

use haomana_kernels::KernelBackend;
use haomana_kernels_l0::sycl::SyclLib;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let standalone = args.iter().any(|a| a == "--standalone");
    let load_only = args.iter().any(|a| a == "--load-only");
    let own_alloc = args.iter().any(|a| a == "--own-alloc");
    let mut bench_iters = 0usize;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--bench" && i + 1 < args.len() {
            bench_iters = args[i + 1].parse().unwrap_or(0);
            i += 1;
        }
        i += 1;
    }

    let t0 = Instant::now();
    let lib = match SyclLib::open() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[sycl_check] FAIL load DLL: {e}");
            std::process::exit(1);
        }
    };
    println!("[sycl_check] DLL loaded in {:.1} ms, ABI v{}", t0.elapsed().as_secs_f64() * 1e3, lib.version());
    if load_only {
        println!("[sycl_check] --load-only: skipping queue init / GPU work");
        return;
    }

    let n: usize = 1024;
    let a = 1.5f32;
    let b = -0.25f32;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 - 0.5).collect();
    let expect: Vec<f32> = x.iter().map(|v| a * v + b).collect();

    let t1 = Instant::now();
    // Backend handle is kept alive for the interop init; in standalone mode we
    // do not touch Level Zero at all.
    let be = if standalone {
        None
    } else {
        match L0Backend::new() {
            Ok(b) => {
                println!(
                    "[sycl_check] L0 backend ready in {:.1} ms ({:?})",
                    t1.elapsed().as_secs_f64() * 1e3,
                    b.device_info().map(|d| d.name).unwrap_or_default()
                );
                Some(b)
            }
            Err(e) => {
                eprintln!("[sycl_check] FAIL L0 backend: {e}");
                std::process::exit(1);
            }
        }
    };
    let t2 = Instant::now();
    let init_res = match &be {
        Some(b) => lib.init(Some(b.native_handles())),
        None => lib.init(None),
    };
    if let Err(e) = init_res {
        eprintln!("[sycl_check] FAIL init: {e}");
        std::process::exit(1);
    }
    println!(
        "[sycl_check] SYCL queue init ({}) in {:.1} ms",
        if standalone { "standalone" } else { "L0 interop" },
        t2.elapsed().as_secs_f64() * 1e3
    );

    // Buffers: allocate from the L0 backend (interop) or from the DLL itself.
    let (dx, dy, host_rd) = match &be {
        Some(bk) if !own_alloc => {
            let dx = bk.alloc_device(n * 4).expect("alloc x");
            let dy = bk.alloc_device(n * 4).expect("alloc y");
            bk.copy_h2d(dx, x.as_ptr() as *const u8, n * 4).expect("h2d x");
            (dx, dy, None)
        }
        _ => {
            let dx = lib.malloc_device((n * 4) as u64).expect("sycl malloc x");
            let dy = lib.malloc_device((n * 4) as u64).expect("sycl malloc y");
            lib.copy_h2d(dx, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * 4) })
                .expect("sycl h2d x");
            (dx, dy, Some(()))
        }
    };

    if let Err(e) = lib.probe_axpy(dy, dx, n as u32, a, b) {
        eprintln!("[sycl_check] FAIL probe_axpy: {e}");
        std::process::exit(1);
    }
    let mut got = vec![0f32; n];
    match host_rd {
        Some(()) => {
            if let Err(e) = lib.sync() {
                eprintln!("[sycl_check] FAIL sync: {e}");
                std::process::exit(1);
            }
            let mut bytes = vec![0u8; n * 4];
            lib.copy_d2h(&mut bytes, dy).expect("sycl d2h y");
            for k in 0..n {
                got[k] = f32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap());
            }
        }
        None => {
            let bk = be.as_ref().unwrap();
            if let Err(e) = bk.sync_inner() {
                eprintln!("[sycl_check] FAIL sync_inner: {e}");
                std::process::exit(1);
            }
            bk.copy_d2h(got.as_mut_ptr() as *mut u8, dy, n * 4).expect("d2h y");
        }
    }
    let mut max_err = 0f32;
    for k in 0..n {
        let e = (got[k] - expect[k]).abs();
        if e > max_err {
            max_err = e;
        }
    }
    let ok = max_err <= 1e-5f32;
    println!(
        "[sycl_check] probe_axpy n={n} max_abs_err={max_err:.3e} -> {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok {
        for k in [0usize, 1, n / 2, n - 1] {
            println!("  [{k}] got {} expect {}", got[k], expect[k]);
        }
        std::process::exit(1);
    }

    if bench_iters > 0 {
        let bk = be.as_ref().unwrap();
        // warm-up
        for _ in 0..8 {
            lib.probe_axpy(dy, dx, n as u32, a, b).expect("probe warm");
        }
        bk.sync_inner().expect("sync warm");
        let mut best = f64::MAX;
        let mut total = 0f64;
        for _ in 0..bench_iters {
            let t = Instant::now();
            lib.probe_axpy(dy, dx, n as u32, a, b).expect("probe");
            bk.sync_inner().expect("sync");
            let dt = t.elapsed().as_secs_f64() * 1e6;
            total += dt;
            if dt < best {
                best = dt;
            }
        }
        println!(
            "[sycl_check] probe_axpy launch+sync: avg {:.2} us, min {:.2} us ({} iters)",
            total / bench_iters as f64,
            best,
            bench_iters
        );

        // host-visible ordering check: append a L0 timestamp after the SYCL launch
        let slot = bk.alloc_host_pinned(64).expect("ts slot");
        let mut last = 0u64;
        let mut ok_ts = true;
        for _ in 0..bench_iters {
            lib.probe_axpy(dy, dx, n as u32, a, b).expect("probe");
            bk.append_timestamp(slot).expect("ts");
            bk.sync_inner().expect("sync");
            let ts = unsafe { *(slot as *const u64) };
            if ts <= last {
                ok_ts = false;
            }
            last = ts;
        }
        println!(
            "[sycl_check] L0 timestamp after SYCL launch: monotonic={} (last={last})",
            if ok_ts { "yes" } else { "NO" }
        );
    }

    let _ = lib.shutdown();
    println!("[sycl_check] DONE");
}
