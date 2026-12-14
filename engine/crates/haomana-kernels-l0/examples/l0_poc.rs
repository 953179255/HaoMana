//! T1 (A0 POC): Level Zero FFI + first AOT kernel + pinned-host bandwidth.
//!
//! Checklist (plan §11.3 T1):
//!  1. numeric: haomana_gemv_bf16 vs CPU reference (bf16 inputs, f32 accumulate)
//!  2. device timestamps readable (zeCommandListAppendWriteGlobalTimestamp)
//!  3. first-call vs warm timing (no JIT tax on an AOT native binary)
//!  4. pinned host H2D bandwidth >= 15 GB/s (and vs pageable for contrast)

use haomana_kernels::reference::gemv_bf16 as cpu_gemv;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let r = 0x7fffu32 + ((b >> 16) & 1);
    ((b.wrapping_add(r)) >> 16) as u16
}
fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

struct Lcg(u64);
impl Lcg {
    fn next_f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((self.0 >> 40) as f32) / (1u32 << 24) as f32; // [0,1)
        v * 2.0 - 1.0
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut ok = true;
    let t_init = Instant::now();
    let be = match L0Backend::new() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("INIT FAILED: {e}");
            std::process::exit(1);
        }
    };
    println!("[poc] backend init + module load: {:.1} ms", t_init.elapsed().as_secs_f64() * 1e3);
    match be.device_info() {
        Ok(i) => println!(
            "[poc] device: {:?} vendor=0x{:x} device=0x{:x} maxAlloc={:.2} GiB",
            i.name,
            i.vendor_id,
            i.device_id,
            be.max_mem_alloc_size() as f64 / 1073741824.0
        ),
        Err(e) => println!("[poc] device_info error: {e}"),
    }
    println!(
        "[poc] core clock {} MHz, timerResolution={}, timestampValidBits={}, propsSize={}",
        be.core_clock_rate(),
        be.timer_resolution(),
        be.timestamp_valid_bits(),
        std::mem::size_of::<haomana_kernels_l0::ZeDeviceProperties>()
    );

    // ---------------- 1. numeric check: gemv_bf16 ----------------
    let (n, k) = (1024usize, 1024usize);
    let mut rng = Lcg(0x1234_5678_9abc_def0);
    let mut x_u16 = vec![0u16; k];
    let mut x_f32 = vec![0f32; k];
    for i in 0..k {
        let v = rng.next_f() * 0.5;
        x_u16[i] = f32_to_bf16_bits(v);
        x_f32[i] = bf16_to_f32(x_u16[i]);
    }
    let mut w_u16 = vec![0u16; n * k];
    let mut w_f32 = vec![0f32; n * k];
    for i in 0..n * k {
        let v = rng.next_f() * 0.5;
        w_u16[i] = f32_to_bf16_bits(v);
        w_f32[i] = bf16_to_f32(w_u16[i]);
    }
    let mut y_ref = vec![0f32; n];
    cpu_gemv(&mut y_ref, &x_f32, &w_f32, k);

    let dev_x = be.alloc_device(k * 2).expect("alloc x");
    let dev_w = be.alloc_device(n * k * 2).expect("alloc w");
    let dev_y = be.alloc_device(n * 2).expect("alloc y");
    be.copy_h2d(dev_x, x_u16.as_ptr() as *const u8, k * 2).expect("h2d x");
    be.copy_h2d(dev_w, w_u16.as_ptr() as *const u8, n * k * 2).expect("h2d w");

    // first call (would pay a JIT tax if the binary were not truly AOT)
    let t_first = Instant::now();
    be.gemv_bf16(dev_y, dev_x, dev_w, n as u32, k as u32).expect("gemv first");
    let first_ms = t_first.elapsed().as_secs_f64() * 1e3;

    let mut warm_ms = Vec::new();
    for _ in 0..9 {
        let t = Instant::now();
        be.gemv_bf16(dev_y, dev_x, dev_w, n as u32, k as u32).expect("gemv warm");
        warm_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut y_u16 = vec![0u16; n];
    be.copy_d2h(y_u16.as_mut_ptr() as *mut u8, dev_y, n * 2).expect("d2h y");
    let mut max_abs = 0f32;
    let mut err_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..n {
        let got = bf16_to_f32(y_u16[i]);
        let e = (got - y_ref[i]).abs();
        max_abs = max_abs.max(e);
        err_sq += (e as f64) * (e as f64);
        ref_sq += (y_ref[i] as f64) * (y_ref[i] as f64);
    }
    let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
    let numeric_ok = max_abs < 0.05 && rel_l2 < 0.01;
    ok &= numeric_ok;
    println!(
        "[poc] numeric gemv_bf16 1024x1024: max_abs={:.5} rel_l2={:.6} -> {}",
        max_abs, rel_l2, if numeric_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "[poc] first call {:.3} ms vs warm median {:.3} ms (ratio {:.2}x)",
        first_ms,
        median(warm_ms.clone()),
        first_ms / median(warm_ms)
    );

    // ---------------- 2. device timestamps bracketing the kernel ----------------
    let ts0 = be.alloc_host_pinned(8).expect("ts0");
    let ts1 = be.alloc_host_pinned(8).expect("ts1");
    let mut ts_results = Vec::new();
    for _ in 0..5 {
        be.append_timestamp(ts0).expect("ts0 append");
        be.launch_gemv_async(dev_y, dev_x, dev_w, n as u32, k as u32).expect("launch");
        be.append_timestamp(ts1).expect("ts1 append");
        be.synchronize().expect("sync");
        let a = unsafe { *(ts0 as *const u64) };
        let b = unsafe { *(ts1 as *const u64) };
        ts_results.push((a, b, b.wrapping_sub(a)));
    }
    let (_, _, dt) = ts_results[2];
    let ts_ok = ts_results.iter().all(|(a, b, _)| *b != *a) && dt > 0;
    ok &= ts_ok;
    // With the deprecated ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES stype, Level Zero
    // reports timestamps in nanoseconds (header note), timerResolution is not
    // the unit divisor there.
    println!(
        "[poc] device timestamps: first={} last={} delta={} ticks -> {}",
        ts_results[0].0,
        ts_results[4].1,
        dt,
        if ts_ok { "PASS" } else { "FAIL" }
    );

    // larger GEMV (64 MiB weights) so the weight read streams from DRAM, not cache
    {
        let (bn, bk) = (2048usize, 16384usize);
        let mut xb = vec![0u16; bk];
        let mut rngb = Lcg(42);
        for i in 0..bk {
            xb[i] = f32_to_bf16_bits(rngb.next_f() * 0.5);
        }
        let mut wb = vec![0u16; bn * bk];
        for i in 0..bn * bk {
            wb[i] = f32_to_bf16_bits(rngb.next_f() * 0.5);
        }
        let dxb = be.alloc_device(bk * 2).expect("alloc xb");
        let dwb = be.alloc_device(bn * bk * 2).expect("alloc wb");
        let dyb = be.alloc_device(bn * 2).expect("alloc yb");
        be.copy_h2d(dxb, xb.as_ptr() as *const u8, bk * 2).expect("h2d xb");
        be.copy_h2d(dwb, wb.as_ptr() as *const u8, bn * bk * 2).expect("h2d wb");
        // warmup
        be.gemv_bf16(dyb, dxb, dwb, bn as u32, bk as u32).expect("big warmup");
        let mut big_ticks = Vec::new();
        for _ in 0..5 {
            be.append_timestamp(ts0).expect("ts0");
            be.launch_gemv_async(dyb, dxb, dwb, bn as u32, bk as u32).expect("big launch");
            be.append_timestamp(ts1).expect("ts1");
            be.synchronize().expect("sync");
            let a = unsafe { *(ts0 as *const u64) };
            let b = unsafe { *(ts1 as *const u64) };
            big_ticks.push(b.wrapping_sub(a) as f64);
        }
        let med = median(big_ticks.clone());
        let bytes = (bn * bk * 2 + bk * 2 + bn * 2) as f64;
        // Calibrate the device timestamp unit against the host clock: 100 back-to-back
        // launches inside one timestamp bracket.
        let iters = 100u32;
        be.append_timestamp(ts0).expect("ts0");
        for _ in 0..iters {
            be.launch_gemv_async(dyb, dxb, dwb, bn as u32, bk as u32).expect("big launch");
        }
        be.append_timestamp(ts1).expect("ts1");
        let th = Instant::now();
        be.synchronize().expect("sync");
        let host_s = th.elapsed().as_secs_f64();
        let a = unsafe { *(ts0 as *const u64) };
        let b = unsafe { *(ts1 as *const u64) };
        let ticks = b.wrapping_sub(a) as f64;
        let tick_ns = host_s * 1e9 / ticks;
        let per_kernel_us = med * tick_ns / 1000.0;
        let gbs = bytes / (per_kernel_us * 1e-6) / 1e9;
        println!(
            "[poc] timestamp calibration: {iters} launches = {ticks:.0} ticks in {:.1} ms host -> {:.2} ns/tick ({:.2} MHz)",
            host_s * 1e3, tick_ns, 1000.0 / tick_ns
        );
        println!(
            "[poc] big gemv_bf16 2048x16384 (64 MiB): {:.1} us/kernel (raw delta median {:.0} ticks, runs {:?}) -> {:.1} GB/s",
            per_kernel_us, med, big_ticks.iter().map(|v| v.round()).collect::<Vec<_>>(), gbs
        );
        {
            let small_us = dt as f64 * tick_ns / 1000.0;
            let sb = (n * k * 2 + k * 2 + n * 2) as f64;
            println!(
                "[poc] small gemv (1M weights, 2 MB): {:.2} us -> {:.1} GB/s",
                small_us,
                sb / (small_us * 1e-6) / 1e9
            );
        }
        let _ = be.free(dxb);
        let _ = be.free(dwb);
        let _ = be.free(dyb);
    }

    // ---------------- 4. pinned host H2D bandwidth ----------------
    let bytes: usize = 256 * 1024 * 1024;
    let host_pinned = be.alloc_host_pinned(bytes).expect("alloc pinned");
    let dev_buf = be.alloc_device(bytes).expect("alloc dev buf");
    // touch every page so first-touch faults are not counted in the timed copies
    unsafe {
        let p = host_pinned as *mut u8;
        let mut off = 0usize;
        while off < bytes {
            *p.add(off) = (off >> 12) as u8;
            off += 4096;
        }
    }
    // warmup
    be.copy_h2d(dev_buf, host_pinned as *const u8, bytes).expect("h2d warmup");
    let mut pinned_gbs = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        be.copy_h2d(dev_buf, host_pinned as *const u8, bytes).expect("h2d pinned");
        let s = t.elapsed().as_secs_f64();
        pinned_gbs.push(bytes as f64 / s / 1e9);
    }
    let pinned_bw = median(pinned_gbs.clone());
    let bw_ok = pinned_bw >= 15.0;
    ok &= bw_ok;
    println!(
        "[poc] pinned H2D 256 MiB x3: {:.2} GB/s (runs {:?}) -> {}",
        pinned_bw,
        pinned_gbs.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
        if bw_ok { "PASS (>=15 GB/s)" } else { "FAIL (<15 GB/s)" }
    );

    // try other ze_host_mem_alloc flags: 0 default, 1 cached, 2 uncached, 4 write-combined
    for flags in [0u32, 2, 4] {
        if let Ok(hp) = be.alloc_host_pinned_flags(bytes, flags) {
            unsafe {
                let p = hp as *mut u8;
                let mut off = 0usize;
                while off < bytes {
                    *p.add(off) = (off >> 12) as u8;
                    off += 4096;
                }
            }
            let _ = be.copy_h2d(dev_buf, hp as *const u8, bytes);
            let mut g = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                be.copy_h2d(dev_buf, hp as *const u8, bytes).expect("h2d flags");
                g.push(bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
            }
            println!(
                "[poc] host banner flags={}: {:.2} GB/s (runs {:?})",
                flags,
                median(g.clone()),
                g.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
            );
            let _ = be.free(hp);
        }
    }

    // contrast: pageable host buffer
    let host_pageable = vec![0u8; bytes];
    be.copy_h2d(dev_buf, host_pageable.as_ptr(), bytes).expect("h2d pageable warmup");
    let mut pageable_gbs = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        be.copy_h2d(dev_buf, host_pageable.as_ptr(), bytes).expect("h2d pageable");
        let s = t.elapsed().as_secs_f64();
        pageable_gbs.push(bytes as f64 / s / 1e9);
    }
    println!(
        "[poc] pageable H2D 256 MiB: {:.2} GB/s (runs {:?})",
        median(pageable_gbs.clone()),
        pageable_gbs.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
    );

    // cleanup
    let _ = be.free(dev_x);
    let _ = be.free(dev_w);
    let _ = be.free(dev_y);
    let _ = be.free(ts0);
    let _ = be.free(ts1);
    let _ = be.free(host_pinned);
    let _ = be.free(dev_buf);
    println!("[poc] RESULT: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
