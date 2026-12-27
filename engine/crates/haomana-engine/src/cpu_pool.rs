//! Dedicated spin-wait worker pool for the memory-bound CPU expert misses.
//!
//! The single-token decode path computes 1–3 non-resident experts per layer on
//! the host while the GPU spins for the partial (`esimd_moe_mega` phase 2).
//! That work went through rayon (`par_chunks_mut`): a fresh dispatch per
//! stage, workers woken from a blocking park, and nm*2*ff rows split into
//! chunks that leave a tail on 6 threads. This pool keeps a few dedicated
//! threads spinning briefly between jobs (`HAOMANA_CPU_POOL_SPIN_US`, default
//! 1500 µs — measured ~0.4–0.6 ms/tok better than 250 µs), dispatches with one generation bump, and lets workers and the
//! calling thread steal 32-row tasks from a shared cursor.
//! `HAOMANA_CPU_POOL=0` keeps the old rayon path.
//!
//! Only the calling thread may invoke `run` (jobs are not nested); results
//! are bit-identical to the rayon path because each output element is
//! computed by exactly one task with the same kernel and arithmetic order.
//! Jobs are kept alive by `Arc` in the slot until the next job replaces them,
//! so a worker that wakes late can only help the latest job and never sees
//! freed data.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

type JobFn = dyn Fn(usize) + Send + Sync;

struct Job {
    n: usize,
    next: AtomicUsize,
    remaining: AtomicUsize,
    finished: AtomicBool,
    f: Arc<JobFn>,
}

struct Slot {
    gen: u64,
    job: Option<Arc<Job>>,
}

struct Pool {
    /// Mirror of `Slot.gen` for lock-free spin checks.
    gen: AtomicU64,
    slot: Mutex<Slot>,
    cvar: Condvar,
    sleepers: AtomicUsize,
    shutdown: AtomicBool,
    spin_us: u64,
    workers: usize,
}

fn worker_loop(p: &'static Pool) {
    let mut seen: u64 = 0;
    loop {
        if p.shutdown.load(Ordering::Relaxed) {
            break;
        }
        if p.gen.load(Ordering::Acquire) != seen {
            let job = {
                let mut s = p.slot.lock().unwrap();
                if s.gen == seen {
                    None
                } else {
                    seen = s.gen;
                    s.job.clone()
                }
            };
            if let Some(job) = job {
                loop {
                    let i = job.next.fetch_add(1, Ordering::Relaxed);
                    if i >= job.n {
                        break;
                    }
                    (job.f)(i);
                    if job.remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                        job.finished.store(true, Ordering::Release);
                    }
                }
            }
            continue;
        }
        // Idle: spin up to `spin_us`, then park on the condvar.
        if p.spin_us != 0 {
            let t0 = Instant::now();
            while p.gen.load(Ordering::Acquire) == seen && !p.shutdown.load(Ordering::Relaxed) {
                if p.spin_us != u64::MAX && t0.elapsed().as_micros() >= p.spin_us as u128 {
                    break;
                }
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
            }
        }
        if p.shutdown.load(Ordering::Relaxed) {
            break;
        }
        if p.gen.load(Ordering::Acquire) != seen {
            continue;
        }
        let mut s = p.slot.lock().unwrap();
        p.sleepers.fetch_add(1, Ordering::SeqCst);
        while p.gen.load(Ordering::Acquire) == seen && !p.shutdown.load(Ordering::Relaxed) {
            let (g2, _) = p.cvar.wait_timeout(s, Duration::from_millis(50)).unwrap();
            s = g2;
        }
        p.sleepers.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(windows)]
fn pin_thread(wid: usize) {
    extern "system" {
        fn SetThreadAffinityMask(h_thread: *mut core::ffi::c_void, mask: usize) -> usize;
    }
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    // Leave logical CPUs 0/1 for the GPU submission and staging threads.
    let span = logical.saturating_sub(2).max(1);
    let cpu = 2 + (wid % span);
    let mask: usize = 1usize << cpu;
    unsafe {
        SetThreadAffinityMask(-2isize as *mut core::ffi::c_void, mask);
    }
}

#[cfg(not(windows))]
fn pin_thread(_wid: usize) {}

fn pool() -> &'static Pool {
    static P: OnceLock<&'static Pool> = OnceLock::new();
    *P.get_or_init(|| {
        let defaults = rayon::current_num_threads().saturating_sub(1);
        let workers = std::env::var("HAOMANA_CPU_POOL_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(defaults)
            .min(32);
        let spin_us = std::env::var("HAOMANA_CPU_POOL_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(1500);
        let p: &'static Pool = Box::leak(Box::new(Pool {
            gen: AtomicU64::new(0),
            slot: Mutex::new(Slot { gen: 0, job: None }),
            cvar: Condvar::new(),
            sleepers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            spin_us,
            workers,
        }));
        let ready = Arc::new((Mutex::new(0usize), Condvar::new()));
        for wid in 0..workers {
            let r = ready.clone();
            std::thread::Builder::new()
                .name(format!("cpu-pool-{wid}"))
                .spawn(move || {
                    {
                        let mut g = r.0.lock().unwrap();
                        *g += 1;
                        if *g == p.workers {
                            r.1.notify_all();
                        }
                    }
                    if std::env::var("HAOMANA_CPU_POOL_PIN").ok().as_deref() == Some("1") {
                        pin_thread(wid);
                    }
                    worker_loop(p);
                })
                .expect("spawn cpu pool worker");
        }
        let mut g = ready.0.lock().unwrap();
        while *g < workers {
            g = ready.1.wait(g).unwrap();
        }
        p
    })
}

/// Whether the dedicated pool is enabled (default on; `HAOMANA_CPU_POOL=0` off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("HAOMANA_CPU_POOL").ok().as_deref(),
            Some("0") | Some("false") | Some("off")
        )
    })
}

/// Run `f(task)` for `task in 0..n_tasks` across the pool and the calling
/// thread, returning when every task has completed. Tasks receive distinct
/// indices and may run in any order, concurrently.
pub fn run<F: Fn(usize) + Send + Sync + 'static>(n_tasks: usize, f: F) {
    if n_tasks == 0 {
        return;
    }
    let p = pool();
    let job = Arc::new(Job {
        n: n_tasks,
        next: AtomicUsize::new(0),
        remaining: AtomicUsize::new(n_tasks),
        finished: AtomicBool::new(false),
        f: Arc::new(f),
    });
    if p.workers == 0 {
        for i in 0..n_tasks {
            (job.f)(i);
        }
        return;
    }
    {
        let mut s = p.slot.lock().unwrap();
        s.gen += 1;
        s.job = Some(job.clone());
        p.gen.store(s.gen, Ordering::Release);
        if p.sleepers.load(Ordering::SeqCst) > 0 {
            p.cvar.notify_all();
        }
    }
    // Calling thread steals tasks too.
    loop {
        let i = job.next.fetch_add(1, Ordering::Relaxed);
        if i >= job.n {
            break;
        }
        (job.f)(i);
        if job.remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
            job.finished.store(true, Ordering::Release);
        }
    }
    // Wait for workers to drain their tasks (spin, then yield so an unlucky
    // preemption cannot hang the caller).
    let mut spins: u64 = 0;
    while !job.finished.load(Ordering::Acquire) {
        if spins < 200_000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
        spins = spins.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pool_runs_all_tasks_with_distinct_indices() {
        if !super::enabled() {
            return;
        }
        for round in 0..20usize {
            let n = 37 + round;
            let outs: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> = std::sync::Arc::new(
                (0..n)
                    .map(|_| std::sync::atomic::AtomicUsize::new(usize::MAX))
                    .collect(),
            );
            let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let outs_c = outs.clone();
            let seen_c = seen.clone();
            super::run(n, move |i| {
                outs_c[i].store(i * 3 + round, std::sync::atomic::Ordering::Relaxed);
                seen_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
            assert_eq!(seen.load(std::sync::atomic::Ordering::Relaxed), n);
            for (i, o) in outs.iter().enumerate() {
                assert_eq!(o.load(std::sync::atomic::Ordering::Relaxed), i * 3 + round);
            }
        }
    }

    /// The pool path uses 32-row chunks where rayon used 64: row results must
    /// be bit-identical (per-row arithmetic order does not depend on chunking).
    #[test]
    fn gemv_chunk32_is_bitwise_equal_to_chunk64() {
        use crate::cpu_gemv;
        let mut s: u64 = 0x1234_5678_9abc_def1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        };
        // IQ4_XS: 8 blocks of 136 B per 2048-wide row.
        let iq_rb = 8 * 136;
        let mut w = vec![0u8; 64 * iq_rb];
        for r in 0..64 {
            for b in 0..8 {
                let o = r * iq_rb + b * 136;
                w[o] = 0x00;
                w[o + 1] = 0x3c; // fp16 d = 1.0
                w[o + 2] = 0x55;
                w[o + 3] = 0x33;
                for k in 4..136 {
                    w[o + k] = next();
                }
            }
        }
        let x: Vec<f32> = (0..2048).map(|i| (((i * 7919) % 101) as f32 - 50.0) / 64.0).collect();
        let q = cpu_gemv::quantize_q8(&x);
        let mut a64 = vec![0f32; 64];
        cpu_gemv::gemv_iq4_xs_q8(&w, 64, &q, &mut a64);
        let mut a32 = vec![0f32; 64];
        cpu_gemv::gemv_iq4_xs_q8(&w[..32 * iq_rb], 32, &q, &mut a32[..32]);
        cpu_gemv::gemv_iq4_xs_q8(&w[32 * iq_rb..], 32, &q, &mut a32[32..]);
        for i in 0..64 {
            assert_eq!(a64[i].to_bits(), a32[i].to_bits(), "iq4_xs row {i}");
        }
        // Q4_K: 2 blocks of 144 B per 512-wide down row.
        let q4_rb = 2 * 144;
        let mut w = vec![0u8; 64 * q4_rb];
        for r in 0..64 {
            for b in 0..2 {
                let o = r * q4_rb + b * 144;
                w[o] = 0x00;
                w[o + 1] = 0x3c; // d
                w[o + 2] = 0x00;
                w[o + 3] = 0x38; // dmin
                for k in 4..144 {
                    w[o + k] = next();
                }
            }
        }
        let q2 = cpu_gemv::quantize_q8(&x[..512]);
        let mut d64 = vec![0f32; 64];
        cpu_gemv::gemv_q4_k_q8(&w, 64, &q2, &mut d64);
        let mut d32 = vec![0f32; 64];
        cpu_gemv::gemv_q4_k_q8(&w[..32 * q4_rb], 32, &q2, &mut d32[..32]);
        cpu_gemv::gemv_q4_k_q8(&w[32 * q4_rb..], 32, &q2, &mut d32[32..]);
        for i in 0..64 {
            assert_eq!(d64[i].to_bits(), d32[i].to_bits(), "q4_k row {i}");
        }
    }
}
