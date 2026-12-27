//! Recorded (regular) L0 command list feasibility bench for P0-1.
//!
//! Measures, for a token-sized batch of `N` tiny kernel launches, the host
//! cost of:
//!   A. immediate command list: append N launches + sync_inner (today's path)
//!   B. one recorded regular list replayed `reps` times (execute + queue sync)
//!   C. re-record a fresh regular list every step, then execute + sync
//! and splits host-append time from the rest. Also checks that a recorded
//! list actually writes device memory (hm_zero over a filled buffer).
//!
//! Usage: record_bench [launches_per_step=400] [reps=15]

use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let n_launch: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let reps: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let be = L0Backend::new().expect("L0 init");
    let buf = be.alloc_device(4096).expect("alloc");

    // ---- correctness: recorded list executes hm_zero over a filled buffer ----
    let mut host = vec![1.0f32; 64];
    be.copy_h2d(buf, host.as_slice().as_ptr() as *const u8, 64 * 4).unwrap();
    let l = be.record_begin(true).expect("record_begin");
    be.launch(
        "hm_zero",
        &[KernelArg::Ptr(buf), KernelArg::U32(64)],
        [1, 1, 1],
    )
    .expect("launch hm_zero into list");
    be.record_end(l).expect("record_end");
    be.execute_list(l).expect("execute_list");
    be.sync_queue().expect("sync_queue");
    be.copy_d2h(host.as_mut_ptr() as *mut u8, buf, 64 * 4).unwrap();
    let zeros = host.iter().all(|&x| x == 0.0);
    println!("[check] recorded-list hm_zero zeroed buffer: {zeros}");
    be.destroy_list(l).expect("destroy_list");
    assert!(zeros, "recorded command list did not run");

    // data for the bench: a few distinct args so recording is realistic
    let one = |_| {
        be.launch(
            "hm_zero",
            &[KernelArg::Ptr(buf), KernelArg::U32(64)],
            [1, 1, 1],
        )
    };
    let args: Vec<u64> = (0..n_launch).map(|i| (i % 7) as u64).collect();
    let _ = args;

    // ---- warmup ----
    for _ in 0..3 {
        for _ in 0..n_launch {
            one(0).unwrap();
        }
        be.sync_inner().unwrap();
    }

    // ---- A: immediate append + sync per step ----
    let mut a_total = Vec::new();
    let mut a_append = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..n_launch {
            one(0).unwrap();
        }
        let t1 = Instant::now();
        be.sync_inner().unwrap();
        let t2 = Instant::now();
        a_append.push(t1.duration_since(t0).as_secs_f64() * 1e6);
        a_total.push(t2.duration_since(t0).as_secs_f64() * 1e6);
    }

    // ---- B: record once, replay repeatedly ----
    let list = be.record_begin(true).expect("record_begin");
    for _ in 0..n_launch {
        one(0).unwrap();
    }
    be.record_end(list).expect("record_end");
    // replay warmup
    for _ in 0..2 {
        be.execute_list(list).unwrap();
        be.sync_queue().unwrap();
    }
    let mut b_total = Vec::new();
    let mut b_submit = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        be.execute_list(list).unwrap();
        let t1 = Instant::now();
        be.sync_queue().unwrap();
        let t2 = Instant::now();
        b_submit.push(t1.duration_since(t0).as_secs_f64() * 1e6);
        b_total.push(t2.duration_since(t0).as_secs_f64() * 1e6);
    }
    be.destroy_list(list).expect("destroy_list");

    // ---- C: re-record a fresh list every step, then execute + sync ----
    let mut c_total = Vec::new();
    let mut c_append = Vec::new();
    let mut c_exec = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let l = be.record_begin(true).expect("record_begin");
        for _ in 0..n_launch {
            one(0).unwrap();
        }
        let t1 = Instant::now();
        be.record_end(l).expect("record_end");
        be.execute_list(l).unwrap();
        let t2 = Instant::now();
        be.sync_queue().unwrap();
        let t3 = Instant::now();
        be.destroy_list(l).expect("destroy_list");
        c_append.push(t1.duration_since(t0).as_secs_f64() * 1e6);
        c_exec.push(t2.duration_since(t1).as_secs_f64() * 1e6);
        c_total.push(t3.duration_since(t0).as_secs_f64() * 1e6);
    }

    // ---- D: pure host append cost of a closed list rebuilt each step ----
    // (record_begin + appends + record_end + destroy, no execution)
    let mut d_append = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let l = be.record_begin(false).expect("record_begin");
        for _ in 0..n_launch {
            one(0).unwrap();
        }
        be.record_end(l).expect("record_end");
        be.destroy_list(l).expect("destroy_list");
        d_append.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let f = |v: &mut Vec<f64>| format!("{:7.1} us", median(v));
    println!("--- {} launches per step, {} reps (medians) ---", n_launch, reps);
    println!("A immediate  append-only : {}", f(&mut a_append));
    println!("A immediate  append+sync : {}", f(&mut a_total));
    println!("B recorded   submit      : {}", f(&mut b_submit));
    println!("B recorded   submit+sync : {}", f(&mut b_total));
    println!("C re-record  append      : {}", f(&mut c_append));
    println!("C re-record  close+submit: {}", f(&mut c_exec));
    println!("C re-record  total       : {}", f(&mut c_total));
    println!("D list build append-only : {}", f(&mut d_append));
    println!(
        "[summary] per-launch host append: immediate {:.2} us, regular list {:.2} us",
        median(&mut a_append) / n_launch as f64,
        median(&mut d_append) / n_launch as f64
    );
    be.free(buf).unwrap();
}
