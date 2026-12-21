//! Numerical check + bandwidth bench of the SYCL/ESIMD dense GEMV kernels
//! (Plan B Phase 1, `kernels/src/esimd_gemv.cpp`).
//!
//! Loads real dense tensors from the trunk GGUF, runs the CPU reference and the
//! ESIMD kernels (single-row, multi-token and batch), compares results, then
//! measures effective bandwidth of each kernel against the OpenCL v2 path.

use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

const TARGET_MS: f64 = 120.0;

fn kind_name(ty: u32, _ks: u32) -> &'static str {
    match ty {
        8 => "esimd_q8_k1",
        13 => "esimd_q5k_k1",
        14 => "esimd_q6k_k1",
        30 => "esimd_bf16_k1",
        _ => panic!("no esimd kernel for ty={ty}"),
    }
}

fn mt_name(ty: u32, _ks: u32) -> &'static str {
    match ty {
        8 => "esimd_mt_q8_k1",
        13 => "esimd_mt_q5k_k1",
        14 => "esimd_mt_q6k_k1",
        30 => "esimd_mt_bf16_k1",
        _ => panic!("no esimd mt kernel for ty={ty}"),
    }
}

fn opencl_name(ty: u32) -> &'static str {
    match ty {
        8 => "hm_gemv_q8_0_v2",
        13 => "hm_gemv_q5_k_v2",
        14 => "hm_gemv_q6_k_v2",
        30 => "hm_gemv_bf16_v2",
        _ => panic!("no opencl kernel for ty={ty}"),
    }
}

fn v2_grid(n: usize) -> u32 {
    let n = n as u32;
    n.div_ceil(8).max(1).min(n.div_ceil(32).max(144))
}

fn upload_padded(be: &L0Backend, src: &[u8]) -> (u64, u64) {
    let raw = be.alloc_device(src.len() + 128).expect("alloc w");
    let ptr = raw + 64;
    be.copy_h2d(ptr, src.as_ptr(), src.len()).expect("h2d w");
    (raw, ptr)
}

fn launch_single(
    be: &L0Backend,
    ty: u32,
    ks: u32,
    x: u64,
    w: u64,
    y: u64,
    n: usize,
    k: usize,
    row_bytes: usize,
    flags: u32,
    aux: f32,
) {
    let name = kind_name(ty, ks);
    let rows_per_wg = (32 / ks) as usize;
    let grid = (n.div_ceil(rows_per_wg)).max(1) as u32;
    be.launch_wg(
        name,
        &[
            KernelArg::Ptr(y),
            KernelArg::Ptr(x),
            KernelArg::Ptr(w),
            KernelArg::U64((n as u64) | ((k as u64) << 32)),
            KernelArg::U32(flags | (ks << 8)),
            KernelArg::F32(aux),
        ],
        [grid, 1, 1],
        32,
    )
    .unwrap_or_else(|e| panic!("launch {name}: {e}"));
}

fn launch_opencl_v2(be: &L0Backend, ty: u32, x: u64, w: u64, y: u64, n: usize, k: usize) {
    let name = opencl_name(ty);
    be.launch_wg(
        name,
        &[
            KernelArg::Ptr(y),
            KernelArg::Ptr(x),
            KernelArg::Ptr(w),
            KernelArg::U32(n as u32),
            KernelArg::U32(k as u32),
            KernelArg::U32(0),
        ],
        [v2_grid(n), 1, 1],
        256,
    )
    .unwrap_or_else(|e| panic!("launch {name}: {e}"));
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BatchDesc {
    y: u64,
    x: u64,
    w: u64,
    k: u32,
    n: u32,
    row_bytes: u32,
    ty: u32,
    row_start: u32,
    flags: u32,
    aux: u32,
    y_pos_stride: u32,
    pad: u32,
}

fn opencl_mt_name(ty: u32) -> &'static str {
    match ty {
        8 => "hm_gemv_q8_0_mt",
        13 => "hm_gemv_q5_k_mt",
        30 => "hm_gemv_bf16_mt",
        _ => panic!("no opencl mt kernel for ty={ty}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_mt(
    be: &L0Backend,
    ty: u32,
    ks: u32,
    x: u64,
    w: u64,
    y: u64,
    n: usize,
    k: usize,
    row_bytes: usize,
    flags: u32,
    aux: f32,
    m: usize,
    x_stride: usize,
    y_stride: usize,
) {
    let name = mt_name(ty, ks);
    let rows_per_wg = 32 / ks as usize;
    let grid = n.div_ceil(rows_per_wg).max(1) as u32 * m.div_ceil(4).max(1) as u32;
    be.launch_wg(
        name,
        &[
            KernelArg::Ptr(y),
            KernelArg::Ptr(x),
            KernelArg::Ptr(w),
            KernelArg::U64((n as u64) | ((k as u64) << 32)),
            KernelArg::U32(flags | (ks << 8)),
            KernelArg::F32(aux),
            KernelArg::U32(m as u32),
            KernelArg::U32(x_stride as u32),
            KernelArg::U32(y_stride as u32),
        ],
        [grid, 1, 1],
        32,
    )
    .unwrap_or_else(|e| panic!("launch {name}: {e}"));
}

#[allow(clippy::too_many_arguments)]
fn launch_opencl_mt(
    be: &L0Backend,
    ty: u32,
    x: u64,
    w: u64,
    y: u64,
    n: usize,
    k: usize,
    flags: u32,
    aux: f32,
    m: usize,
    x_stride: usize,
    y_stride: usize,
) {
    let name = opencl_mt_name(ty);
    be.launch_wg(
        name,
        &[
            KernelArg::Ptr(y),
            KernelArg::Ptr(x),
            KernelArg::Ptr(w),
            KernelArg::U32(n as u32),
            KernelArg::U32(k as u32),
            KernelArg::U32(flags),
            KernelArg::F32(aux),
            KernelArg::U32(m as u32),
            KernelArg::U32(x_stride as u32),
            KernelArg::U32(y_stride as u32),
        ],
        [n.div_ceil(16).max(1) as u32, m.div_ceil(8) as u32, 1],
        256,
    )
    .unwrap_or_else(|e| panic!("launch {name}: {e}"));
}

fn launch_batch(
    be: &L0Backend,
    descs: &[BatchDesc],
    pos: u32,
    max_n: usize,
    ys: &[u64],
) {
    let desc_buf = be.alloc_device(descs.len() * 64).expect("alloc descs");
    be.copy_h2d(desc_buf, descs.as_ptr() as *const u8, descs.len() * 64)
        .expect("h2d descs");
    let ks = 4u32;
    let pack: u64 = (descs.len() as u64)
        | ((ks as u64) << 8)
        | ((pos as u64) << 14)
        | ((max_n as u64) << 34);
    let mut args = vec![KernelArg::Ptr(desc_buf), KernelArg::U64(pack)];
    for i in 0..8 {
        let y = ys.get(i).copied().unwrap_or(ys[0]);
        args.push(KernelArg::Ptr(y));
    }
    let rows_per_wg = 32 / ks as usize;
    let grid = max_n.div_ceil(rows_per_wg).max(1) as u32 * descs.len() as u32;
    be.launch_wg("esimd_batch", &args, [grid, 1, 1], 32)
        .expect("launch esimd_batch");
    be.synchronize().expect("sync batch");
    let _ = be.free(desc_buf);
}

fn zero_dev(be: &L0Backend, ptr: u64, bytes: usize) {
    let z = vec![0u8; bytes];
    be.copy_h2d(ptr, z.as_ptr(), bytes).expect("zero dev");
}

fn rand_f32(seed0: u64, n: usize) -> Vec<f32> {
    let mut seed = seed0;
    let mut x = vec![0f32; n];
    for v in x.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
    }
    x
}

fn compare(label: &str, gpu: &[f32], cpu: &[f32]) -> bool {
    let mut max_abs = 0f32;
    let mut err_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..cpu.len() {
        let d = (gpu[i] - cpu[i]).abs();
        max_abs = max_abs.max(d);
        err_sq += (d as f64) * (d as f64);
        ref_sq += (cpu[i] as f64) * (cpu[i] as f64);
    }
    let rel = (err_sq / ref_sq.max(1e-30)).sqrt();
    let ok = rel < 1e-4 && max_abs < 5e-2;
    println!(
        "[esimd_check] {label:38} max_abs={max_abs:.3e} rel_l2={rel:.3e} -> {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok {
        let mut shown = 0;
        for i in 0..cpu.len() {
            if (gpu[i] - cpu[i]).abs() > 1e-3 && shown < 8 {
                println!("[esimd_check]   row {i}: gpu={} cpu={}", gpu[i], cpu[i]);
                shown += 1;
            }
        }
    }
    ok
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bench = args.iter().any(|a| a == "--bench");
    let path = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| {
            std::env::var("HAOMANA_MODEL")
                .unwrap_or_else(|_| "models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".to_string())
        });
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    println!("[esimd_check] device {:?}", be.device_info().map(|i| i.name).ok());

    // (tensor, rows subset, label)
    let cases: Vec<(&str, Option<(usize, usize)>, &str)> = vec![
        ("blk.3.attn_q.weight", None, "Q8_0 K2048 N8192"),
        ("blk.0.ssm_out.weight", None, "Q8_0 K4096 N2048"),
        ("blk.0.hc_attn_down.weight", None, "Q8_0 K8192 N256"),
        ("blk.3.attn_k.weight", None, "Q8_0 K2048 N512"),
        ("blk.0.attn_qkv.weight", None, "Q5_K K2048 N8192"),
        ("blk.0.attn_gate.weight", None, "Q5_K K2048 N4096"),
        ("blk.0.hc_attn_up.weight", None, "Q6_K K256 N8192"),
        ("blk.3.indexer.q_proj.weight", None, "BF16 K2048 N512"),
        ("blk.3.indexer.k_proj.weight", None, "BF16 K2048 N128"),
        ("output.weight", Some((0, 512)), "Q6_K K2048 N512"),
    ];

    let mut all_ok = true;
    for (name, rows, label) in &cases {
        let full = Weight::new(&g, name).expect("weight");
        let w = match rows {
            Some((s, c)) => full.rows(*s, *c),
            None => full,
        };
        let k = w.ne0;
        let n = w.nrows;
        let cpu = w.gemv_vec(&rand_f32(0x1234_5678_9abc_def0, k)).expect("cpu gemv");
        let x = rand_f32(0x1234_5678_9abc_def0, k);

        let (raw, dev_w) = upload_padded(&be, w.rows_bytes(0, n));
        let dev_x = be.alloc_device(k * 4).expect("alloc x");
        let dev_y = be.alloc_device(n * 4).expect("alloc y");
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).expect("h2d x");

        for ks in [1u32, 4u32] {
            // ks=4 for K=256: units = 8, per = 2 fine; check constraints
            let nb = k / 32;
            if ks > 1 && nb < ks as usize {
                continue;
            }
            zero_dev(&be, dev_y, n * 4);
            launch_single(&be, w.ty, ks, dev_x, dev_w, dev_y, n, k, w.row_bytes, 0, 0.0);
            be.synchronize().expect("sync");
            let mut gpu = vec![0f32; n];
            be.copy_d2h(gpu.as_mut_ptr() as *mut u8, dev_y, n * 4).expect("d2h y");
            let lab = format!("{label} ks={ks}");
            all_ok &= compare(&lab, &gpu, &cpu);
        }

        // flags=1 (bf16 round) and flags=2 (silu*aux)
        for (flags, aux) in [(1u32, 0.0f32), (2u32, 0.25f32)] {
            launch_single(&be, w.ty, 1, dev_x, dev_w, dev_y, n, k, w.row_bytes, flags, aux);
            be.synchronize().expect("sync");
            let mut gpu = vec![0f32; n];
            be.copy_d2h(gpu.as_mut_ptr() as *mut u8, dev_y, n * 4).expect("d2h y");
            let mut refv = cpu.clone();
            for v in refv.iter_mut() {
                if flags & 2 != 0 {
                    let t = *v * aux;
                    *v = haomana_engine::weight::round_bf16(t / (1.0 + (-t).exp()));
                }
                if flags & 1 != 0 {
                    *v = haomana_engine::weight::round_bf16(*v);
                }
            }
            let lab = format!("{label} flags={flags}");
            all_ok &= compare(&lab, &gpu, &refv);
        }
        let _ = be.free(raw);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);
    }

    // multi-token check (M=3) and batch check (2 descriptors mixed types)
    {
        let wa = Weight::new(&g, "blk.3.attn_k.weight").expect("attn_k"); // Q8_0 2048->512
        let wb = Weight::new(&g, "blk.3.indexer.q_proj.weight").expect("iq"); // BF16 2048->512
        let k = wa.ne0;
        let n = wa.nrows;
        let m = 3;
        let stride = 2304usize; // padded stride (not equal K)
        let xs = rand_f32(0x5555, stride * m);
        let mut cpu_all = vec![0f32; n * m];
        for t in 0..m {
            let xt = &xs[t * stride..t * stride + k];
            let cpu = wa.gemv_vec(xt).expect("cpu");
            cpu_all[t * n..(t + 1) * n].copy_from_slice(&cpu);
        }
        let (raw, dev_w) = upload_padded(&be, wa.rows_bytes(0, n));
        let dev_x = be.alloc_device(stride * m * 4).expect("alloc x");
        let dev_y = be.alloc_device(n * m * 4).expect("alloc y");
        be.copy_h2d(dev_x, xs.as_ptr() as *const u8, stride * m * 4).expect("h2d");
        zero_dev(&be, dev_y, n * m * 4);
        let grid = ((n + 31) / 32).max(1) as u32 * ((m + 3) / 4) as u32;
        be.launch_wg(
            mt_name(wa.ty, 1),
            &[
                KernelArg::Ptr(dev_y),
                KernelArg::Ptr(dev_x),
                KernelArg::Ptr(dev_w),
                KernelArg::U64((n as u64) | ((k as u64) << 32)),
                KernelArg::U32(0 | (1u32 << 8)),
                KernelArg::F32(0.0),
                KernelArg::U32(m as u32),
                KernelArg::U32(stride as u32),
                KernelArg::U32(n as u32),
            ],
            [grid, 1, 1],
            32,
        )
        .expect("launch mt");
        be.synchronize().expect("sync");
        let mut gpu = vec![0f32; n * m];
        be.copy_d2h(gpu.as_mut_ptr() as *mut u8, dev_y, n * m * 4).expect("d2h");
        all_ok &= compare("mt Q8_0 M=3 stride=2304", &gpu, &cpu_all);
        let _ = be.free(raw);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);

        // batch: desc0 Q8_0 attn_k, desc1 BF16 indexer q_proj (N=512 K=2048)
        let x2 = rand_f32(0x7777, k);
        let cpu_b = wb.gemv_vec(&x2).expect("cpu b");
        let cpu_a = wa.gemv_vec(&x2).expect("cpu a");
        let (rawa, dev_wa) = upload_padded(&be, wa.rows_bytes(0, n));
        let (rawb, dev_wb) = upload_padded(&be, wb.rows_bytes(0, n));
        let dev_x2 = be.alloc_device(k * 4).expect("x2");
        let dev_ya = be.alloc_device(n * 4).expect("ya");
        let dev_yb = be.alloc_device(n * 4).expect("yb");
        be.copy_h2d(dev_x2, x2.as_ptr() as *const u8, k * 4).expect("h2d x2");
        let descs = [
            BatchDesc {
                y: dev_ya,
                x: dev_x2,
                w: dev_wa,
                k: k as u32,
                n: n as u32,
                row_bytes: wa.row_bytes as u32,
                ty: wa.ty,
                row_start: 0,
                flags: 0,
                aux: 0,
                y_pos_stride: 0,
                pad: 0,
            },
            BatchDesc {
                y: dev_yb,
                x: dev_x2,
                w: dev_wb,
                k: k as u32,
                n: n as u32,
                row_bytes: wb.row_bytes as u32,
                ty: wb.ty,
                row_start: 0,
                flags: 1,
                aux: 0,
                y_pos_stride: 0,
                pad: 0,
            },
        ];
        launch_batch(&be, &descs, 0, n, &[dev_ya, dev_yb]);
        let mut gpu_a = vec![0f32; n];
        let mut gpu_b = vec![0f32; n];
        be.copy_d2h(gpu_a.as_mut_ptr() as *mut u8, dev_ya, n * 4).expect("d2h");
        be.copy_d2h(gpu_b.as_mut_ptr() as *mut u8, dev_yb, n * 4).expect("d2h");
        all_ok &= compare("batch Q8_0 desc0 (flags 0)", &gpu_a, &cpu_a);
        let cpu_b_r: Vec<f32> = cpu_b.iter().map(|v| haomana_engine::weight::round_bf16(*v)).collect();
        all_ok &= compare("batch BF16 desc1 (flags 1)", &gpu_b, &cpu_b_r);
        let _ = be.free(rawa);
        let _ = be.free(rawb);
        let _ = be.free(dev_x2);
        let _ = be.free(dev_ya);
        let _ = be.free(dev_yb);
    }

    // GrUpMix check (K=256, hc=4, n=2048): hc_attn_up (Q6_K) + output_hc_up (Q8_0)
    {
        let n = 2048usize;
        let hc = 4usize;
        for (name, _) in [("blk.0.hc_attn_up.weight", 14u32), ("output_hc_up.weight", 8u32)] {
            let w = Weight::new(&g, name).expect("up weight");
            assert_eq!(w.ne0, 256, "up weight K");
            assert_eq!(w.nrows, n * hc, "up weight rows");
            let lo = rand_f32(0x2468, 256);
            let xn = rand_f32(0x1357, n * hc);
            let gates = w.gemv_vec(&lo).expect("cpu gates");
            let mut cpu = vec![0f32; n];
            for d in 0..n {
                let mut m = 0f32;
                for c in 0..hc {
                    let gv = gates[c * n + d];
                    let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                    m += xn[c * n + d] * sig;
                }
                cpu[d] = haomana_engine::weight::round_bf16(m / hc as f32);
            }
            let (raw, dev_w) = upload_padded(&be, w.rows_bytes(0, w.nrows));
            let dev_lo = be.alloc_device(256 * 4).expect("lo");
            let dev_xn = be.alloc_device(n * hc * 4).expect("xn");
            let dev_mixed = be.alloc_device(n * 4).expect("mixed");
            be.copy_h2d(dev_lo, lo.as_ptr() as *const u8, 256 * 4).expect("h2d lo");
            be.copy_h2d(dev_xn, xn.as_ptr() as *const u8, n * hc * 4).expect("h2d xn");
            zero_dev(&be, dev_mixed, n * 4);
            let grid = 8u32 * (n.div_ceil(64) as u32);
            be.launch_wg(
                "esimd_gr_up_mix",
                &[
                    KernelArg::Ptr(dev_mixed),
                    KernelArg::Ptr(dev_lo),
                    KernelArg::Ptr(dev_w),
                    KernelArg::Ptr(dev_xn),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::U32(w.ty),
                    KernelArg::U32(1),
                    KernelArg::U32(0),
                    KernelArg::U32(0),
                ],
                [grid, 1, 1],
                32,
            )
            .expect("launch gr_up_mix");
            be.synchronize().expect("sync");
            let mut gpu = vec![0f32; n];
            be.copy_d2h(gpu.as_mut_ptr() as *mut u8, dev_mixed, n * 4).expect("d2h");
            all_ok &= compare(&format!("upmix {name}"), &gpu, &cpu);
            let _ = be.free(raw);
            let _ = be.free(dev_lo);
            let _ = be.free(dev_xn);
            let _ = be.free(dev_mixed);
        }
    }

    println!(
        "[esimd_check] NUMERIC RESULT: {}",
        if all_ok { "PASS" } else { "FAIL" }
    );

    if bench {
        let shapes: Vec<(&str, Option<(usize, usize)>)> = vec![
            ("blk.3.attn_q.weight", None),
            ("blk.0.ssm_out.weight", None),
            ("blk.0.hc_attn_down.weight", None),
            ("blk.3.attn_k.weight", None),
            ("blk.0.attn_qkv.weight", None),
            ("blk.0.attn_gate.weight", None),
            ("blk.0.hc_attn_up.weight", None),
            ("blk.3.indexer.q_proj.weight", None),
            ("blk.3.indexer.k_proj.weight", None),
            ("blk.1.ple_key.weight", None),
            ("blk.0.ffn_gate_shexp.weight", None),
            ("blk.0.ffn_down_shexp.weight", None),
            ("output.weight", Some((0, 8192))),
        ];
        for (name, rows) in &shapes {
            let full = Weight::new(&g, name).expect("weight");
            let w = match rows {
                Some((s, c)) => full.rows(*s, *c),
                None => full,
            };
            let k = w.ne0;
            let n = w.nrows;
            let bytes = (w.row_bytes * n) as f64;
            let (raw, dev_w) = upload_padded(&be, w.rows_bytes(0, n));
            let dev_x = be.alloc_device(k * 4).expect("x");
            let dev_y = be.alloc_device(n * 4).expect("y");
            be.copy_h2d(dev_x, rand_f32(1, k).as_ptr() as *const u8, k * 4).expect("h2d");


            // measure: run batches of 50 kernels between syncs
            let mut bench_one = |label: &str, f: &dyn Fn()| -> f64 {
                for _ in 0..5 {
                    f();
                }
                be.synchronize().expect("sync");
                let batch = 50usize;
                let mut iters = 0usize;
                let mut total = 0f64;
                while total * 1e3 < TARGET_MS {
                    let t = Instant::now();
                    for _ in 0..batch {
                        f();
                    }
                    be.synchronize().expect("sync");
                    total += t.elapsed().as_secs_f64();
                    iters += batch;
                }
                let ms = total * 1e3 / iters as f64;
                let gbs = bytes / (ms * 1e-3) / 1e9;
                println!(
                    "[esimd_bench] {:14} ty={:2} n={:6} k={:5} {:9.4} ms  {:6.1} GB/s",
                    label, w.ty, n, k, ms, gbs
                );
                ms
            };

            bench_one("esimd_k1", &|| {
                launch_single(&be, w.ty, 1, dev_x, dev_w, dev_y, n, k, w.row_bytes, 0, 0.0)
            });
            let nb = k / 32;
            for ks in [4u32, 8, 16, 32] {
                if nb / ks as usize >= 1 && n.div_ceil(32 / ks as usize) >= 4 {
                    bench_one(&format!("esimd_k{ks}"), &|| {
                        launch_single(&be, w.ty, ks, dev_x, dev_w, dev_y, n, k, w.row_bytes, 0, 0.0)
                    });
                }
            }
            if n >= 8 {
                bench_one("opencl_v2", &|| launch_opencl_v2(&be, w.ty, dev_x, dev_w, dev_y, n, k));
            }
            let _ = be.free(raw);
            let _ = be.free(dev_x);
            let _ = be.free(dev_y);
        }
    }

    if args.iter().any(|a| a == "--bench-cold") {
        // Cold-L2 bandwidth: rotate over 16 layers' worth of the same tensor
        // (total well beyond L2) so every launch reads DRAM, mirroring the
        // per-layer weight stream of real decode.
        let cases: Vec<(&str, &str)> = vec![
            ("q8_ssm_out", "ssm_out.weight"),
            ("q8_attn_q", "attn_q.weight"),
            ("q5k_qkv", "attn_qkv.weight"),
            ("q5k_gate", "attn_gate.weight"),
            ("bf16_ple_key", "ple_key.weight"),
        ];
        for (label, suffix) in &cases {
            let mut ws = Vec::new();
            let mut raws = Vec::new();
            let mut k = 0usize;
            let mut n = 0usize;
            let mut ty = 0u32;
            let mut row_bytes = 0usize;
            let mut total_bytes = 0f64;
            let layers: Vec<usize> = if *suffix == "ple_key.weight" {
                vec![1]
            } else {
                (0..16).collect()
            };
            for l in &layers {
                if *suffix == "ple_key.weight" && *l != 1 {
                    continue;
                }
                let name = if *suffix == "ple_key.weight" {
                    "blk.1.ple_key.weight".to_string()
                } else {
                    format!("blk.{l}.{suffix}")
                };
                let w = match Weight::new(&g, &name) {
                    Ok(w) => w,
                    Err(_) => continue,
                };
                k = w.ne0;
                n = w.nrows;
                ty = w.ty;
                row_bytes = w.row_bytes;
                let (raw, ptr) = upload_padded(&be, w.rows_bytes(0, n));
                total_bytes += (w.row_bytes * n) as f64;
                raws.push(raw);
                ws.push(ptr);
            }
            if ws.len() < 2 {
                continue;
            }
            let dev_x = be.alloc_device(k * 4).expect("x");
            let dev_y = be.alloc_device(n * 4).expect("y");
            be.copy_h2d(dev_x, rand_f32(5, k).as_ptr() as *const u8, k * 4).expect("h2d");
            let time_it = |label: &str, f: &dyn Fn(usize)| -> f64 {
                for i in 0..ws.len() { f(i); }
                be.synchronize().expect("sync");
                let it = 30usize;
                let t = Instant::now();
                for _ in 0..it {
                    for i in 0..ws.len() { f(i); }
                }
                be.synchronize().expect("sync");
                let ms = t.elapsed().as_secs_f64() * 1e3 / it as f64;
                let gbs = total_bytes / (ms * 1e-3) / 1e9;
                println!("[esimd_bench] cold {:14} ty={:2} n={:6} k={:5} x{} {:7.3} ms {:6.1} GB/s",
                    label, ty, n, k, ws.len(), ms, gbs);
                ms
            };
            time_it(&format!("{label}_esimd"), &|i| {
                launch_single(&be, ty, 1, dev_x, ws[i], dev_y, n, k, row_bytes, 0, 0.0)
            });
            time_it(&format!("{label}_opencl"), &|i| {
                launch_opencl_v2(&be, ty, dev_x, ws[i], dev_y, n, k)
            });
            let _ = be.free(dev_x);
            let _ = be.free(dev_y);
            for r in raws { let _ = be.free(r); }
        }
    }

    if args.iter().any(|a| a == "--bench-batch-typed") {
        let mk = |names: &[(&str, u32, f32)]| -> (Vec<u64>, Vec<BatchDesc>) {
            let mut raws = Vec::new();
            let mut descs = Vec::new();
            for (nm, flags, aux) in names {
                let w = Weight::new(&g, nm).expect("weight");
                let (raw, ptr) = upload_padded(&be, w.rows_bytes(0, w.nrows));
                raws.push(raw);
                descs.push(BatchDesc {
                    y: 0,
                    x: 0,
                    w: ptr,
                    k: w.ne0 as u32,
                    n: w.nrows as u32,
                    row_bytes: w.row_bytes as u32,
                    ty: w.ty,
                    row_start: 0,
                    flags: *flags,
                    aux: aux.to_bits(),
                    y_pos_stride: 0,
                    pad: 0,
                });
            }
            (raws, descs)
        };
        let typed_name = |ty: u32| -> Option<&'static str> {
            match ty {
                8 => Some("esimd_batch_q8"),
                13 => Some("esimd_batch_q5k"),
                14 => Some("esimd_batch_q6k"),
                30 => Some("esimd_batch_bf16"),
                _ => None,
            }
        };
        let cases: Vec<(&str, Vec<(&str, u32, f32)>, usize)> = vec![
            ("gr_attn", vec![("blk.0.hc_attn_down.weight", 2, 0.25), ("blk.0.hc_attn_inject.weight", 1, 0.0)], 256),
            ("gdn", vec![("blk.0.attn_qkv.weight", 0, 0.0), ("blk.0.attn_gate.weight", 0, 0.0), ("blk.0.ssm_alpha.weight", 0, 0.0), ("blk.0.ssm_beta.weight", 0, 0.0)], 8192),
            ("qsa", vec![("blk.3.attn_q.weight", 0, 0.0), ("blk.3.attn_k.weight", 0, 0.0), ("blk.3.attn_v.weight", 0, 0.0), ("blk.3.indexer.q_proj.weight", 0, 0.0), ("blk.3.indexer.k_proj.weight", 0, 0.0)], 8192),
            ("ple", vec![("blk.1.ple_key.weight", 0, 0.0), ("blk.1.ple_value.weight", 0, 0.0)], 8192),
            ("moe1", vec![("blk.0.ffn_gate_inp.weight", 0, 0.0), ("blk.0.ffn_gate_shexp.weight", 0, 0.0), ("blk.0.ffn_up_shexp.weight", 0, 0.0)], 512),
        ];
        for (label, names, max_n) in &cases {
            let (raws, mut descs) = mk(names);
            let max_k = descs.iter().map(|d| d.k).max().unwrap() as usize;
            let dev_x = be.alloc_device(max_k * 4).expect("x");
            be.copy_h2d(dev_x, rand_f32(3, max_k).as_ptr() as *const u8, max_k * 4).expect("h2d");
            let mut ys = Vec::new();
            for d in descs.iter_mut() {
                let y = be.alloc_device(d.n as usize * 4).expect("y");
                ys.push(y);
                d.x = dev_x;
                d.y = y;
            }
            let desc_buf = be.alloc_device(descs.len() * 64).expect("descs");
            be.copy_h2d(desc_buf, descs.as_ptr() as *const u8, descs.len() * 64).expect("h2d descs");
            // build contiguous runs of equal ty
            let mut runs: Vec<(u32, usize, usize, usize)> = Vec::new(); // ty, start, count, max_n_run
            let mut i = 0usize;
            while i < descs.len() {
                let ty = descs[i].ty;
                let mut j = i;
                let mut mn = 0usize;
                while j < descs.len() && descs[j].ty == ty && typed_name(ty).is_some() {
                    mn = mn.max(descs[j].n as usize);
                    j += 1;
                }
                if typed_name(ty).is_none() {
                    while j < descs.len() && descs[j].ty == ty { j += 1; }
                }
                runs.push((ty, i, j - i, mn));
                i = j;
            }
            let time_it = |label: &str, f: &dyn Fn()| -> f64 {
                for _ in 0..5 { f(); }
                be.synchronize().expect("sync");
                let t = Instant::now();
                let it = 200;
                for _ in 0..it { f(); }
                be.synchronize().expect("sync");
                let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                println!("[esimd_bench] batch-typed {:10} {:8.2} us", label, us);
                us
            };
            let launch_typed = || {
                for &(ty, start, cnt, _mn) in &runs {
                    let total_n: usize = (start..start + cnt).map(|k| descs[k].n as usize).sum();
                    let pack: u64 = (cnt as u64) | (1u64 << 8) | ((total_n as u64) << 34);
                    let grid = total_n.div_ceil(32).max(1) as u32;
                    let mut a = vec![
                        KernelArg::Ptr(desc_buf + (start * 64) as u64),
                        KernelArg::U64(pack),
                    ];
                    for k in 0..8 {
                        let y = ys.get(start + k.min(cnt - 1)).copied().unwrap_or(ys[0]);
                        a.push(KernelArg::Ptr(y));
                    }
                    if let Some(nm) = typed_name(ty) {
                        be.launch_wg(nm, &a, [grid, 1, 1], 32).expect("launch typed");
                    }
                }
            };
            let mut cl_args: Vec<KernelArg> = vec![
                KernelArg::Ptr(desc_buf),
                KernelArg::U32(descs.len() as u32),
                KernelArg::U32(0),
            ];
            for i in 0..8 {
                let y = ys.get(i).copied().unwrap_or(ys[0]);
                cl_args.push(KernelArg::Ptr(y));
            }
            time_it(&format!("{label}_typed"), &launch_typed);
            time_it(&format!("{label}_opencl"), &|| {
                be.launch_wg("hm_gemv_batch", &cl_args, [v2_grid(*max_n), descs.len() as u32, 1], 256).expect("launch cl");
            });
            for y in &ys { let _ = be.free(*y); }
            let _ = be.free(dev_x);
            let _ = be.free(desc_buf);
            for r in raws { let _ = be.free(r); }
        }
    }

    if args.iter().any(|a| a == "--bench-upmix") {
        let n = 2048usize;
        let hc = 4usize;
        let lo = rand_f32(0x2468, 256);
        let xn = rand_f32(0x1357, n * hc);
        for (name, lab) in [("blk.0.hc_attn_up.weight", "q6k"), ("output_hc_up.weight", "q8")] {
            let w = Weight::new(&g, name).expect("up weight");
            let (raw, dev_w) = upload_padded(&be, w.rows_bytes(0, w.nrows));
            let dev_lo = be.alloc_device(256 * 4).expect("lo");
            let dev_xn = be.alloc_device(n * hc * 4).expect("xn");
            let dev_mixed = be.alloc_device(n * 4).expect("mixed");
            be.copy_h2d(dev_lo, lo.as_ptr() as *const u8, 256 * 4).expect("h2d lo");
            be.copy_h2d(dev_xn, xn.as_ptr() as *const u8, n * hc * 4).expect("h2d xn");
            let bytes = (w.row_bytes * w.nrows) as f64;
            let grid = 8u32 * (n.div_ceil(64) as u32);
            let esimd_args = vec![
                KernelArg::Ptr(dev_mixed),
                KernelArg::Ptr(dev_lo),
                KernelArg::Ptr(dev_w),
                KernelArg::Ptr(dev_xn),
                KernelArg::U32(n as u32),
                KernelArg::U32(hc as u32),
                KernelArg::U32(w.ty),
                KernelArg::U32(1),
                KernelArg::U32(0),
                KernelArg::U32(0),
            ];
            let cl_args = vec![
                KernelArg::Ptr(dev_mixed),
                KernelArg::Ptr(dev_lo),
                KernelArg::Ptr(dev_w),
                KernelArg::Ptr(dev_xn),
                KernelArg::U32(n as u32),
                KernelArg::U32(256u32),
                KernelArg::U32(hc as u32),
                KernelArg::U32(w.ty),
                KernelArg::U32(w.row_bytes as u32),
            ];
            let time_it = |label: &str, f: &dyn Fn()| -> f64 {
                for _ in 0..5 { f(); }
                be.synchronize().expect("sync");
                let t = Instant::now();
                let it = 300;
                for _ in 0..it { f(); }
                be.synchronize().expect("sync");
                let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                let gbs = bytes / (us * 1e-6) / 1e9;
                println!("[esimd_bench] upmix {:10} {:8} {:8.2} us {:6.1} GB/s", label, lab, us, gbs);
                us
            };
            time_it("esimd", &|| {
                be.launch_wg("esimd_gr_up_mix", &esimd_args, [grid, 1, 1], 32).expect("launch upmix");
            });
            time_it("opencl", &|| {
                be.launch_wg("hm_gr_up_mix", &cl_args, [n.div_ceil(8) as u32, 1, 1], 256).expect("launch hm_gr_up_mix");
            });
            // bitwise compare esimd vs opencl outputs over 8 input seeds
            for seed in 0..8u64 {
                let lo2 = rand_f32(0x2468 + seed * 977, 256);
                let xn2 = rand_f32(0x1357 + seed * 131, n * hc);
                be.copy_h2d(dev_lo, lo2.as_ptr() as *const u8, 256 * 4).expect("h2d lo");
                be.copy_h2d(dev_xn, xn2.as_ptr() as *const u8, n * hc * 4).expect("h2d xn");
                let y_e = be.alloc_device(n * 4).expect("ye");
                let y_c = be.alloc_device(n * 4).expect("yc");
                let mut ae = esimd_args.clone();
                ae[0] = KernelArg::Ptr(y_e);
                let mut ac = cl_args.clone();
                ac[0] = KernelArg::Ptr(y_c);
                be.launch_wg("esimd_gr_up_mix", &ae, [grid, 1, 1], 32).expect("e");
                be.launch_wg("hm_gr_up_mix", &ac, [n.div_ceil(8) as u32, 1, 1], 256).expect("c");
                be.synchronize().expect("sync");
                let mut ve = vec![0f32; n];
                let mut vc = vec![0f32; n];
                be.copy_d2h(ve.as_mut_ptr() as *mut u8, y_e, n * 4).expect("d2h");
                be.copy_d2h(vc.as_mut_ptr() as *mut u8, y_c, n * 4).expect("d2h");
                let ndiff = (0..n).filter(|&i| ve[i].to_bits() != vc[i].to_bits()).count();
                let maxd = (0..n).map(|i| (ve[i] - vc[i]).abs()).fold(0f32, f32::max);
                let maxulp = (0..n).map(|i| ve[i].to_bits().abs_diff(vc[i].to_bits())).max().unwrap_or(0);
                println!("[esimd_bench] upmix_cmp {:10} {:8} seed={} ndiff={} maxdiff={:.3e} maxulp={}", lab, "", seed, ndiff, maxd, maxulp);
                let _ = be.free(y_e);
                let _ = be.free(y_c);
            }
            {
                let y_e = be.alloc_device(n * 4).expect("ye");
                let y_c = be.alloc_device(n * 4).expect("yc");
                let mut ae = esimd_args.clone();
                ae[0] = KernelArg::Ptr(y_e);
                let mut ac = cl_args.clone();
                ac[0] = KernelArg::Ptr(y_c);
                be.launch_wg("esimd_gr_up_mix", &ae, [grid, 1, 1], 32).expect("e");
                be.launch_wg("hm_gr_up_mix", &ac, [n.div_ceil(8) as u32, 1, 1], 256).expect("c");
                be.synchronize().expect("sync");
                let mut ve = vec![0f32; n];
                let mut vc = vec![0f32; n];
                be.copy_d2h(ve.as_mut_ptr() as *mut u8, y_e, n * 4).expect("d2h");
                be.copy_d2h(vc.as_mut_ptr() as *mut u8, y_c, n * 4).expect("d2h");
                let mut ndiff = 0usize;
                let mut maxd = 0f32;
                for i in 0..n {
                    if ve[i].to_bits() != vc[i].to_bits() {
                        ndiff += 1;
                        maxd = maxd.max((ve[i] - vc[i]).abs());
                    }
                }
                println!("[esimd_bench] upmix {:10} {:8} esimd-vs-opencl ndiff={} maxdiff={:.3e}", lab, "", ndiff, maxd);
                let _ = be.free(y_e);
                let _ = be.free(y_c);
            }
            let _ = be.free(raw);
            let _ = be.free(dev_lo);
            let _ = be.free(dev_xn);
            let _ = be.free(dev_mixed);
        }
    }

    if args.iter().any(|a| a == "--bench-batch") {
        // Batches mirroring real decode batches: (label, (tensor, flags, aux), max_n, ks).
        let mk = |names: &[(&str, u32, f32)]| -> (Vec<u64>, Vec<BatchDesc>) {
            let mut raws = Vec::new();
            let mut descs = Vec::new();
            for (nm, flags, aux) in names {
                let w = Weight::new(&g, nm).expect("weight");
                let (raw, ptr) = upload_padded(&be, w.rows_bytes(0, w.nrows));
                raws.push(raw);
                descs.push(BatchDesc {
                    y: 0,
                    x: 0,
                    w: ptr,
                    k: w.ne0 as u32,
                    n: w.nrows as u32,
                    row_bytes: w.row_bytes as u32,
                    ty: w.ty,
                    row_start: 0,
                    flags: *flags,
                    aux: aux.to_bits(),
                    y_pos_stride: 0,
                    pad: 0,
                });
            }
            (raws, descs)
        };
        let cases: Vec<(&str, Vec<(&str, u32, f32)>, usize, u32)> = vec![
            ("qkv_only", vec![("blk.0.attn_qkv.weight", 0, 0.0)], 8192, 1),
            ("qkv_gate", vec![("blk.0.attn_qkv.weight", 0, 0.0), ("blk.0.attn_gate.weight", 0, 0.0)], 8192, 1),
            ("gr_attn", vec![("blk.0.hc_attn_down.weight", 2, 0.25), ("blk.0.hc_attn_inject.weight", 1, 0.0)], 256, 1),
            ("gdn", vec![("blk.0.attn_qkv.weight", 0, 0.0), ("blk.0.attn_gate.weight", 0, 0.0), ("blk.0.ssm_alpha.weight", 0, 0.0), ("blk.0.ssm_beta.weight", 0, 0.0)], 8192, 1),
            ("qsa", vec![("blk.3.attn_q.weight", 0, 0.0), ("blk.3.attn_k.weight", 0, 0.0), ("blk.3.attn_v.weight", 0, 0.0), ("blk.3.indexer.q_proj.weight", 0, 0.0), ("blk.3.indexer.k_proj.weight", 0, 0.0)], 8192, 1),
            ("ple", vec![("blk.1.ple_key.weight", 0, 0.0), ("blk.1.ple_value.weight", 0, 0.0)], 8192, 1),
            ("moe1", vec![("blk.0.ffn_gate_inp.weight", 0, 0.0), ("blk.0.ffn_gate_shexp.weight", 0, 0.0), ("blk.0.ffn_up_shexp.weight", 0, 0.0)], 512, 1),
        ];
        for (label, names, max_n, ks) in &cases {
            let (raws, mut descs) = mk(names);
            let max_k = descs.iter().map(|d| d.k).max().unwrap();
            let dev_x = be.alloc_device(max_k as usize * 4).expect("x");
            be.copy_h2d(dev_x, rand_f32(3, max_k as usize).as_ptr() as *const u8, max_k as usize * 4).expect("h2d");
            let mut ys = Vec::new();
            for d in descs.iter_mut() {
                let y = be.alloc_device(d.n as usize * 4).expect("y");
                ys.push(y);
                d.x = dev_x;
                d.y = y;
            }
            let desc_buf = be.alloc_device(descs.len() * 64).expect("alloc descs");
            be.copy_h2d(desc_buf, descs.as_ptr() as *const u8, descs.len() * 64).expect("h2d descs");
            let build_esimd_args = |ks: u32| -> Vec<KernelArg> {
                let pack: u64 = (descs.len() as u64)
                    | ((ks as u64) << 8)
                    | ((*max_n as u64) << 34);
                let mut a: Vec<KernelArg> = vec![KernelArg::Ptr(desc_buf), KernelArg::U64(pack)];
                for i in 0..8 {
                    let y = ys.get(i).copied().unwrap_or(ys[0]);
                    a.push(KernelArg::Ptr(y));
                }
                a
            };
            let mut cl_args: Vec<KernelArg> = vec![
                KernelArg::Ptr(desc_buf),
                KernelArg::U32(descs.len() as u32),
                KernelArg::U32(0),
            ];
            for i in 0..8 {
                let y = ys.get(i).copied().unwrap_or(ys[0]);
                cl_args.push(KernelArg::Ptr(y));
            }
            let time_it = |label: &str, f: &dyn Fn()| -> f64 {
                for _ in 0..5 { f(); }
                be.synchronize().expect("sync");
                let t = Instant::now();
                let it = 200;
                for _ in 0..it { f(); }
                be.synchronize().expect("sync");
                let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                println!("[esimd_bench] batch {:10} {:8} {:8.2} us", label, format!("ks={ks}"), us);
                us
            };
            for bks in [1u32, 2, 4, 8, 16] {
                if !std::env::var_os("HAOMANA_BENCH_ALL_KS").is_some() && bks != *ks { continue; }
                let rows_per_wg = 32 / bks as usize;
                let grid = max_n.div_ceil(rows_per_wg).max(1) as u32 * descs.len() as u32;
                let esimd_args = build_esimd_args(bks);
                time_it("esimd", &|| {
                    be.launch_wg("esimd_batch", &esimd_args, [grid, 1, 1], 32).expect("launch batch");
                });
            }
            time_it("opencl", &|| {
                be.launch_wg("hm_gemv_batch", &cl_args, [v2_grid(*max_n), descs.len() as u32, 1], 256).expect("launch hm_gemv_batch");
            });
            for y in &ys { let _ = be.free(*y); }
            let _ = be.free(dev_x);
            let _ = be.free(desc_buf);
            for r in raws { let _ = be.free(r); }
        }
    }

    if args.iter().any(|a| a == "--bench-mt") {
        let shapes: Vec<&str> = vec![
            "blk.3.attn_q.weight",
            "blk.0.ssm_out.weight",
            "blk.0.attn_qkv.weight",
            "blk.1.ple_key.weight",
            "blk.1.ple_value.weight",
            "blk.0.ffn_gate_shexp.weight",
        ];
        for name in &shapes {
            let w = Weight::new(&g, name).expect("weight");
            let k = w.ne0;
            let n = w.nrows;
            let bytes = (w.row_bytes * n) as f64;
            let (raw, dev_w) = upload_padded(&be, w.rows_bytes(0, n));
            for m in [1usize, 3, 7] {
                let stride = (k + 255) & !255usize;
                let xs = rand_f32(9, stride * m);
                let dev_x = be.alloc_device(stride * m * 4).expect("x");
                let dev_y = be.alloc_device(n * m * 4).expect("y");
                be.copy_h2d(dev_x, xs.as_ptr() as *const u8, stride * m * 4).expect("h2d");
                let time_it = |label: &str, f: &dyn Fn()| -> f64 {
                    for _ in 0..5 { f(); }
                    be.synchronize().expect("sync");
                    let t = Instant::now();
                    let it = 100;
                    for _ in 0..it { f(); }
                    be.synchronize().expect("sync");
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    let gbs = bytes / (us * 1e-6) / 1e9;
                    println!("[esimd_bench] mt {:7} ty={:2} n={:5} k={:4} m={} {:8.2} us {:6.1} GB/s", label, w.ty, n, k, m, us, gbs);
                    us
                };
                for ks in [1u32, 4] {
                    if w.ty == 14 && ks == 4 { continue; }
                    time_it(&format!("esimd_k{ks}"), &|| {
                        launch_mt(&be, w.ty, ks, dev_x, dev_w, dev_y, n, k, w.row_bytes, 0, 0.0, m, stride, n)
                    });
                }
                if w.ty != 14 {
                    time_it("opencl", &|| {
                        launch_opencl_mt(&be, w.ty, dev_x, dev_w, dev_y, n, k, 0, 0.0, m, stride, n)
                    });
                }
                let _ = be.free(dev_x);
                let _ = be.free(dev_y);
            }
            let _ = be.free(raw);
        }
    }

    if !all_ok {
        std::process::exit(1);
    }
}
