//! Numerical check of the P1.2 `hm_gemv_batch` kernel: one descriptor per
//! weight format (Q8_0, BF16, Q5_K, Q6_K, Q4_K, IQ4_XS), including
//! `y_pos_stride * pos` writes and the flags bit0/bit1 output transforms.

use haomana_engine::weight::{round_bf16, silu, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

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

fn v2_grid(n: usize) -> u32 {
    let n = n as u32;
    n.div_ceil(8).max(1).min(n.div_ceil(32).max(144))
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".to_string());
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    let cases: Vec<(&str, &str, Option<(usize, usize)>, u32, u32, f32, u32)> = vec![
        // label, tensor, rows, flags, y_pos_stride, aux, pos
        ("Q8_0 512x2048", "blk.3.attn_k.weight", None, 0, 2048, 0.0, 3),
        ("Q8_0 8192x2048", "blk.3.attn_q.weight", None, 0, 0, 0.0, 0),
        ("BF16 512x2048", "blk.3.indexer.q_proj.weight", None, 0, 0, 0.0, 0),
        ("Q5_K 512x2048", "blk.0.attn_qkv.weight", Some((0, 512)), 0, 0, 0.0, 0),
        ("Q6_K 8192x256", "blk.0.hc_attn_up.weight", None, 1, 0, 0.0, 0),
        ("Q4_K 512x512", "blk.0.ffn_down_exps.weight", Some((0, 512)), 2, 0, 0.25, 0),
        ("IQ4_XS 512x2048", "blk.0.ffn_gate_exps.weight", Some((0, 512)), 0, 0, 0.0, 0),
    ];
    let only_qsa = std::env::var_os("ONLY_QSA").is_some();
    let mut all_ok = true;
    for (label, name, rows, flags, yps, aux, pos) in if only_qsa { Vec::new() } else { cases } {
        let full = Weight::new(&g, name).expect("weight");
        let w = match rows {
            Some((s, c)) => full.rows(s, c),
            None => full,
        };
        let k = w.ne0;
        let n = w.nrows;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut x = vec![0f32; k];
        for v in x.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 1.0;
        }
        let cpu = w.gemv_vec(&x).expect("cpu");
        let expected: Vec<f32> = cpu
            .iter()
            .map(|&v| {
                let mut r = v;
                if flags & 2 != 0 {
                    r = round_bf16(silu(r * aux));
                }
                if flags & 1 != 0 {
                    r = round_bf16(r);
                }
                r
            })
            .collect();
        let y_bytes = n as u64 * 4 + (yps as u64) * (pos as u64) + 64;
        let dev_w = be.alloc_device(w.row_bytes * n).unwrap();
        let dev_x = be.alloc_device(k * 4).unwrap();
        let dev_y = be.alloc_device(y_bytes as usize).unwrap();
        be.copy_h2d(dev_w, w.rows_bytes(0, n).as_ptr(), w.row_bytes * n).unwrap();
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).unwrap();
        let desc = BatchDesc {
            y: dev_y,
            x: dev_x,
            w: dev_w,
            k: k as u32,
            n: n as u32,
            row_bytes: w.row_bytes as u32,
            ty: w.ty,
            row_start: 0,
            flags,
            aux: aux.to_bits(),
            y_pos_stride: yps,
            pad: 0,
        };
        let dev_d = be.alloc_device(64).unwrap();
        be.copy_h2d(dev_d, &desc as *const BatchDesc as *const u8, 64).unwrap();
        be.launch_wg(
            "hm_gemv_batch",
            &[
                KernelArg::Ptr(dev_d), KernelArg::U32(1), KernelArg::U32(pos),
                KernelArg::Ptr(dev_y), KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0),
                KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0),
            ],
            [v2_grid(n), 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut out = vec![0f32; n];
        be.copy_d2h(out.as_mut_ptr() as *mut u8, dev_y + yps as u64 * pos as u64, n * 4).unwrap();
        let mut max_abs = 0f32;
        let mut err_sq = 0f64;
        let mut ref_sq = 0f64;
        for i in 0..n {
            let d = (out[i] - expected[i]).abs();
            max_abs = max_abs.max(d);
            err_sq += (d as f64) * (d as f64);
            ref_sq += (expected[i] as f64) * (expected[i] as f64);
        }
        let rel = (err_sq / ref_sq.max(1e-30)).sqrt();
        let ok = if flags == 0 {
            rel < 1e-5 && max_abs < 1e-2
        } else if flags & 1 != 0 {
            // bf16-rounded output: must be exactly bf16-representable and close to the reference
            let all_bf16 = out.iter().all(|v| (v.to_bits() & 0xffff) == 0);
            all_bf16 && rel < 1e-4
        } else {
            max_abs == 0.0
        };
        all_ok &= ok;
        println!(
            "[batch] {:16} {:20} n={:5} k={:4} ty={:2} flags={} max_abs={:.3e} rel_l2={:.3e} -> {}",
            label, name, n, k, w.ty, flags, max_abs, rel, if ok { "PASS" } else { "FAIL" }
        );
        let _ = be.free(dev_w);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);
        let _ = be.free(dev_d);
    }
    // multi-descriptor launch: Q8_0 k (N=512, y_pos_stride) + BF16 iq (N=512)
    if !only_qsa {
        let wk = Weight::new(&g, "blk.3.attn_k.weight").unwrap();
        let wi = Weight::new(&g, "blk.3.indexer.q_proj.weight").unwrap();
        let k = wk.ne0;
        let mut x = vec![0f32; k];
        for (i, v) in x.iter_mut().enumerate() { *v = ((i as f32) * 0.011).sin() * 0.4; }
        let ck = wk.gemv_vec(&x).unwrap();
        let ci = wi.gemv_vec(&x).unwrap();
        let dev_x = be.alloc_device(k * 4).unwrap();
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).unwrap();
        let dev_wk = be.alloc_device(wk.row_bytes * wk.nrows).unwrap();
        let dev_wi = be.alloc_device(wi.row_bytes * wi.nrows).unwrap();
        be.copy_h2d(dev_wk, wk.rows_bytes(0, wk.nrows).as_ptr(), wk.row_bytes * wk.nrows).unwrap();
        be.copy_h2d(dev_wi, wi.rows_bytes(0, wi.nrows).as_ptr(), wi.row_bytes * wi.nrows).unwrap();
        let yps = 2048u32;
        let pos = 0u32;
        let dev_yk = be.alloc_device(wk.nrows * 4 + yps as usize * 8 + 64).unwrap();
        let dev_yi = be.alloc_device(wi.nrows * 4).unwrap();
        let d0 = BatchDesc { y: dev_yk, x: dev_x, w: dev_wk, k: k as u32, n: wk.nrows as u32, row_bytes: wk.row_bytes as u32, ty: wk.ty, flags: 0, y_pos_stride: yps, ..Default::default() };
        let d1 = BatchDesc { y: dev_yi, x: dev_x, w: dev_wi, k: k as u32, n: wi.nrows as u32, row_bytes: wi.row_bytes as u32, ty: wi.ty, flags: 0, y_pos_stride: 0, ..Default::default() };
        let descs = [d0, d1];
        let dev_d = be.alloc_device(128).unwrap();
        be.copy_h2d(dev_d, descs.as_ptr() as *const u8, 128).unwrap();
        for gx in [v2_grid(512), 256u32] {
            be.launch_wg("hm_gemv_batch", &[
                KernelArg::Ptr(dev_d), KernelArg::U32(2), KernelArg::U32(pos),
                KernelArg::Ptr(descs[0].y), KernelArg::Ptr(descs[1].y), KernelArg::Ptr(0), KernelArg::Ptr(0),
                KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0),
            ], [gx, 2, 1], 256).unwrap();
            be.synchronize().unwrap();
            let mut ok = vec![0f32; wk.nrows];
            be.copy_d2h(ok.as_mut_ptr() as *mut u8, dev_yk, wk.nrows * 4).unwrap();
            let mut oi = vec![0f32; wi.nrows];
            be.copy_d2h(oi.as_mut_ptr() as *mut u8, dev_yi, wi.nrows * 4).unwrap();
            let err = |a: &[f32], b: &[f32]| -> f32 {
                let mut e = 0f64; let mut r = 0f64;
                for i in 0..a.len() { let d = (a[i] - b[i]) as f64; e += d * d; r += (b[i] as f64).powi(2); }
                (e / r.max(1e-30)).sqrt() as f32
            };
            let e0 = err(&ok, &ck); let e1 = err(&oi, &ci);
            let good = e0 < 1e-5 && e1 < 1e-5;
            all_ok &= good;
            println!("[batch] multi gx={gx} k_rel={e0:.2e} iq_rel={e1:.2e} -> {}", if good { "PASS" } else { "FAIL" });
        }
    }
    // replicate the QSA 5-descriptor batch (q, k, v, iq, ik) with grid [256,5,1]
    {
        let wq = Weight::new(&g, "blk.3.attn_q.weight").unwrap();
        let wk = Weight::new(&g, "blk.3.attn_k.weight").unwrap();
        let wv = Weight::new(&g, "blk.3.attn_v.weight").unwrap();
        let wiq = Weight::new(&g, "blk.3.indexer.q_proj.weight").unwrap();
        let wik = Weight::new(&g, "blk.3.indexer.k_proj.weight").unwrap();
        let k = wq.ne0;
        let mut x = vec![0f32; k];
        for (i, v) in x.iter_mut().enumerate() { *v = ((i as f32) * 0.009).sin() * 0.4; }
        let dev_x = be.alloc_device(k * 4).unwrap();
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).unwrap();
        let mut mk = |w: &Weight| -> (u64, u64) {
            let dp = be.alloc_device(w.row_bytes * w.nrows).unwrap();
            be.copy_h2d(dp, w.rows_bytes(0, w.nrows).as_ptr(), w.row_bytes * w.nrows).unwrap();
            let extra: usize = std::env::var("Y_EXTRA").ok().and_then(|v| v.parse().ok()).unwrap_or(8192 * 2048);
            let yp = be.alloc_device(w.nrows * 4 + extra + 64).unwrap();
            (dp, yp)
        };
        let variant = std::env::var("QSA_VARIANT").unwrap_or_default();
        let (dwq, dyq) = mk(&wq);
        let small_y = if std::env::var_os("Y_SMALL_DESC").is_some() { Some(be.alloc_device(8192 * 4 + 64).unwrap()) } else { None };
        let (dwk, dyk) = if variant == "onlyq" { (0, 0) } else { mk(&wk) };
        let (dwv, dyv) = if variant == "onlyq" { (0, 0) } else { mk(&wv) };
        let (dwiq, dyiq) = if variant == "onlyq" { (0, 0) } else { mk(&wiq) };
        let (dwik, dyik) = if variant == "onlyq" { (0, 0) } else { mk(&wik) };
        let descs = [
            BatchDesc { y: small_y.unwrap_or(dyq), x: dev_x, w: dwq, k: k as u32, n: wq.nrows as u32, row_bytes: wq.row_bytes as u32, ty: wq.ty, y_pos_stride: 0, ..Default::default() },
            BatchDesc { y: dyk, x: dev_x, w: dwk, k: k as u32, n: wk.nrows as u32, row_bytes: wk.row_bytes as u32, ty: wk.ty, y_pos_stride: 2048, ..Default::default() },
            BatchDesc { y: dyv, x: dev_x, w: dwv, k: k as u32, n: wv.nrows as u32, row_bytes: wv.row_bytes as u32, ty: wv.ty, y_pos_stride: 2048, ..Default::default() },
            BatchDesc { y: dyiq, x: dev_x, w: dwiq, k: k as u32, n: wiq.nrows as u32, row_bytes: wiq.row_bytes as u32, ty: wiq.ty, ..Default::default() },
            BatchDesc { y: dyik, x: dev_x, w: dwik, k: k as u32, n: wik.nrows as u32, row_bytes: wik.row_bytes as u32, ty: wik.ty, y_pos_stride: 512, ..Default::default() },
        ];
        let dev_d = be.alloc_device(5 * 64).unwrap();
        be.copy_h2d(dev_d, descs.as_ptr() as *const u8, 5 * 64).unwrap();
        if std::env::var_os("DUMP_DESC").is_some() {
            println!("[batch] ptrs: x={dev_x:#x} wq={dwq:#x} yq={dyq:#x} desc={dev_d:#x}");
        }
        if std::env::var_os("DUMP_DESC").is_some() {
            println!("[batch] ptrs: x={dev_x:#x} wq={dwq:#x} yq={dyq:#x} desc={dev_d:#x}");
            let b = unsafe { std::slice::from_raw_parts(descs.as_ptr() as *const u8, 64) };
            println!("[batch] desc0 bytes: {:02x?}", b);
            println!("[batch] sizeof={}", std::mem::size_of::<BatchDesc>());
        }
        for nd in 1..=5u32 {
            let ys: [u64; 8] = std::array::from_fn(|i| if i < descs.len() { descs[i].y } else { 0 });
            be.launch_wg(
                "hm_gemv_batch",
                &[
                    KernelArg::Ptr(dev_d), KernelArg::U32(nd), KernelArg::U32(0),
                    KernelArg::Ptr(ys[0]), KernelArg::Ptr(ys[1]), KernelArg::Ptr(ys[2]), KernelArg::Ptr(ys[3]),
                    KernelArg::Ptr(ys[4]), KernelArg::Ptr(ys[5]), KernelArg::Ptr(ys[6]), KernelArg::Ptr(ys[7]),
                ],
                [256, nd, 1], 256).unwrap();
            match be.synchronize() {
                Ok(()) => println!("[batch] qsa-like ndesc={nd} -> Ok"),
                Err(e) => { println!("[batch] qsa-like ndesc={nd} -> FAIL {e}"); all_ok = false; break; }
            }
        }
    }
    println!("[batch] RESULT: {}", if all_ok { "PASS" } else { "FAIL" });
    if !all_ok {
        std::process::exit(1);
    }
}
