//! Numerical check for the multi-token prefill kernels (mt vs v2/v1).
use haomana_engine::weight::{round_bf16, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").unwrap();
    let be = L0Backend::new().unwrap();
    // 8 tokens covers the HM_MT_MAXM=8 / HM_MT_TILE=1024 multi-token kernels.
    let m = 8usize;
    for (name, mt_kernel, v2_kernel, flags) in [
        ("blk.0.hc_attn_down.weight", "hm_gemv_q8_0_mt", "hm_gemv_q8_0_v2", 1u32),
        ("blk.0.attn_qkv.weight", "hm_gemv_q5_k_mt", "hm_gemv_q5_k_v2", 0u32),
        ("blk.26.attn_gate.weight", "hm_gemv_q5_k_mt", "hm_gemv_q5_k_v2", 0u32),
        ("blk.26.ssm_alpha.weight", "hm_gemv_q8_0_mt", "hm_gemv_q8_0_v2", 0u32),
        ("blk.26.ssm_out.weight", "hm_gemv_q8_0_mt", "hm_gemv_q8_0_v2", 1u32),
        ("blk.3.attn_q.weight", "hm_gemv_q8_0_mt", "hm_gemv_q8_0_v2", 0u32),
        ("blk.3.attn_k.weight", "hm_gemv_q8_0_mt", "hm_gemv_q8_0_v2", 0u32),
        ("blk.3.indexer.k_proj.weight", "hm_gemv_bf16_mt", "hm_gemv_bf16_v2", 0u32),
        ("blk.3.indexer.q_proj.weight", "hm_gemv_bf16_mt", "hm_gemv_bf16_v2", 0u32),
    ] {
        let w = Weight::new(&g, name).unwrap();
        let (k, n, rb) = (w.ne0, w.nrows, w.row_bytes());
        let wbytes = w.rows_bytes(0, n).to_vec();
        let mut xs = vec![0f32; m * k];
        for i in 0..m * k {
            xs[i] = ((i as f32) * 0.013).sin() * 0.5;
        }
        let dx = be.alloc_device(m * k * 4).unwrap();
        let dw = be.alloc_device(wbytes.len()).unwrap();
        let dy = be.alloc_device(m * n * 4).unwrap();
        let dy2 = be.alloc_device(n * 4).unwrap();
        be.copy_h2d(dx, xs.as_ptr() as *const u8, m * k * 4).unwrap();
        be.copy_h2d(dw, wbytes.as_ptr(), wbytes.len()).unwrap();
        let stride = k; // x stride floats; y stride = n
        let grid = ((n + 15) / 16).max(1) as u32;
        be.launch_wg(
            mt_kernel,
            &[
                KernelArg::Ptr(dy),
                KernelArg::Ptr(dx),
                KernelArg::Ptr(dw),
                KernelArg::U32(n as u32),
                KernelArg::U32(k as u32),
                KernelArg::U32(flags),
                KernelArg::F32(0.0),
                KernelArg::U32(m as u32),
                KernelArg::U32(stride as u32),
                KernelArg::U32(n as u32),
            ],
            [grid, 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; m * n];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dy, m * n * 4).unwrap();
        let mut worst = 0f32;
        for t in 0..m {
            be.launch_wg(
                v2_kernel,
                &[
                    KernelArg::Ptr(dy2),
                    KernelArg::Ptr(dx + (t * k) as u64 * 4),
                    KernelArg::Ptr(dw),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(k as u32),
                    KernelArg::U32(flags),
                ],
                [((n + 7) / 8).max(1) as u32, 1, 1],
                256,
            )
            .unwrap();
            be.synchronize().unwrap();
            let mut exp = vec![0f32; n];
            be.copy_d2h(exp.as_mut_ptr() as *mut u8, dy2, n * 4).unwrap();
            let d = max_abs(&got[t * n..(t + 1) * n], &exp);
            worst = worst.max(d);
        }
        println!("{name:<34} {mt_kernel:<20} K={k} N={n} rb={rb} max_abs={worst:.3e}");

        // Also compare against hm_gemv_batch (used by the single-token decode path).
        #[repr(C)]
        struct Desc {
            y: u64, x: u64, w: u64, k: u32, n: u32, row_bytes: u32, ty: u32,
            row_start: u32, flags: u32, aux: u32, y_pos_stride: u32, pad: u32,
        }
        let d0 = Desc { y: dy2, x: dx, w: dw, k: k as u32, n: n as u32, row_bytes: rb as u32, ty: w.ty, row_start: 0, flags, aux: 0f32.to_bits(), y_pos_stride: 0, pad: 0 };
        let ddesc = be.alloc_device(std::mem::size_of::<Desc>()).unwrap();
        let zero = be.alloc_device(16).unwrap();
        be.copy_h2d(ddesc, &d0 as *const Desc as *const u8, std::mem::size_of::<Desc>()).unwrap();
        be.launch_wg(
            "hm_gemv_batch",
            &[
                KernelArg::Ptr(ddesc), KernelArg::U32(1), KernelArg::U32(0),
                KernelArg::Ptr(dy2), KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero),
                KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero),
            ],
            [((n + 15) / 16).max(1) as u32, 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut single = vec![0f32; n];
        be.copy_d2h(single.as_mut_ptr() as *mut u8, dy2, n * 4).unwrap();
        let wb = max_abs(&got[0..n], &single);
        println!("{name:<34} mt(t=0) vs batch(ty={}) max_abs={wb:.3e}", w.ty);
    }

    // v2 vs batch for PLE BF16 tensors
    for name in ["blk.1.ple_key.weight", "blk.1.ple_value.weight"] {
        let w = Weight::new(&g, name).unwrap();
        let (k, n, rb) = (w.ne0, w.nrows, w.row_bytes());
        let wbytes = w.rows_bytes(0, n).to_vec();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.011).sin()).collect();
        let dx = be.alloc_device(k * 4).unwrap();
        let dw = be.alloc_device(wbytes.len()).unwrap();
        let dy1 = be.alloc_device(n * 4).unwrap();
        let dy2 = be.alloc_device(n * 4).unwrap();
        be.copy_h2d(dx, x.as_ptr() as *const u8, k * 4).unwrap();
        be.copy_h2d(dw, wbytes.as_ptr(), wbytes.len()).unwrap();
        be.launch_wg(
            "hm_gemv_bf16_v2",
            &[KernelArg::Ptr(dy1), KernelArg::Ptr(dx), KernelArg::Ptr(dw), KernelArg::U32(n as u32), KernelArg::U32(k as u32), KernelArg::U32(0)],
            [((n + 7) / 8).min(n.div_ceil(32).max(144)) as u32, 1, 1],
            256,
        ).unwrap();
        #[repr(C)]
        struct Desc2 {
            y: u64, x: u64, w: u64, k: u32, n: u32, row_bytes: u32, ty: u32,
            row_start: u32, flags: u32, aux: u32, y_pos_stride: u32, pad: u32,
        }
        let dsc = Desc2 { y: dy2, x: dx, w: dw, k: k as u32, n: n as u32, row_bytes: rb as u32, ty: w.ty, row_start: 0, flags: 0, aux: 0, y_pos_stride: 0, pad: 0 };
        let ddesc = be.alloc_device(std::mem::size_of::<Desc2>()).unwrap();
        let zero = be.alloc_device(16).unwrap();
        be.copy_h2d(ddesc, &dsc as *const Desc2 as *const u8, std::mem::size_of::<Desc2>()).unwrap();
        let grid = (((n + 7) / 8).min((n.div_ceil(32)).max(144))) as u32;
        be.launch_wg(
            "hm_gemv_batch",
            &[
                KernelArg::Ptr(ddesc), KernelArg::U32(1), KernelArg::U32(0),
                KernelArg::Ptr(dy2), KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero),
                KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero), KernelArg::Ptr(zero),
            ],
            [grid, 1, 1],
            256,
        ).unwrap();
        be.synchronize().unwrap();
        let mut a = vec![0f32; n];
        let mut b = vec![0f32; n];
        be.copy_d2h(a.as_mut_ptr() as *mut u8, dy1, n * 4).unwrap();
        be.copy_d2h(b.as_mut_ptr() as *mut u8, dy2, n * 4).unwrap();
        println!("{name:<30} K={k} N={n} rb={rb} v2-vs-batch max_abs={:.3e} (grid={grid})", max_abs(&a, &b));
    }

    // GR up-mix multi-token vs single (hm_gr_up_mix_mt handles up to 4 tokens)
    let m = 4usize;
    let n = 2048usize;
    let lr = 256usize;
    let hc = 4usize;
    let w_up = Weight::new(&g, "blk.0.hc_attn_up.weight").unwrap();
    let wbytes = w_up.rows_bytes(0, n).to_vec();
    let dw = be.alloc_device(wbytes.len()).unwrap();
    be.copy_h2d(dw, wbytes.as_ptr(), wbytes.len()).unwrap();
    let xstride = hc * n;
    let mut lo = vec![0f32; m * xstride];
    let mut xn = vec![0f32; m * xstride];
    for t in 0..m {
        for i in 0..lr { lo[t * xstride + i] = (((t * lr + i) as f32) * 0.021).sin(); }
        for i in 0..xstride { xn[t * xstride + i] = (((t * xstride + i) as f32) * 0.007).cos(); }
    }
    let dlo = be.alloc_device(m * xstride * 4).unwrap();
    let dxn = be.alloc_device(m * xstride * 4).unwrap();
    let dmix = be.alloc_device(m * n * 4).unwrap();
    let dmix1 = be.alloc_device(n * 4).unwrap();
    be.copy_h2d(dlo, lo.as_ptr() as *const u8, m * xstride * 4).unwrap();
    be.copy_h2d(dxn, xn.as_ptr() as *const u8, m * xstride * 4).unwrap();
    be.launch_wg(
        "hm_gr_up_mix_mt",
        &[
            KernelArg::Ptr(dmix),
            KernelArg::Ptr(dlo),
            KernelArg::Ptr(dw),
            KernelArg::Ptr(dxn),
            KernelArg::U32(n as u32),
            KernelArg::U32(lr as u32),
            KernelArg::U32(hc as u32),
            KernelArg::U32(w_up.ty),
            KernelArg::U32(w_up.row_bytes() as u32),
            KernelArg::U32(m as u32),
            KernelArg::U32(xstride as u32),
            KernelArg::U32(n as u32),
        ],
        [(n / 8) as u32, 1, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();
    let mut got = vec![0f32; m * n];
    be.copy_d2h(got.as_mut_ptr() as *mut u8, dmix, m * n * 4).unwrap();
    let mut worst = 0f32;
    for t in 0..m {
        be.launch_wg(
            "hm_gr_up_mix",
            &[
                KernelArg::Ptr(dmix1),
                KernelArg::Ptr(dlo + (t * xstride) as u64 * 4),
                KernelArg::Ptr(dw),
                KernelArg::Ptr(dxn + (t * xstride) as u64 * 4),
                KernelArg::U32(n as u32),
                KernelArg::U32(lr as u32),
                KernelArg::U32(hc as u32),
                KernelArg::U32(w_up.ty),
                KernelArg::U32(w_up.row_bytes() as u32),
            ],
            [(n / 8) as u32, 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut exp = vec![0f32; n];
        be.copy_d2h(exp.as_mut_ptr() as *mut u8, dmix1, n * 4).unwrap();
        let d = max_abs(&got[t * n..(t + 1) * n], &exp);
        worst = worst.max(d);
    }
    println!("gr_up_mix_mt (Q6_K) K={lr} N={n} max_abs={worst:.3e}");

    // Q6_K multi-token head (mt vs v2), M=2 rows.
    {
        let w = Weight::new(&g, "output.weight").unwrap();
        let (k, n, rb) = (w.ne0, w.nrows, w.row_bytes());
        let m2 = 2usize;
        let wbytes = w.rows_bytes(0, n).to_vec();
        let mut xs = vec![0f32; m2 * k];
        for i in 0..m2 * k {
            xs[i] = ((i as f32) * 0.017).sin() * 0.5;
        }
        let dx = be.alloc_device(m2 * k * 4).unwrap();
        let dw = be.alloc_device(wbytes.len()).unwrap();
        let dy = be.alloc_device(m2 * n * 4).unwrap();
        let dy2 = be.alloc_device(n * 4).unwrap();
        be.copy_h2d(dx, xs.as_ptr() as *const u8, m2 * k * 4).unwrap();
        be.copy_h2d(dw, wbytes.as_ptr(), wbytes.len()).unwrap();
        let grid = ((n + 15) / 16).max(1) as u32;
        be.launch_wg(
            "hm_gemv_q6_k_mt",
            &[
                KernelArg::Ptr(dy),
                KernelArg::Ptr(dx),
                KernelArg::Ptr(dw),
                KernelArg::U32(n as u32),
                KernelArg::U32(k as u32),
                KernelArg::U32(0),
                KernelArg::F32(0.0),
                KernelArg::U32(m2 as u32),
                KernelArg::U32(k as u32),
                KernelArg::U32(n as u32),
            ],
            [grid, 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; m2 * n];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dy, m2 * n * 4).unwrap();
        let mut worst = 0f32;
        for t in 0..m2 {
            be.launch_wg(
                "hm_gemv_q6_k_v2",
                &[
                    KernelArg::Ptr(dy2),
                    KernelArg::Ptr(dx + (t * k) as u64 * 4),
                    KernelArg::Ptr(dw),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(k as u32),
                    KernelArg::U32(0),
                ],
                [(((n + 7) / 8).max(1)).min((n.div_ceil(32)).max(144)) as u32, 1, 1],
                256,
            )
            .unwrap();
            be.synchronize().unwrap();
            let mut exp = vec![0f32; n];
            be.copy_d2h(exp.as_mut_ptr() as *mut u8, dy2, n * 4).unwrap();
            worst = worst.max(max_abs(&got[t * n..(t + 1) * n], &exp));
        }
        println!("output.weight Q6_K mt vs v2 K={k} N={n} rb={rb} max_abs={worst:.3e}");
    }

    // Greedy argmax rows (ties -> smallest index).
    {
        let rows = 3usize;
        let cols = 1024usize;
        let mut logits = vec![0f32; rows * cols];
        for r in 0..rows {
            for i in 0..cols {
                logits[r * cols + i] = -((i as f32) * 0.001);
            }
        }
        logits[0 * cols + 100] = 5.0;
        logits[0 * cols + 700] = 5.0; // tie: 100 must win
        logits[1 * cols + 42] = 7.0;
        logits[2 * cols + 1023] = 9.0;
        let dlog = be.alloc_device(rows * cols * 4).unwrap();
        let dout = be.alloc_device(rows * 4).unwrap();
        be.copy_h2d(dlog, logits.as_ptr() as *const u8, rows * cols * 4).unwrap();
        be.launch(
            "hm_argmax_rows",
            &[
                KernelArg::Ptr(dlog),
                KernelArg::Ptr(dout),
                KernelArg::U32(cols as u32),
                KernelArg::U32(rows as u32),
                KernelArg::U32(cols as u32),
            ],
            [rows as u32, 1, 1],
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0u32; rows];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dout, rows * 4).unwrap();
        println!("argmax_rows got={got:?} expect=[100, 42, 1023]");
    }

    // add_streams: R[c, i] = h[c, i] + e[i]
    {
        let hc_s = 4usize;
        let n_s = 512usize;
        let h: Vec<f32> = (0..hc_s * n_s).map(|i| ((i as f32) * 0.003).sin()).collect();
        let e: Vec<f32> = (0..n_s).map(|i| ((i as f32) * 0.011).cos()).collect();
        let dh = be.alloc_device(hc_s * n_s * 4).unwrap();
        let de = be.alloc_device(n_s * 4).unwrap();
        let dr = be.alloc_device(hc_s * n_s * 4).unwrap();
        be.copy_h2d(dh, h.as_ptr() as *const u8, hc_s * n_s * 4).unwrap();
        be.copy_h2d(de, e.as_ptr() as *const u8, n_s * 4).unwrap();
        be.launch(
            "hm_add_streams",
            &[
                KernelArg::Ptr(dr),
                KernelArg::Ptr(dh),
                KernelArg::Ptr(de),
                KernelArg::U32(n_s as u32),
                KernelArg::U32(hc_s as u32),
            ],
            [((n_s + 63) / 64) as u32, 1, 1],
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; hc_s * n_s];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dr, hc_s * n_s * 4).unwrap();
        let exp: Vec<f32> = (0..hc_s * n_s).map(|i| round_bf16(h[i] + e[i % n_s])).collect();
        println!("add_streams max_abs={:.3e}", max_abs(&got, &exp));
    }

    // BF16 K=256 GR up-mix (single vs multi-token vs CPU reference).
    {
        let n_s = 2048usize;
        let lr_s = 256usize;
        let hc_s = 4usize;
        let rows = hc_s * n_s;
        let mut wv = vec![0f32; rows * lr_s];
        for i in 0..rows * lr_s {
            wv[i] = ((i as f32) * 0.0007).sin() * 0.25;
        }
        let wbf: Vec<u16> = wv
            .iter()
            .map(|&v| {
                let b = v.to_bits();
                let r = 0x7fff_u32 + ((b >> 16) & 1);
                (b.wrapping_add(r) >> 16) as u16
            })
            .collect();
        let mut lo = vec![0f32; m * (hc_s * n_s)];
        let mut xn = vec![0f32; m * (hc_s * n_s)];
        for t in 0..m {
            for i in 0..lr_s {
                lo[t * hc_s * n_s + i] = ((t * 17 + i) as f32 * 0.031).sin();
            }
            for i in 0..hc_s * n_s {
                xn[t * hc_s * n_s + i] = ((t * 13 + i) as f32 * 0.009).cos();
            }
        }
        let dw = be.alloc_device(wbf.len() * 2).unwrap();
        let dlo = be.alloc_device(m * hc_s * n_s * 4).unwrap();
        let dxn = be.alloc_device(m * hc_s * n_s * 4).unwrap();
        let dmix = be.alloc_device(m * n_s * 4).unwrap();
        let dmix1 = be.alloc_device(n_s * 4).unwrap();
        be.copy_h2d(dw, wbf.as_ptr() as *const u8, wbf.len() * 2).unwrap();
        be.copy_h2d(dlo, lo.as_ptr() as *const u8, m * hc_s * n_s * 4).unwrap();
        be.copy_h2d(dxn, xn.as_ptr() as *const u8, m * hc_s * n_s * 4).unwrap();
        be.launch_wg(
            "hm_gr_up_mix_mt",
            &[
                KernelArg::Ptr(dmix),
                KernelArg::Ptr(dlo),
                KernelArg::Ptr(dw),
                KernelArg::Ptr(dxn),
                KernelArg::U32(n_s as u32),
                KernelArg::U32(lr_s as u32),
                KernelArg::U32(hc_s as u32),
                KernelArg::U32(30),
                KernelArg::U32((lr_s * 2) as u32),
                KernelArg::U32(m as u32),
                KernelArg::U32((hc_s * n_s) as u32),
                KernelArg::U32(n_s as u32),
            ],
            [(n_s / 8) as u32, 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; m * n_s];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dmix, m * n_s * 4).unwrap();
        let mut worst = 0f32;
        for t in 0..m {
            be.launch_wg(
                "hm_gr_up_mix",
                &[
                    KernelArg::Ptr(dmix1),
                    KernelArg::Ptr(dlo + (t * hc_s * n_s) as u64 * 4),
                    KernelArg::Ptr(dw),
                    KernelArg::Ptr(dxn + (t * hc_s * n_s) as u64 * 4),
                    KernelArg::U32(n_s as u32),
                    KernelArg::U32(lr_s as u32),
                    KernelArg::U32(hc_s as u32),
                    KernelArg::U32(30),
                    KernelArg::U32((lr_s * 2) as u32),
                ],
                [(n_s / 8) as u32, 1, 1],
                256,
            )
            .unwrap();
            be.synchronize().unwrap();
            let mut exp = vec![0f32; n_s];
            be.copy_d2h(exp.as_mut_ptr() as *mut u8, dmix1, n_s * 4).unwrap();
            let mut cpu = vec![0f32; n_s];
            for d in 0..n_s {
                let mut acc = 0f32;
                for c in 0..hc_s {
                    let row = c * n_s + d;
                    let mut dot = 0f32;
                    for kk in 0..lr_s {
                        let b = wbf[row * lr_s + kk] as u32;
                        let w = f32::from_bits(b << 16);
                        dot += w * lo[t * hc_s * n_s + kk];
                    }
                    let gate = 1.0f32 / (1.0f32 + (-dot).exp());
                    acc += xn[t * hc_s * n_s + row] * gate;
                }
                cpu[d] = acc / hc_s as f32;
            }
            let d1 = max_abs(&got[t * n_s..(t + 1) * n_s], &exp);
            let d2 = max_abs(&exp, &cpu);
            println!("bf16 gr_up_mix t={t} mt-vs-single={d1:.3e} single-vs-cpu={d2:.3e}");
            worst = worst.max(d1);
        }
        println!("bf16 gr_up_mix mt worst={worst:.3e}");
    }
}
