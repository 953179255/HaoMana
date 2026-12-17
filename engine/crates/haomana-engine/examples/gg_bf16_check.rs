//! Numerical check + micro benchmark for the ported BF16 grouped GEMM XMX
//! kernel (`xmx_gg_bf16`) and the GGUF-quant -> bf16 dequant kernel.
use haomana_engine::weight::{round_bf16, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let lsb = (b >> 16) & 1;
    ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
}
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn run_case(be: &L0Backend, rows_per_expert: &[usize], n: usize, k: usize) {
    let e = rows_per_expert.len();
    let mut offsets = vec![0i32; e + 1];
    for i in 0..e {
        offsets[i + 1] = offsets[i] + rows_per_expert[i] as i32;
    }
    let total = *offsets.last().unwrap() as usize;
    // strided f32 A/C like the engine workspace: rows live `x_stride`/`y_stride` apart
    let x_stride = k + 8;
    let y_stride = n + 12;
    let mut a = vec![0f32; total * x_stride];
    for row in 0..total {
        for kk in 0..k {
            a[row * x_stride + kk] = round_bf16(((row * k + kk) as f32 * 0.0113).sin() * 0.5);
        }
    }
    let mut w = vec![0u16; e * n * k];
    for (i, v) in w.iter_mut().enumerate() {
        *v = f32_to_bf16_bits(((i as f32) * 0.0071).cos() * 0.25);
    }
    let d_a = be.alloc_device(a.len() * 4).unwrap();
    let d_w = be.alloc_device(w.len() * 2).unwrap();
    let d_off = be.alloc_device((e + 1) * 4).unwrap();
    let d_c = be.alloc_device(total * y_stride * 4).unwrap();
    be.copy_h2d(d_a, a.as_ptr() as *const u8, a.len() * 4).unwrap();
    be.copy_h2d(d_w, w.as_ptr() as *const u8, w.len() * 2).unwrap();
    be.copy_h2d(d_off, offsets.as_ptr() as *const u8, (e + 1) * 4).unwrap();
    let grid_n = n.div_ceil(256);
    let grid_m = total / 128 + e;
    be.launch_wg(
        "xmx_gg_bf16",
        &[
            KernelArg::Ptr(d_a),
            KernelArg::Ptr(d_w),
            KernelArg::Ptr(d_off),
            KernelArg::Ptr(d_c),
            KernelArg::I32(e as i32),
            KernelArg::I32(total as i32),
            KernelArg::I32(n as i32),
            KernelArg::I32(k as i32),
            KernelArg::I32(x_stride as i32),
            KernelArg::I32(y_stride as i32),
            KernelArg::I32(grid_n as i32),
            KernelArg::I32(0),
            KernelArg::F32(0.0),
        ],
        [(grid_m * grid_n) as u32, 1, 1],
        32,
    )
    .unwrap();
    be.synchronize().unwrap();
    let mut got = vec![0f32; total * y_stride];
    be.copy_d2h(got.as_mut_ptr() as *mut u8, d_c, got.len() * 4).unwrap();
    let mut max_abs = 0f32;
    let mut l2 = 0f64;
    let mut r2 = 0f64;
    let mut worst = (0usize, 0usize);
    for ex in 0..e {
        let s = offsets[ex] as usize;
        let t = offsets[ex + 1] as usize;
        for row in s..t {
            for col in 0..n {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += a[row * x_stride + kk]
                        * bf16_bits_to_f32(w[(ex * n + col) * k + kk]);
                }
                let d = (got[row * y_stride + col] - acc).abs();
                if d > max_abs {
                    max_abs = d;
                    worst = (row, col);
                }
                l2 += (d as f64) * (d as f64);
                r2 += (acc as f64) * (acc as f64);
            }
        }
    }
    eprintln!(
        "[gg-check] E={e} rows={rows_per_expert:?} N={n} K={k}: max_abs={max_abs:.3e} at {worst:?} rel_l2={:.3e} {}",
        (l2 / r2.max(1e-30)).sqrt(),
        if (l2 / r2.max(1e-30)).sqrt() < 1e-5 { "PASS" } else { "FAIL" }
    );
}

fn check_dequant(be: &L0Backend, g: &Gguf) {
    for (name, ty) in [
        ("blk.0.ssm_out.weight", 8u32),
        ("blk.0.attn_gate.weight", 13u32),
        ("blk.0.hc_ffn_up.weight", 14u32),
        ("blk.0.ffn_gate_exps.weight", 23u32),
        ("blk.0.ffn_down_exps.weight", 12u32),
    ] {
        let w = Weight::new(g, name).unwrap();
        assert_eq!(w.ty, ty, "{name}");
        // For expert tensors test just the first 4 rows (rows are contiguous);
        // for dense tensors test all rows.
        let rows = if name.contains("_exps") { 4 } else { w.nrows.min(32) };
        let k = w.ne0;
        let src = w.rows_bytes(0, rows);
        let mut padded = vec![0u8; 64];
        padded.extend_from_slice(src);
        padded.extend_from_slice(&[0u8; 72]);
        let d_src = be.alloc_device(padded.len()).unwrap();
        let d_dst = be.alloc_device(rows * k * 2).unwrap();
        be.copy_h2d(d_src, padded.as_ptr(), padded.len()).unwrap();
        be.launch_wg(
            "xmx_dequant",
            &[
                KernelArg::Ptr(d_src + 64),
                KernelArg::Ptr(d_dst),
                KernelArg::I32(rows as i32),
                KernelArg::I32((k / 32) as i32),
                KernelArg::I32(w.row_bytes as i32),
                KernelArg::I32(ty as i32),
            ],
            [((rows * (k / 32) + 31) / 32) as u32, 1, 1],
            32,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0u16; rows * k];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, d_dst, rows * k * 2).unwrap();
        let mut max_abs = 0f32;
        let mut row_f = vec![0f32; k];
        for r in 0..rows {
            w.dequant_row(r, &mut row_f).unwrap();
            for kk in 0..k {
                let v = got[r * k + kk];
                let exp = round_bf16(row_f[kk]);
                let d = (bf16_bits_to_f32(v) - exp).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        eprintln!("[dq-check] {name} ty={ty} rows={rows} K={k}: max_abs={max_abs:.3e} {}", if max_abs < 1e-3 { "PASS" } else { "FAIL" });
        // bandwidth benchmark on the same buffer (2 iters)
        let t = Instant::now();
        for _ in 0..5 {
            be.launch_wg(
                "xmx_dequant",
                &[
                    KernelArg::Ptr(d_src + 64),
                    KernelArg::Ptr(d_dst),
                    KernelArg::I32(rows as i32),
                    KernelArg::I32((k / 32) as i32),
                    KernelArg::I32(w.row_bytes as i32),
                    KernelArg::I32(ty as i32),
                ],
                [((rows * (k / 32) + 31) / 32) as u32, 1, 1],
                32,
            )
            .unwrap();
        }
        be.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / 5.0;
        let bytes = (rows * w.row_bytes + rows * k * 2) as f64;
        eprintln!("[dq-bench] {name}: {rows}x{k} in {ms:.3} ms = {:.1} GB/s", bytes / (ms * 1e6));
    }
}

fn bench(be: &L0Backend, label: &str, e: usize, rows: usize, n: usize, k: usize, iters: usize) {
    let total = e * rows;
    let d_a = be.alloc_device(total * k * 4).unwrap();
    let d_w = be.alloc_device(e * n * k * 2).unwrap();
    let mut offsets = vec![0i32; e + 1];
    for i in 0..e {
        offsets[i + 1] = ((i + 1) * rows) as i32;
    }
    let d_off = be.alloc_device((e + 1) * 4).unwrap();
    let d_c = be.alloc_device(total * n * 4).unwrap();
    be.copy_h2d(d_off, offsets.as_ptr() as *const u8, (e + 1) * 4).unwrap();
    let grid_n = n.div_ceil(256);
    let grid_m = total / 128 + e;
    let args = |gn: usize| {
        vec![
            KernelArg::Ptr(d_a),
            KernelArg::Ptr(d_w),
            KernelArg::Ptr(d_off),
            KernelArg::Ptr(d_c),
            KernelArg::I32(e as i32),
            KernelArg::I32(total as i32),
            KernelArg::I32(n as i32),
            KernelArg::I32(k as i32),
            KernelArg::I32(k as i32),
            KernelArg::I32(n as i32),
            KernelArg::I32(gn as i32),
            KernelArg::I32(0),
            KernelArg::F32(0.0),
        ]
    };
    for _ in 0..2 {
        be.launch_wg("xmx_gg_bf16", &args(grid_n), [(grid_m * grid_n) as u32, 1, 1], 32).unwrap();
    }
    be.synchronize().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        be.launch_wg("xmx_gg_bf16", &args(grid_n), [(grid_m * grid_n) as u32, 1, 1], 32).unwrap();
    }
    be.synchronize().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let useful = 2.0 * total as f64 * n as f64 * k as f64;
    let tiles: f64 = (rows as f64 / 128.0).ceil() * e as f64;
    let padded = 2.0 * tiles * 128.0 * n as f64 * k as f64;
    eprintln!(
        "[gg-bench] {label}: E={e} rows/exp={rows} total={total} N={n} K={k}: {ms:.3} ms, useful {:.2} TFLOPS, padded {:.2} TFLOPS",
        useful / (ms * 1e9),
        padded / (ms * 1e9)
    );
}

fn main() {
    let be = L0Backend::new().unwrap();
    run_case(&be, &[5, 130, 0, 1, 129], 256, 64);
    run_case(&be, &[5, 130, 1], 256, 2048);
    run_case(&be, &[33, 64, 129], 1024, 2048);
    run_case(&be, &[10, 22], 512, 2048);
    run_case(&be, &[10, 22], 2048, 512);
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").unwrap();
    check_dequant(&be, &g);
    bench(&be, "dense-like M=512", 1, 512, 8192, 2048, 10);
    bench(&be, "moe band 8x256rows", 8, 256, 1024, 2048, 10);
    bench(&be, "moe band 16x64rows", 16, 64, 1024, 2048, 10);
    bench(&be, "dense-like M=64 (chunk64)", 1, 64, 8192, 2048, 10);
}
