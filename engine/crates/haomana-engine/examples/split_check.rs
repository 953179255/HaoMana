//! Check the split-K Q8_0 SLM tile kernel (hc down N=256 K=8192).
use haomana_engine::weight::{round_bf16, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").unwrap();
    let be = L0Backend::new().unwrap();
    let name = "blk.0.hc_ffn_down.weight";
    let w = Weight::new(&g, name).unwrap();
    let (k, n) = (w.ne0, w.nrows);
    let m = 18usize;
    let wf = w.dequant_all().unwrap();
    let mut xs = vec![0f32; m * k];
    for (i, v) in xs.iter_mut().enumerate() {
        *v = ((i as f32) * 0.017).sin() * 0.5;
    }
    let xbf: Vec<f32> = xs.iter().map(|&v| round_bf16(v)).collect();
    let mut wbf = wf.clone();
    for v in wbf.iter_mut() {
        *v = round_bf16(*v);
    }
    let mut yref = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0f32;
            for i in 0..k {
                s += xbf[r * k + i] * wbf[c * k + i];
            }
            yref[r * n + c] = s;
        }
    }
    let wbytes = w.rows_bytes(0, n).to_vec();
    let mut wp = vec![0u8; 64];
    wp.extend_from_slice(&wbytes);
    wp.extend_from_slice(&[0u8; 64]);
    let dwraw = be.alloc_device(wp.len()).unwrap();
    let dw = dwraw + 64;
    be.copy_h2d(dwraw, wp.as_ptr(), wp.len()).unwrap();
    let dx = be.alloc_device(m * k * 4).unwrap();
    be.copy_h2d(dx, xs.as_ptr() as *const u8, m * k * 4).unwrap();
    let dy = be.alloc_device(m * n * 4).unwrap();
    let dpart = be.alloc_device(16 * m * n * 4).unwrap();
    let splits = 16usize;
    be.launch_wg(
        "xmx_split_q8",
        &[
            KernelArg::Ptr(dx),
            KernelArg::Ptr(dw),
            KernelArg::Ptr(dpart),
            KernelArg::I32(m as i32),
            KernelArg::I32(n as i32),
            KernelArg::I32(k as i32),
            KernelArg::I32(k as i32),
            KernelArg::I32(splits as i32),
        ],
        [(splits * m.div_ceil(64)) as u32, 1, 1],
        32,
    )
    .unwrap();
    be.launch_wg(
        "hm_splitk_reduce",
        &[
            KernelArg::Ptr(dy),
            KernelArg::Ptr(dpart),
            KernelArg::U32(m as u32),
            KernelArg::U32(n as u32),
            KernelArg::U32(splits as u32),
            KernelArg::U32(n as u32),
            KernelArg::U32(0),
            KernelArg::F32(0.0),
        ],
        [1, m as u32, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();
    let mut got = vec![0f32; m * n];
    be.copy_d2h(got.as_mut_ptr() as *mut u8, dy, m * n * 4).unwrap();
    let mut max_abs = 0f32;
    let mut l2 = 0f64;
    let mut r2 = 0f64;
    for i in 0..m * n {
        let d = (got[i] - yref[i]).abs();
        max_abs = max_abs.max(d);
        l2 += (d as f64) * (d as f64);
        r2 += (yref[i] as f64).powi(2);
    }
    eprintln!(
        "[split-check] M={m} N={n} K={k}: max_abs={max_abs:.3e} rel_l2={:.3e} got0={:.5} ref0={:.5}",
        (l2 / r2.max(1e-30)).sqrt(),
        got[0],
        yref[0]
    );
}
