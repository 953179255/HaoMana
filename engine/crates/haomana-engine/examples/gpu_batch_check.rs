use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").unwrap();
    let be = L0Backend::new().unwrap();
    let w0 = Weight::new(&g, "blk.0.attn_qkv.weight").unwrap(); // Q5_K 2048->8192
    let w1 = Weight::new(&g, "blk.1.attn_qkv.weight").unwrap();
    let (k, n) = (w0.ne0, w0.nrows);
    let x: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.017).sin())).collect();
    let c0 = w0.gemv_vec(&x).unwrap();
    let c1 = w1.gemv_vec(&x).unwrap();
    let dx = be.alloc_device(k * 4).unwrap();
    let dy = be.alloc_device(2 * n * 4).unwrap();
    let dw0 = be.alloc_device(w0.row_bytes * n).unwrap();
    let dw1 = be.alloc_device(w1.row_bytes * n).unwrap();
    be.copy_h2d(dx, x.as_ptr() as *const u8, k * 4).unwrap();
    be.copy_h2d(dw0, w0.rows_bytes(0, n).as_ptr(), w0.row_bytes * n).unwrap();
    be.copy_h2d(dw1, w1.rows_bytes(0, n).as_ptr(), w1.row_bytes * n).unwrap();
    // two same-kernel launches in one immediate-list sync
    for (label, wptr, yoff) in [("single", dw0, 0usize), ("batch2", dw0, 0usize)] {
        let _ = label;
    }
    // single
    be.launch("hm_gemv_q5_k", &[KernelArg::Ptr(dy), KernelArg::Ptr(dx), KernelArg::Ptr(dw0), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32,1,1]).unwrap();
    be.synchronize().unwrap();
    let mut y0 = vec![0f32; n];
    be.copy_d2h(y0.as_mut_ptr() as *mut u8, dy, n * 4).unwrap();
    let d = y0.iter().zip(&c0).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    println!("single max_diff={:.3e}", d);

    // batch: task0 dw0 -> dy+0, task1 dw1 -> dy+n
    be.launch("hm_gemv_q5_k", &[KernelArg::Ptr(dy), KernelArg::Ptr(dx), KernelArg::Ptr(dw0), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32,1,1]).unwrap();
    be.launch("hm_gemv_q5_k", &[KernelArg::Ptr(dy + (n as u64) * 4), KernelArg::Ptr(dx), KernelArg::Ptr(dw1), KernelArg::U32(n as u32), KernelArg::U32(k as u32)], [n as u32,1,1]).unwrap();
    be.synchronize().unwrap();
    let mut yb = vec![0f32; 2 * n];
    be.copy_d2h(yb.as_mut_ptr() as *mut u8, dy, 2 * n * 4).unwrap();
    let d0 = yb[..n].iter().zip(&c0).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    let d1 = yb[n..].iter().zip(&c1).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    let d0_vs_1 = yb[..n].iter().zip(&c1).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    println!("batch task0 vs w0: {:.3e}  task1 vs w1: {:.3e}  task0 vs w1: {:.3e}", d0, d1, d0_vs_1);
}
