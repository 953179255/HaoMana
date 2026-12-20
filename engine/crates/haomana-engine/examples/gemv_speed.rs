//! Isolated AVX2 IQ4_XS/Q4_K GEMV throughput on a contiguous buffer.
use haomana_engine::cpu_gemv;
use std::time::Instant;

fn main() {
    let nrows = 512usize;
    let k = 2048usize;
    let rb = k / 256 * 136;
    let mut w = vec![0u8; rb * nrows];
    for blk in 0..w.len() / 136 {
        let b = &mut w[blk * 136..(blk + 1) * 136];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1234u16.to_le_bytes());
        for v in b[8..].iter_mut() {
            *v = (blk as u8).wrapping_mul(31).wrapping_add(7);
        }
    }
    let xs: Vec<cpu_gemv::Q8Vec> = (0..4)
        .map(|t| {
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.001 + t as f32).sin()).collect();
            cpu_gemv::quantize_q8(&x)
        })
        .collect();
    let mut out1 = vec![0f32; nrows];
    let mut out3 = vec![vec![0f32; nrows]; 3];

    let reps = 2000;
    let t = Instant::now();
    for _ in 0..reps {
        cpu_gemv::gemv_iq4_xs_q8(&w, nrows, &xs[0], &mut out1);
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let bytes = (rb * nrows * reps) as f64;
    println!("single-row (dot2) : {:.1} ms -> {:.2} GB/s (out {:.3})", ms, bytes / 1e9 / (ms / 1e3), out1[0]);

    let qrefs: Vec<&cpu_gemv::Q8Vec> = xs[..3].iter().collect();
    let t = Instant::now();
    for _ in 0..reps {
        let mut outs: Vec<&mut [f32]> = out3.iter_mut().map(|v| v.as_mut_slice()).collect();
        cpu_gemv::gemv_iq4_xs_q8_multi(&w, nrows, &qrefs, &mut outs);
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("multi N=3         : {:.1} ms -> {:.2} GB/s (out {:.3})", ms, bytes / 1e9 / (ms / 1e3), out3[0][0]);

    // Q4_K down matrix: n=2048 rows, k=512
    let nrows = 2048usize;
    let k = 512usize;
    let rb = k / 256 * 144;
    let mut w = vec![0u8; rb * nrows];
    for blk in 0..w.len() / 144 {
        let b = &mut w[blk * 144..(blk + 1) * 144];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        for v in b[4..].iter_mut() {
            *v = (blk as u8).wrapping_mul(17).wrapping_add(3);
        }
    }
    let xs2: Vec<cpu_gemv::Q8Vec> = (0..3)
        .map(|t| {
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.001 + t as f32).sin()).collect();
            cpu_gemv::quantize_q8(&x)
        })
        .collect();
    let mut out1 = vec![0f32; nrows];
    let t = Instant::now();
    for _ in 0..reps {
        cpu_gemv::gemv_q4_k_q8(&w, nrows, &xs2[0], &mut out1);
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let bytes = (rb * nrows * reps) as f64;
    println!("q4k single        : {:.1} ms -> {:.2} GB/s (out {:.3})", ms, bytes / 1e9 / (ms / 1e3), out1[0]);
    let mut out3 = vec![vec![0f32; nrows]; 3];
    let qrefs: Vec<&cpu_gemv::Q8Vec> = xs2.iter().collect();
    let t = Instant::now();
    for _ in 0..reps {
        let mut outs: Vec<&mut [f32]> = out3.iter_mut().map(|v| v.as_mut_slice()).collect();
        cpu_gemv::gemv_q4_k_q8_multi(&w, nrows, &qrefs, &mut outs);
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("q4k multi N=3     : {:.1} ms -> {:.2} GB/s (out {:.3})", ms, bytes / 1e9 / (ms / 1e3), out3[0][0]);
}
