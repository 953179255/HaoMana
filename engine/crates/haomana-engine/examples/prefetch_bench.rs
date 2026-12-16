//! Compare ways to read cold MoE experts from the mmap'd GGUF file:
//!   0: mmap direct compute (current engine path)
//!   1: ReadFile (seek_read) into a reusable buffer, compute from buffer
//!   2: PrefetchVirtualMemory then mmap compute
//!   3: mmap touch only (page-fault cost without compute)
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::os::windows::fs::FileExt;
use std::time::Instant;

#[repr(C)]
struct MemRange {
    addr: *mut core::ffi::c_void,
    bytes: usize,
}

extern "system" {
    fn GetCurrentProcess() -> *mut core::ffi::c_void;
    fn PrefetchVirtualMemory(
        process: *mut core::ffi::c_void,
        n: usize,
        ranges: *const MemRange,
        flags: u32,
    ) -> i32;
}

fn prefetch(ranges: &[(usize, usize)]) -> i32 {
    let v: Vec<MemRange> = ranges.iter().map(|&(a, b)| MemRange { addr: a as *mut _, bytes: b }).collect();
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), v.len(), v.as_ptr(), 0) }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into());
    let g = Gguf::open(&path).expect("open");
    let gate = Weight::new(&g, "blk.0.ffn_gate_exps.weight").unwrap();
    let up = Weight::new(&g, "blk.0.ffn_up_exps.weight").unwrap();
    let down = Weight::new(&g, "blk.0.ffn_down_exps.weight").unwrap();
    let ff = 512usize;
    let n = 2048usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let acts: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let aq = cpu_gemv::quantize_q8(&acts);

    let gs_len = gate.rows_bytes(0, ff).len();
    let us_len = up.rows_bytes(0, ff).len();
    let ds_len = down.rows_bytes(0, n).len();
    let sb = gs_len + us_len + ds_len;
    let file = std::fs::File::open(g.path()).expect("open file");
    let off_gate = g.tensor("blk.0.ffn_gate_exps.weight").unwrap().abs_offset;
    let off_up = g.tensor("blk.0.ffn_up_exps.weight").unwrap().abs_offset;
    let off_down = g.tensor("blk.0.ffn_down_exps.weight").unwrap().abs_offset;

    let mut buf = vec![0u8; sb];

    for mode in 0..4 {
        let mut times: Vec<f64> = Vec::new();
        let mut rng: u64 = 0x9e3779b97f4a7c15;
        for _ in 0..120 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let ex = (rng % 256) as usize;
            let t = Instant::now();
            match mode {
                0 | 2 => {
                    if mode == 2 {
                        prefetch(&[
                            (gate.rows_bytes(ex * ff, ff).as_ptr() as usize, gs_len),
                            (up.rows_bytes(ex * ff, ff).as_ptr() as usize, us_len),
                            (down.rows_bytes(ex * n, n).as_ptr() as usize, ds_len),
                        ]);
                    }
                    let mut gu = vec![0f32; 2 * ff];
                    gu.par_chunks_mut(32).enumerate().for_each(|(ci, chunk_out)| {
                        let m = ci / (ff / 32);
                        let r0 = (ci % (ff / 32)) * 32;
                        if m == 0 {
                            cpu_gemv::gemv_iq4_xs_q8(gate.rows_bytes(ex * ff + r0, 32), 32, &xq, chunk_out);
                        } else {
                            cpu_gemv::gemv_iq4_xs_q8(up.rows_bytes(ex * ff + r0, 32), 32, &xq, chunk_out);
                        }
                    });
                    let mut dn = vec![0f32; n];
                    dn.par_chunks_mut(64).enumerate().for_each(|(ci, chunk_out)| {
                        cpu_gemv::gemv_q4_k_q8(down.rows_bytes(ex * n + ci * 64, 64), 64, &aq, chunk_out);
                    });
                    std::hint::black_box(gu[0] + dn[0]);
                }
                1 => {
                    file.seek_read(&mut buf[..gs_len], off_gate + (ex * gs_len) as u64).unwrap();
                    file.seek_read(&mut buf[gs_len..gs_len + us_len], off_up + (ex * us_len) as u64).unwrap();
                    file.seek_read(&mut buf[gs_len + us_len..], off_down + (ex * ds_len) as u64).unwrap();
                    let gbuf = &buf[..gs_len];
                    let ubuf = &buf[gs_len..gs_len + us_len];
                    let dbuf = &buf[gs_len + us_len..];
                    let mut gu = vec![0f32; 2 * ff];
                    gu.par_chunks_mut(32).enumerate().for_each(|(ci, chunk_out)| {
                        let m = ci / (ff / 32);
                        let r0 = (ci % (ff / 32)) * 32;
                        let rb = gbuf.len() / ff;
                        if m == 0 {
                            cpu_gemv::gemv_iq4_xs_q8(&gbuf[r0 * rb..(r0 + 32) * rb], 32, &xq, chunk_out);
                        } else {
                            cpu_gemv::gemv_iq4_xs_q8(&ubuf[r0 * rb..(r0 + 32) * rb], 32, &xq, chunk_out);
                        }
                    });
                    let mut dn = vec![0f32; n];
                    dn.par_chunks_mut(64).enumerate().for_each(|(ci, chunk_out)| {
                        let rb = dbuf.len() / n;
                        let r0 = ci * 64;
                        cpu_gemv::gemv_q4_k_q8(&dbuf[r0 * rb..(r0 + 64) * rb], 64, &aq, chunk_out);
                    });
                    std::hint::black_box(gu[0] + dn[0]);
                }
                _ => {
                    // touch only: one byte per 4 KiB page of the three tensors
                    let mut s = 0u64;
                    for (sl, len) in [
                        (gate.rows_bytes(ex * ff, ff).as_ptr(), gs_len),
                        (up.rows_bytes(ex * ff, ff).as_ptr(), us_len),
                        (down.rows_bytes(ex * n, n).as_ptr(), ds_len),
                    ] {
                        let mut o = 0usize;
                        while o < len {
                            s += unsafe { *sl.add(o) } as u64;
                            o += 4096;
                        }
                    }
                    std::hint::black_box(s);
                }
            }
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
        println!(
            "mode={mode} ms: min={:.3} p25={:.3} med={:.3} p75={:.3} p95={:.3} max={:.3} mean={:.3}",
            times[0], q(0.25), q(0.5), q(0.75), q(0.95), times[times.len() - 1],
            times.iter().sum::<f64>() / times.len() as f64
        );
    }
}
