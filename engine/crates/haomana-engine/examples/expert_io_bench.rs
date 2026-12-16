use haomana_engine::cpu_gemv;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;
#[repr(C)]
struct MemRange { base: *mut u8, size: usize }
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn PrefetchVirtualMemory(h: *mut std::ffi::c_void, n: usize, ranges: *const MemRange, flags: u32) -> i32;
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into());
    let g = Gguf::open(&path).expect("open");
    let ff = 512usize; let n = 2048usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let acts: Vec<f32> = (0..ff).map(|i| ((i as f32) * 0.01).cos()).collect();
    let aq = cpu_gemv::quantize_q8(&acts);
    let gate = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
    let down = g.tensor("blk.0.ffn_down_exps.weight").unwrap();
    let gb = g.tensor_bytes(gate); let ub = g.tensor_bytes(up); let db = g.tensor_bytes(down);
    let gs = gb.len() / 256; let us = ub.len() / 256; let ds = db.len() / 256;
    let grb = gs / ff; let urb = us / ff; let drb = ds / n;
    let run = |e: usize| -> f32 {
        let gptr = gb.as_ptr() as usize + e * gs;
        let uptr = ub.as_ptr() as usize + e * us;
        let dptr = db.as_ptr() as usize + e * ds;
        let mut gu = vec![0f32; 2 * ff];
        gu.par_chunks_mut(32).enumerate().for_each(|(ci, out)| {
            let m = ci / (ff / 32);
            let r0 = (ci % (ff / 32)) * 32;
            let (ptr, rb) = if m == 0 { (gptr, grb) } else { (uptr, urb) };
            let slice = unsafe { std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, 32 * rb) };
            cpu_gemv::gemv_iq4_xs_q8(slice, 32, &xq, out);
        });
        let mut out = vec![0f32; n];
        out.par_chunks_mut(64).enumerate().for_each(|(ci, chunk_out)| {
            let r0 = ci * 64;
            let slice = unsafe { std::slice::from_raw_parts((dptr + r0 * drb) as *const u8, 64 * drb) };
            cpu_gemv::gemv_q4_k_q8(slice, 64, &aq, chunk_out);
        });
        gu[0] + out[0]
    };
    let seq: Vec<usize> = (0..128).map(|i| (i * 37 + 13) % 256).collect();
    for pass in 0..4 {
        let t = Instant::now();
        let mut s = 0f32;
        for &e in &seq { s += run(e); }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("pass{pass} {} experts {:.2}ms = {:.3} ms/expert (s={:.2})", seq.len(), ms, ms / seq.len() as f64, s);
    }
    // another set
    let seq2: Vec<usize> = (0..128).map(|i| (i * 53 + 7) % 256).collect();
    let t = Instant::now();
    for &e in &seq2 { run(e); }
    println!("newset {:.3} ms/expert", t.elapsed().as_secs_f64() * 1e3 / 128.0);
    // another disjoint-ish set with PrefetchVirtualMemory of all expert ranges first
    let seq3: Vec<usize> = (0..128).map(|i| (i * 71 + 29) % 256).collect();
    let mut ranges = Vec::new();
    for &e in &seq3 {
        ranges.push(MemRange { base: unsafe { gb.as_ptr().add(e * gs) } as *mut u8, size: gs });
        ranges.push(MemRange { base: unsafe { ub.as_ptr().add(e * us) } as *mut u8, size: us });
        ranges.push(MemRange { base: unsafe { db.as_ptr().add(e * ds) } as *mut u8, size: ds });
    }
    let tp = Instant::now();
    let ok = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
    let tpf = tp.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    for &e in &seq3 { run(e); }
    println!("newset+prefetch ok={ok} pf={:.2}ms total {:.3} ms/expert prefetch_only {:.2}ms/{} ranges", tpf, t.elapsed().as_secs_f64() * 1e3 / 128.0, tpf, ranges.len());
}
