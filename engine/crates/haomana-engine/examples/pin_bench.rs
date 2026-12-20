//! Compare CPU gemv/raw read throughput: mmap slices vs pinned host mirror.
use haomana_engine::cpu_gemv;
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let layers = 40usize;
    let ff = 512usize;
    let n = 2048usize;
    let rb = (n / 256) * 136;
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    for l in 0..layers {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
    }
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let nu = 12usize;
    let exps: Vec<Vec<usize>> = (0..layers).map(|l| (0..nu).map(|i| (l * 37 + i * 13) % 256).collect()).collect();
    // per-expert gate+up size = 2*ff*rb
    let eb = 2 * ff * rb;
    let total = layers * nu * eb;
    let be = L0Backend::new().expect("l0");
    let t0 = Instant::now();
    let mut chunks: Vec<(u64, usize, usize)> = Vec::new(); // ptr, bytes, slot_index base
    let chunk_bytes = (128 * 1024 * 1024 / eb).max(1) * eb;
    let mut done = 0usize;
    while done < total {
        let nb = chunk_bytes.min(total - done);
        let p = be.alloc_host_pinned(nb).expect("pin");
        chunks.push((p, nb, done));
        done += nb;
    }
    println!("pinned {} slots ({} MiB) allocated in {:.2}s", layers * nu, total / 1048576, t0.elapsed().as_secs_f32());
    let t1 = Instant::now();
    // copy layer by layer with rayon
    let mut chunks_ref = &chunks;
    let copy_one = |idx: usize| {
        let l = idx / nu;
        let u = idx % nu;
        let e = exps[l][u];
        let off = idx * eb;
        // find chunk
        let ci = chunks_ref.iter().position(|c| off >= c.2 && off < c.2 + c.1).unwrap();
        let c = chunks_ref[ci];
        let dst = c.0 as usize + (off - c.2);
        let gs = gates[l].rows_bytes(e * ff, ff);
        let us = ups[l].rows_bytes(e * ff, ff);
        unsafe {
            std::ptr::copy_nonoverlapping(gs.as_ptr(), dst as *mut u8, gs.len());
            std::ptr::copy_nonoverlapping(us.as_ptr(), (dst + gs.len()) as *mut u8, us.len());
        }
    };
    (0..layers * nu).into_par_iter().for_each(copy_one);
    println!("copied in {:.2}s ({:.1} GB/s)", t1.elapsed().as_secs_f32(), total as f64 / 1e9 / t1.elapsed().as_secs_f32() as f64);
    let _ = &mut chunks_ref;
    let ptr_of = |idx: usize| -> *const u8 {
        let off = idx * eb;
        let c = chunks.iter().find(|c| off >= c.2 && off < c.2 + c.1).unwrap();
        (c.0 as usize + (off - c.2)) as *const u8
    };
    // raw read from pinned vs mmap
    for (name, pinned) in [("mmap", false), ("pinned", true)] {
        let t = Instant::now();
        let acc: u64 = (0..layers).into_par_iter().map(|l| {
            let mut a = 0u64;
            for u in 0..nu {
                let e = exps[l][u];
                let (p, len) = if pinned {
                    (ptr_of(l * nu + u) as usize, eb)
                } else {
                    (gates[l].rows_bytes(e * ff, ff).as_ptr() as usize, eb)
                };
                let mut i = 0;
                while i + 64 <= len {
                    a ^= unsafe { ((p + i) as *const u64).read_unaligned() };
                    i += 64;
                }
            }
            a
        }).sum();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("{name} raw : {ms:.1} ms -> {:.2} GB/s (acc={acc:x})", total as f64 / 1e9 / (ms / 1e3));
        // gemv: tasks per expert-chunk
        let t = Instant::now();
        let outs: Vec<Vec<f32>> = (0..layers).into_par_iter().map(|l| {
            let mut out = vec![0f32; nu * 2 * ff];
            for u in 0..nu {
                let e = exps[l][u];
                let (gp, up) = if pinned {
                    let p = ptr_of(l * nu + u);
                    (p, unsafe { p.add(ff * rb) })
                } else {
                    let gs = gates[l].rows_bytes(e * ff, ff);
                    let us = ups[l].rows_bytes(e * ff, ff);
                    (gs.as_ptr(), us.as_ptr())
                };
                let gs = unsafe { std::slice::from_raw_parts(gp, ff * rb) };
                let us = unsafe { std::slice::from_raw_parts(up, ff * rb) };
                cpu_gemv::gemv_iq4_xs_q8(gs, ff, &xq, &mut out[u * 2 * ff..u * 2 * ff + ff]);
                cpu_gemv::gemv_iq4_xs_q8(us, ff, &xq, &mut out[(u * 2 + 1) * ff..(u * 2 + 2) * ff]);
            }
            out
        }).collect();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("{name} gemv: {ms:.1} ms -> {:.2} GB/s (out {:.2})", total as f64 / 1e9 / (ms / 1e3), outs[0][0]);
    }
}
