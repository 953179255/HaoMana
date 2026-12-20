//! Time copying all 40x256 experts from the GGUF into a chunked pinned mirror.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let be = L0Backend::new().expect("l0");
    let layers = 40usize;
    let ne = 256usize;
    let ff = 512usize;
    let n = 2048usize;
    let grb = (n / 256) * 136;
    let drb = 288usize;
    let gb = ff * grb;
    let db = n * drb;
    let sb = 2 * gb + db;
    println!("slot_bytes = {sb} ({:.3} MiB), total {:.2} GiB", sb as f64 / 1048576.0, (layers * ne * sb) as f64 / 1073741824.0);
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for l in 0..layers {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
        downs.push(Weight::new(&g, &format!("blk.{l}.ffn_down_exps.weight")).unwrap());
    }
    let t0 = Instant::now();
    let cs = 64usize;
    let mut chunks = Vec::new();
    for ci in 0..(layers * ne / cs) {
        let p = be.alloc_host_pinned(cs * sb).expect("pin");
        chunks.push(p);
        if ci % 20 == 19 {
            println!("alloc {} chunks ({:.2} GiB) in {:.2}s", ci + 1, ((ci + 1) * cs * sb) as f64 / 1073741824.0, t0.elapsed().as_secs_f32());
        }
    }
    let alloc_s = t0.elapsed().as_secs_f32();
    let ptr_of = |slot: usize| -> *mut u8 { (chunks[slot / cs] as usize + (slot % cs) * sb) as *mut u8 };
    let t1 = Instant::now();
    for l in 0..layers {
        (0..ne).into_par_iter().for_each(|e| {
            let dst = ptr_of(l * ne + e) as usize;
            let gs = gates[l].rows_bytes(e * ff, ff);
            let us = ups[l].rows_bytes(e * ff, ff);
            let ds = downs[l].rows_bytes(e * n, n);
            unsafe {
                std::ptr::copy_nonoverlapping(gs.as_ptr(), dst as *mut u8, gb);
                std::ptr::copy_nonoverlapping(us.as_ptr(), (dst + gb) as *mut u8, gb);
                std::ptr::copy_nonoverlapping(ds.as_ptr(), (dst + 2 * gb) as *mut u8, db);
            }
        });
        if l % 5 == 4 || l == layers - 1 {
            println!("copied layer {}/{} total {:.2}s ({:.2} GB/s)", l + 1, layers, t1.elapsed().as_secs_f32(), ((l + 1) * ne * sb) as f64 / 1e9 / t1.elapsed().as_secs_f64());
        }
    }
    println!("alloc {alloc_s:.2}s, copy {:.2}s", t1.elapsed().as_secs_f32());
    // verify a slot read back
    let dst = ptr_of(5 * ne + 3) as usize;
    let gs = gates[5].rows_bytes(3 * ff, ff);
    let ok = unsafe { std::slice::from_raw_parts(dst as *const u8, 64) == &gs[..64] };
    println!("verify slot 5/3 gate prefix: {ok}");
    for p in chunks { let _ = be.free(p); }
}
