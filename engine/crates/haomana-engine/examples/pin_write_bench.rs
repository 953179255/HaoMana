//! Host write bandwidth into pinned (zeMemAllocHost) memory with different
//! allocation flags and store strategies, vs. mmap/anon copy bandwidth.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_normal(src: *const u8, dst: *mut u8, len: usize) {
    std::ptr::copy_nonoverlapping(src, dst, len);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_nt(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 128 <= len {
        let a = _mm256_loadu_si256(src.add(i) as *const __m256i);
        let b = _mm256_loadu_si256(src.add(i + 32) as *const __m256i);
        let c = _mm256_loadu_si256(src.add(i + 64) as *const __m256i);
        let d = _mm256_loadu_si256(src.add(i + 96) as *const __m256i);
        _mm256_stream_si256(dst.add(i) as *mut __m256i, a);
        _mm256_stream_si256(dst.add(i + 32) as *mut __m256i, b);
        _mm256_stream_si256(dst.add(i + 64) as *mut __m256i, c);
        _mm256_stream_si256(dst.add(i + 96) as *mut __m256i, d);
        i += 128;
    }
    while i < len { *dst.add(i) = *src.add(i); i += 1; }
    _mm_sfence();
}

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let mut ws = Vec::new();
    for n in names { ws.push(Weight::new(&g, &format!("blk.0.{n}")).unwrap()); }
    let srcs: Vec<&[u8]> = ws.iter().map(|w| w.rows_bytes(0, w.nrows)).collect();
    let total: usize = srcs.iter().map(|s| s.len()).sum();
    // warm page cache
    let mut acc = 0u64;
    for s in &srcs { let mut i = 0; while i < s.len() { acc ^= s[i] as u64; i += 4096; } }
    println!("total={total} ({:.1} MiB)", total as f64 / 1048576.0);
    let be = L0Backend::new().expect("l0");
    let mut anon = vec![0u8; total];
    let t = Instant::now();
    { let mut off = 0usize; for s in &srcs { anon[off..off + s.len()].copy_from_slice(s); off += s.len(); } }
    println!("anon copy: {:.1} ms -> {:.2} GB/s", t.elapsed().as_secs_f64()*1e3, total as f64/1e9/t.elapsed().as_secs_f64());

    for flags in [0u32, 1u32, 2u32, 4u32, 8u32, 3u32] {
        let p = match be.alloc_host_pinned_flags(total, flags) {
            Ok(p) => p,
            Err(e) => { println!("flags={flags}: alloc failed: {e}"); continue; }
        };
        // touch once
        unsafe { let mut i = 0; while i < total { *((p as usize + i) as *mut u8) = 0; i += 4096; } }
        for mode in 0..4 {
            // mode 0: single-thread copy, 1: 4 threads normal, 2: 8 threads normal, 3: 8 threads NT
            let t = Instant::now();
            let nt = match mode { 0 => 1, 1 => 4, 2 | 3 => 8, _ => 1 };
            // split total into nt pieces
            let piece = (total / nt) & !127;
            let srcp = srcs[0].as_ptr() as usize;
            // use contiguous anon as source to isolate write speed from mmap
            let (ap, alen) = (anon.as_ptr() as usize, total);
            let _ = (srcp, alen);
            std::thread::scope(|sc| {
                for ti in 0..nt {
                    let start = ti * piece;
                    let end = if ti + 1 == nt { total } else { start + piece };
                    let dst = p;
                    sc.spawn(move || unsafe {
                        let len = end - start;
                        let s = (ap + start) as *const u8;
                        let d = (dst as usize + start) as *mut u8;
                        match mode {
                            0 | 1 | 2 => copy_normal(s, d, len),
                            _ => copy_nt(s, d, len),
                        }
                    });
                }
            });
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("flags={flags} mode={mode} nt={nt}: {:.1} ms -> {:.2} GB/s", ms, total as f64 / 1e9 / (ms / 1e3));
        }
        let _ = be.free(p);
    }
    println!("acc={acc:x}");
}
