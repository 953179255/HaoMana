//! Compare reading 557KB slices from mmap vs an anonymous buffer vs one contiguous run.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "G:/AI/strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into());
    let path = path.as_str();
    let g = Gguf::open(path).expect("open");
    let layers = 40usize;
    let ff = 512usize;
    let mut gates = Vec::new();
    for l in 0..layers {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
    }
    let n = 2048usize;
    // copy 7 experts per layer (one contiguous 557KB slice per expert) into an anon buffer
    let mut anon = vec![0u8; layers * 7 * ff * gates[0].row_bytes];
    let mut off = 0usize;
    let mut slices_meta = Vec::new();
    for l in 0..layers {
        for e in 0..7 {
            let s = gates[l].rows_bytes(e * ff, ff);
            anon[off..off + s.len()].copy_from_slice(s);
            slices_meta.push((off, s.len()));
            off += s.len();
        }
    }
    let bytes = off;

    fn read_u64(ptr: *const u8, len: usize) -> u64 {
        let mut acc = 0u64;
        let mut i = 0usize;
        while i + 64 <= len {
            unsafe {
                let p = ptr.add(i);
                let v0 = (p as *const u64).read_unaligned();
                let v1 = (p.add(8) as *const u64).read_unaligned();
                let v2 = (p.add(16) as *const u64).read_unaligned();
                let v3 = (p.add(24) as *const u64).read_unaligned();
                let v4 = (p.add(32) as *const u64).read_unaligned();
                let v5 = (p.add(40) as *const u64).read_unaligned();
                let v6 = (p.add(48) as *const u64).read_unaligned();
                let v7 = (p.add(56) as *const u64).read_unaligned();
                acc ^= v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ v6 ^ v7;
            }
            i += 64;
        }
        acc
    }

    for (name, mode) in [("mmap", 0), ("anon", 1), ("contig", 2)] {
        let mut times = Vec::new();
        let mut total = 0u64;
        for _ in 0..8 {
            let t = Instant::now();
            let s: u64 = if mode == 2 {
                // one contiguous read split in 16 chunks
                let chunk = bytes / 16;
                (0..16usize)
                    .into_par_iter()
                    .map(|c| read_u64(unsafe { anon.as_ptr().add(c * chunk) }, chunk))
                    .sum()
            } else if mode == 1 {
                slices_meta
                    .par_iter()
                    .map(|&(o, l)| read_u64(unsafe { anon.as_ptr().add(o) }, l))
                    .sum()
            } else {
                (0..layers * 7)
                    .into_par_iter()
                    .map(|i| {
                        let l = i / 7;
                        let e = i % 7;
                        let s = gates[l].rows_bytes(e * ff, ff);
                        read_u64(s.as_ptr(), s.len())
                    })
                    .sum()
            };
            total ^= s;
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[4];
        println!("{name}: med={:.2}ms -> {:.1} GB/s (xor={total})", med, bytes as f64 / 1e9 / (med / 1e3));
    }
    // sequential single-threaded contiguous 512MB
    let big = vec![1u8; 512 * 1024 * 1024];
    for t in [1usize, 4, 8, 16] {
        let t0 = Instant::now();
        let chunk = big.len() / t;
        let s: u64 = (0..t)
            .into_par_iter()
            .map(|c| read_u64(unsafe { big.as_ptr().add(c * chunk) }, chunk))
            .sum();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("bigvec threads={t}: {ms:.1}ms -> {:.1} GB/s (xor={s})", big.len() as f64 / 1e9 / (ms / 1e3));
    }
    let _ = n;
}
