//! Compare streaming read bandwidth of expert slices from the GGUF mmap vs an
//! anonymous RAM copy (same slices), per repetition.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let ff = 512usize;
    let n = 2048usize;
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for l in 0..40 {
        gates.push(Weight::new(&g, &format!("blk.{l}.ffn_gate_exps.weight")).unwrap());
        ups.push(Weight::new(&g, &format!("blk.{l}.ffn_up_exps.weight")).unwrap());
        downs.push(Weight::new(&g, &format!("blk.{l}.ffn_down_exps.weight")).unwrap());
    }
    let nu = 14usize;
    let bytes = 40.0 * nu as f64 * (2.0 * ff as f64 * 1088.0 + n as f64 * 288.0);
    // collect slices for fixed seed
    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut src_slices: Vec<&[u8]> = Vec::new();
    for layer in 0..40usize {
        for u in 0..nu {
            let e = (u * 67 + layer * 29) % 256;
            for w in [&gates[layer], &ups[layer]] {
                let s = w.rows_bytes(e * ff, ff);
                src_slices.push(s);
                parts.push((s.as_ptr() as usize, s.len()));
            }
            let s = downs[layer].rows_bytes(e * n, n);
            src_slices.push(s);
            parts.push((s.as_ptr() as usize, s.len()));
        }
    }
    println!("slices={} bytes={:.1} MiB", parts.len(), bytes / 1048576.0);
    let scan = |ranges: &[(usize, usize)]| -> u64 {
        ranges.par_iter().map(|&(p, len)| {
            let mut s = 0u64;
            let mut i = 0usize;
            while i + 64 <= len {
                unsafe {
                    s ^= ((p + i) as *const u64).read_unaligned();
                    s ^= ((p + i + 32) as *const u64).read_unaligned();
                }
                i += 64;
            }
            s
        }).sum()
    };
    for rep in 0..4 {
        let t = Instant::now();
        let a = scan(&parts);
        println!("mmap rep{rep}: {:.1} ms -> {:.1} GB/s (acc {a:x})", t.elapsed().as_secs_f64() * 1e3, bytes / 1e9 / t.elapsed().as_secs_f64());
    }
    // anon copy (multi-threaded copy in chunks)
    let t = Instant::now();
    let mut anon: Vec<u8> = Vec::new();
    let total: usize = src_slices.iter().map(|s| s.len()).sum();
    anon.try_reserve_exact(total).unwrap();
    anon.resize(total, 0u8);
    let base = anon.as_mut_ptr() as usize;
    {
        let mut offs = Vec::with_capacity(src_slices.len());
        let mut o = 0usize;
        for s in src_slices.iter() {
            offs.push((o, s.len()));
            o += s.len();
        }
        offs.par_iter().zip(src_slices.par_iter()).for_each(|(&(o, l), s)| unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), (base + o) as *mut u8, l);
        });
    }
    println!("anon copy: {:.1} ms ({:.1} GB/s)", t.elapsed().as_secs_f64() * 1e3, total as f64 / 1e9 / t.elapsed().as_secs_f64());
    let anon_parts: Vec<(usize, usize)> = {
        let mut v = Vec::with_capacity(src_slices.len());
        let mut o = 0usize;
        for s in src_slices.iter() {
            v.push((base + o, s.len()));
            o += s.len();
        }
        v
    };
    for rep in 0..3 {
        let t = Instant::now();
        let a = scan(&anon_parts);
        println!("anon rep{rep}: {:.1} ms -> {:.1} GB/s (acc {a:x})", t.elapsed().as_secs_f64() * 1e3, bytes / 1e9 / t.elapsed().as_secs_f64());
    }
    // single-threaded per-slice: one slice at a time on 16 threads over 64KB pieces?
    // also test one contiguous run of the same size from mmap (first 908 MiB of file region)
    let one = gates[0].rows_bytes(0, gates[0].nrows);
    println!("gate tensor bytes={:.1} MiB contiguous", one.len() as f64 / 1048576.0);
    for rep in 0..2 {
        let t = Instant::now();
        let len = one.len();
        let nt = 16usize;
        let a: u64 = (0..nt).into_par_iter().map(|ti| {
            let a0 = one.as_ptr() as usize + (len / nt) * ti;
            let l = if ti == nt - 1 { len - (len / nt) * ti } else { len / nt };
            let mut s = 0u64;
            let mut i = 0usize;
            while i + 64 <= l {
                unsafe {
                    s ^= ((a0 + i) as *const u64).read_unaligned();
                    s ^= ((a0 + i + 32) as *const u64).read_unaligned();
                }
                i += 64;
            }
            s
        }).sum();
        println!("contig mmap tensor rep{rep}: {:.1} ms -> {:.1} GB/s (acc {a:x})", t.elapsed().as_secs_f64() * 1e3, len as f64 / 1e9 / t.elapsed().as_secs_f64());
    }
}
