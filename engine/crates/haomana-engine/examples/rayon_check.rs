use rayon::prelude::*;
use std::time::Instant;
fn main() {
    println!("threads={}", rayon::current_num_threads());
    let t = Instant::now();
    let s: u64 = (0..16_000_000u64).into_par_iter().map(|i| (i * 2654435761u64) >> 32).sum();
    println!("par sum {} in {:.2}ms", s, t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let mut s2 = 0u64;
    for i in 0..16_000_000u64 { s2 += (i * 2654435761u64) >> 32; }
    println!("ser sum {} in {:.2}ms", s2, t.elapsed().as_secs_f64() * 1e3);
}
