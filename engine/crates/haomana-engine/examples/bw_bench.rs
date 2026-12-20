use std::time::Instant;
fn main() {
    let n = 512usize * 1024 * 1024; // 512 MB
    let a: Vec<u8> = (0..n).map(|i| (i & 0xff) as u8).collect();
    for nt in [1usize, 2, 4, 8, 16] {
        let chunk = n / nt;
        let t = Instant::now();
        let mut sums = vec![0u64; nt];
        std::thread::scope(|s| {
            for (ti, out) in sums.iter_mut().enumerate() {
                let sl = &a[ti * chunk..(ti + 1) * chunk];
                s.spawn(move || {
                    let mut acc = 0u64;
                    let mut i = 0;
                    while i + 64 <= sl.len() {
                        // 4x unrolled 16-byte reads
                        let p = sl.as_ptr();
                        unsafe {
                            let v0 = (p.add(i) as *const u64).read_unaligned();
                            let v1 = (p.add(i + 8) as *const u64).read_unaligned();
                            let v2 = (p.add(i + 16) as *const u64).read_unaligned();
                            let v3 = (p.add(i + 24) as *const u64).read_unaligned();
                            let v4 = (p.add(i + 32) as *const u64).read_unaligned();
                            let v5 = (p.add(i + 40) as *const u64).read_unaligned();
                            let v6 = (p.add(i + 48) as *const u64).read_unaligned();
                            let v7 = (p.add(i + 56) as *const u64).read_unaligned();
                            acc = acc.wrapping_add(v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ v6 ^ v7);
                        }
                        i += 64;
                    }
                    *out = acc;
                });
            }
        });
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let gbs = (n as f64) / 1e9 / (ms / 1e3);
        println!("threads={nt} ms={ms:.1} GB/s={gbs:.1} sum={}", sums.iter().sum::<u64>());
    }
}
