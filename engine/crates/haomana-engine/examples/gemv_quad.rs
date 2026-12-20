//! Prototype: 4-row AVX2 IQ4_XS dot vs existing dot2 single-thread throughput.
use haomana_engine::cpu_gemv;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
mod q4 {
    use haomana_engine::cpu_gemv::{self, Q8Vec};
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn fp16(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let man = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if man == 0 { sign << 31 } else {
                let mut e = 127 - 15 + 1;
                let mut m = man;
                while m & 0x400 == 0 { m <<= 1; e -= 1; }
                (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
            }
        } else if exp == 31 {
            (sign << 31) | 0x7f800000 | (man << 13)
        } else {
            (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
        };
        f32::from_bits(bits)
    }

    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    }

    // 4 rows at once, IQ4_XS, same arithmetic order per row as dot_iq4_xs_row_q8_avx2.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4(w0: *const u8, w1: *const u8, w2: *const u8, w3: *const u8, q: &Q8Vec) -> (f32, f32, f32, f32) {
        let nb = q.q.len() / 256;
        let kv = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
        let mask = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let qbase = q.q.as_ptr();
        let sbase = q.scale.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let wp = [w0, w1, w2, w3];
        for blk in 0..nb {
            // per-row header decode
            let mut dl = [[0f32; 8]; 4];
            for r in 0..4 {
                let b = wp[r].add(blk * 136);
                let d = fp16(u16::from_le_bytes([*b, *b.add(1)]));
                let sh = u16::from_le_bytes([*b.add(2), *b.add(3)]);
                let sl = b.add(4);
                for ib in 0..8 {
                    let ls = (((*sl.add(ib >> 1) >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    dl[r][ib] = d * (ls - 32) as f32;
                }
            }
            for ib in 0..8 {
                let g = blk * 8 + ib;
                let xq = _mm256_loadu_si256(qbase.add(g * 32) as *const __m256i);
                let sc = *sbase.add(g);
                let mut acc = [a0, a1, a2, a3];
                for r in 0..4 {
                    let b = wp[r].add(blk * 136);
                    let q16 = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
                    let lo = _mm_and_si128(q16, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                    let lv = _mm_shuffle_epi8(kv, lo);
                    let hv = _mm_shuffle_epi8(kv, hi);
                    let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                    let aw = _mm256_abs_epi8(wv);
                    let sx = _mm256_sign_epi8(xq, wv);
                    let p16 = _mm256_maddubs_epi16(aw, sx);
                    let p32 = _mm256_madd_epi16(p16, ones);
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dl[r][ib] * sc), acc[r]);
                }
                a0 = acc[0]; a1 = acc[1]; a2 = acc[2]; a3 = acc[3];
            }
        }
        (hsum(a0), hsum(a1), hsum(a2), hsum(a3))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_quad(w: &[u8], nrows: usize, q: &Q8Vec, out: &mut [f32]) {
        let rb = q.q.len() / 256 * 136;
        let wp = w.as_ptr();
        let mut r = 0usize;
        while r + 3 < nrows {
            let (a, b, c, d) = dot4(wp.add(r * rb), wp.add((r + 1) * rb), wp.add((r + 2) * rb), wp.add((r + 3) * rb), q);
            out[r] = a; out[r + 1] = b; out[r + 2] = c; out[r + 3] = d;
            r += 4;
        }
        while r < nrows {
            out[r] = cpu_gemv::dot_iq4_xs_row_q8(&w[r * rb..(r + 1) * rb], q);
            r += 1;
        }
    }
}

fn main() {
    let nrows = 512usize;
    let k = 2048usize;
    let rb = k / 256 * 136;
    let mut w = vec![0u8; rb * nrows];
    for blk in 0..w.len() / 136 {
        let b = &mut w[blk * 136..(blk + 1) * 136];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1234u16.to_le_bytes());
        for v in b[8..].iter_mut() { *v = (blk as u8).wrapping_mul(31).wrapping_add(7); }
    }
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.001).sin()).collect();
    let xq = cpu_gemv::quantize_q8(&x);
    let mut o1 = vec![0f32; nrows];
    let mut o2 = vec![0f32; nrows];
    let reps = 3000;
    let t = Instant::now();
    for _ in 0..reps { cpu_gemv::gemv_iq4_xs_q8(&w, nrows, &xq, &mut o1); }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("dot2   : {:.1} ms -> {:.2} GB/s (out {:.4})", ms, (rb * nrows * reps) as f64 / 1e9 / (ms / 1e3), o1[0]);
    let t = Instant::now();
    for _ in 0..reps { unsafe { q4::gemv_quad(&w, nrows, &xq, &mut o2); } }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let maxdiff = o1.iter().zip(o2.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("quad   : {:.1} ms -> {:.2} GB/s (out {:.4}, maxdiff {:.2e})", ms, (rb * nrows * reps) as f64 / 1e9 / (ms / 1e3), o2[0], maxdiff);
}
