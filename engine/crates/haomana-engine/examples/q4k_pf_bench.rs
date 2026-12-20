//! Q4_K GEMV kernel variants on a 16 GiB anon buffer, streaming 40 layers x 14
//! experts (chunk 64). Compare current 2-row kernel vs prefetch / 4-row.
use haomana_engine::cpu_gemv::{self, Q8Vec};
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::time::Instant;

#[inline]
fn fp16_to_f32(h: u16) -> f32 {
    haomana_gguf::dequant::fp16_to_f32(h)
}
#[inline(always)]
unsafe fn gsm(j: usize, q: *const u8) -> (u8, u8) {
    if j < 4 {
        ((*q.add(j) & 63), (*q.add(j + 4) & 63))
    } else {
        (
            (*q.add(j + 4) & 15) | ((*q.add(j - 4) >> 6) << 4),
            (*q.add(j + 4) >> 4) | ((*q.add(j) >> 6) << 4),
        )
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}

/// 2-row with software prefetch of the next block (both rows).
#[inline(always)]
unsafe fn dot2_pf(w0: *const u8, w1: *const u8, q: &Q8Vec) -> (f32, f32) {
    let nb = q.q.len() / 256;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi8(0x0f);
    let qbase = q.q.as_ptr();
    let sbase = q.scale.as_ptr();
    let sumbase = q.sum.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut total0 = 0f32;
    let mut total1 = 0f32;
    for blk in 0..nb {
        if blk + 1 < nb {
            let p0 = w0.add((blk + 1) * 144) as *const i8;
            let p1 = w1.add((blk + 1) * 144) as *const i8;
            _mm_prefetch(p0, _MM_HINT_T0);
            _mm_prefetch(p0.add(64), _MM_HINT_T0);
            _mm_prefetch(p0.add(128), _MM_HINT_T0);
            _mm_prefetch(p1, _MM_HINT_T0);
            _mm_prefetch(p1.add(64), _MM_HINT_T0);
            _mm_prefetch(p1.add(128), _MM_HINT_T0);
        }
        let b0 = w0.add(blk * 144);
        let b1 = w1.add(blk * 144);
        let d0 = fp16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
        let dmin0 = fp16_to_f32(u16::from_le_bytes([*b0.add(2), *b0.add(3)]));
        let d1 = fp16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
        let dmin1 = fp16_to_f32(u16::from_le_bytes([*b1.add(2), *b1.add(3)]));
        let scales0 = b0.add(4);
        let scales1 = b1.add(4);
        for g in 0..4 {
            let (s0a, m0a) = gsm(2 * g, scales0);
            let (s0b, m0b) = gsm(2 * g + 1, scales0);
            let (s1a, m1a) = gsm(2 * g, scales1);
            let (s1b, m1b) = gsm(2 * g + 1, scales1);
            let dl0a = d0 * s0a as f32;
            let ml0a = dmin0 * m0a as f32;
            let dl0b = d0 * s0b as f32;
            let ml0b = dmin0 * m0b as f32;
            let dl1a = d1 * s1a as f32;
            let ml1a = dmin1 * m1a as f32;
            let dl1b = d1 * s1b as f32;
            let ml1b = dmin1 * m1b as f32;
            let qv0 = _mm256_loadu_si256(b0.add(16 + 32 * g) as *const __m256i);
            let qv1 = _mm256_loadu_si256(b1.add(16 + 32 * g) as *const __m256i);
            let g0 = blk * 8 + 2 * g;
            let g1 = g0 + 1;
            let xq0 = _mm256_loadu_si256(qbase.add(g0 * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(qbase.add(g1 * 32) as *const __m256i);
            let sc_g0 = *sbase.add(g0);
            let sc_g1 = *sbase.add(g1);
            let sum_g0 = *sumbase.add(g0);
            let sum_g1 = *sumbase.add(g1);

            let lo0 = _mm256_and_si256(qv0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(qv0, 4), mask);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, xq0), ones);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, xq1), ones);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dl0a * sc_g0), acc0);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dl0b * sc_g1), acc0);
            total0 -= ml0a * sum_g0 + ml0b * sum_g1;

            let lo1 = _mm256_and_si256(qv1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(qv1, 4), mask);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, xq0), ones);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, xq1), ones);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dl1a * sc_g0), acc1);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dl1b * sc_g1), acc1);
            total1 -= ml1a * sum_g0 + ml1b * sum_g1;
        }
    }
    (total0 + hsum256(acc0), total1 + hsum256(acc1))
}

fn main() {
    let ff = 512usize;
    let n = 2048usize;
    let grb = 1088usize;
    let gb = ff * grb;
    let db = n * 288;
    let sb = 2 * gb + db;
    let nslots = 40 * 256;
    let total = nslots * sb;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(total).expect("reserve");
    buf.resize(total, 0u8);
    {
        let p = buf.as_mut_ptr() as usize;
        let fill = |slot: usize| unsafe {
            let d = (p + slot * sb) as *mut u8;
            let mut r = slot.wrapping_mul(2654435761) as u64 | 1;
            let mut o = 2 * gb;
            while o + 144 <= sb {
                *d.add(o) = 0x00; *d.add(o + 1) = 0x20; *d.add(o + 2) = 0x00; *d.add(o + 3) = 0x20;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..16 { *d.add(o + j) = 0x11; }
                for j in 16..144 { *d.add(o + j) = (r >> 33) as u8; }
                o += 144;
            }
        };
        (0..nslots).into_par_iter().for_each(|s| fill(s));
    }
    let base = buf.as_ptr() as usize;
    let xs: Vec<Vec<f32>> = (0..1).map(|t| (0..n).map(|i| ((i + t * 17) as f32 * 0.0013).sin()).collect()).collect();
    let xqs: Vec<Q8Vec> = xs.iter().map(|x| cpu_gemv::quantize_q8(x)).collect();
    let nu = 14usize;
    for (name, variant) in [("cur", 0u32), ("pf", 1)] {
        let reps = 3;
        let mut tot = 0f64;
        let mut sink = 0f64;
        for rep in 0..reps {
            let t0 = Instant::now();
            for layer in 0..40usize {
                let seed = rep * 131 + layer * 17;
                let slots: Vec<usize> = (0..nu).map(|u| layer * 256 + (u * 37 + seed) % 256).collect();
                let dchunk = 64usize;
                let dcp = n / dchunk;
                let mut dn = vec![0f32; nu * n];
                let dnb = dn.as_mut_ptr() as usize;
                (0..nu * dcp).into_par_iter().for_each(|ci| {
                    let u = ci / dcp;
                    let r0 = (ci % dcp) * dchunk;
                    let sp = base + slots[u] * sb + 2 * gb + r0 * 288;
                    let idx = u * n + r0;
                    let out = unsafe { std::slice::from_raw_parts_mut((dnb as *mut f32).add(idx), dchunk) };
                    if variant == 0 {
                        let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, dchunk * 288) };
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, &xqs[0], out);
                    } else {
                        unsafe {
                            let mut r = 0;
                            while r + 2 <= dchunk {
                                let (a0, a1) = dot2_pf((sp + r * 288) as *const u8, (sp + (r + 1) * 288) as *const u8, &xqs[0]);
                                out[r] = a0; out[r + 1] = a1;
                                r += 2;
                            }
                        }
                    }
                });
                sink += dn[0] as f64;
            }
            tot += t0.elapsed().as_secs_f64() * 1e3;
        }
        let ms = tot / reps as f64;
        let bytes = 40.0 * nu as f64 * db as f64;
        println!("{name:4}: 40 layers {ms:6.1} ms -> {:.1} GB/s ({sink:.1})", bytes / 1e6 / ms);
    }
}
