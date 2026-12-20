//! Experiment: CPU GEMV kernels with prefetch + 4-row Q4_K for the verify
//! miss path. 40 layers x 14 unique experts, streaming from a 16 GiB anon
//! buffer (DRAM) and from 64 experts (cache-hot) to separate compute/memory.
use haomana_engine::cpu_gemv::{self, Q8Vec};
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::time::Instant;

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}
#[inline]
fn fp16_to_f32(h: u16) -> f32 {
    haomana_gguf::dequant::fp16_to_f32(h)
}

#[inline(always)]
unsafe fn dot4_iq4_prefetch(w0: *const u8, w1: *const u8, w2: *const u8, w3: *const u8, q: &Q8Vec, pf: bool) -> (f32, f32, f32, f32) {
    let nb = q.q.len() / 256;
    let kv = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    let mask = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let qbase = q.q.as_ptr();
    let sbase = q.scale.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let wp = [w0, w1, w2, w3];
    for blk in 0..nb {
        let mut dl = [[0f32; 8]; 4];
        for r in 0..4 {
            let p = wp[r].add(blk * 136);
            let d = fp16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
            let sh = u16::from_le_bytes([*p.add(2), *p.add(3)]);
            let sl = p.add(4);
            for ib in 0..8 {
                let ls = (((*sl.add(ib >> 1) >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                dl[r][ib] = d * (ls - 32) as f32;
            }
        }
        for ib in 0..8 {
            let g = blk * 8 + ib;
            let xq = _mm256_loadu_si256(qbase.add(g * 32) as *const __m256i);
            let sc = *sbase.add(g);
            let mut acc = [acc0, acc1, acc2, acc3];
            for r in 0..4 {
                let p = wp[r].add(blk * 136 + 8 + 16 * ib);
                let q16 = _mm_loadu_si128(p as *const __m128i);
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
            acc0 = acc[0]; acc1 = acc[1]; acc2 = acc[2]; acc3 = acc[3];
        }
        if pf && blk + 1 < nb {
            for r in 0..4 {
                let p = wp[r].add((blk + 1) * 136) as *const i8;
                _mm_prefetch(p, _MM_HINT_T0);
                _mm_prefetch(p.add(64), _MM_HINT_T0);
            }
        }
    }
    (hsum256(acc0), hsum256(acc1), hsum256(acc2), hsum256(acc3))
}

#[inline(always)]
unsafe fn dot4_q4k(w0: *const u8, w1: *const u8, w2: *const u8, w3: *const u8, q: &Q8Vec) -> (f32, f32, f32, f32) {
    let nb = q.q.len() / 256;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi8(0x0f);
    let qbase = q.q.as_ptr();
    let sbase = q.scale.as_ptr();
    let sumbase = q.sum.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut tot = [0f32; 4];
    let wp = [w0, w1, w2, w3];
    for blk in 0..nb {
        for g in 0..4 {
            let g0 = blk * 8 + 2 * g;
            let g1 = g0 + 1;
            let xq0 = _mm256_loadu_si256(qbase.add(g0 * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(qbase.add(g1 * 32) as *const __m256i);
            let sc0 = *sbase.add(g0);
            let sc1 = *sbase.add(g1);
            let su0 = *sumbase.add(g0);
            let su1 = *sumbase.add(g1);
            let mut acc = [acc0, acc1, acc2, acc3];
            for r in 0..4 {
                let p = wp[r].add(blk * 144);
                let d = fp16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                let dmin = fp16_to_f32(u16::from_le_bytes([*p.add(2), *p.add(3)]));
                let scales = p.add(4);
                let (sca, ma) = if 2 * g < 4 {
                    ((*scales.add(2 * g) & 63) as f32, (*scales.add(2 * g + 4) & 63) as f32)
                } else {
                    (
                        (((*scales.add(2 * g + 4) & 15) | ((*scales.add(2 * g - 4) >> 6) << 4)) as f32),
                        (((*scales.add(2 * g + 4) >> 4) | ((*scales.add(2 * g) >> 6) << 4)) as f32),
                    )
                };
                let (scb, mb) = if 2 * g + 1 < 4 {
                    ((*scales.add(2 * g + 1) & 63) as f32, (*scales.add(2 * g + 5) & 63) as f32)
                } else {
                    (
                        (((*scales.add(2 * g + 5) & 15) | ((*scales.add(2 * g - 3) >> 6) << 4)) as f32),
                        (((*scales.add(2 * g + 5) >> 4) | ((*scales.add(2 * g + 1) >> 6) << 4)) as f32),
                    )
                };
                let dl0 = d * sca;
                let dl1 = d * scb;
                let ml0 = dmin * ma;
                let ml1 = dmin * mb;
                let qv = _mm256_loadu_si256(p.add(16 + 32 * g) as *const __m256i);
                let lo = _mm256_and_si256(qv, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xq0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xq1), ones);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(dl0 * sc0), acc[r]);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(dl1 * sc1), acc[r]);
                tot[r] -= ml0 * su0 + ml1 * su1;
            }
            acc0 = acc[0]; acc1 = acc[1]; acc2 = acc[2]; acc3 = acc[3];
        }
    }
    (tot[0] + hsum256(acc0), tot[1] + hsum256(acc1), tot[2] + hsum256(acc2), tot[3] + hsum256(acc3))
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
            let mut o = 0usize;
            while o + 136 <= 2 * gb {
                *d.add(o) = 0x00; *d.add(o + 1) = 0x20; *d.add(o + 2) = 0x55; *d.add(o + 3) = 0x55;
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                for j in 4..8 { *d.add(o + j) = 0x11; }
                for j in 8..136 { *d.add(o + j) = (r >> 33) as u8; }
                o += 136;
            }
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
    let xs: Vec<Vec<f32>> = (0..3).map(|t| (0..n).map(|i| ((i + t * 17) as f32 * 0.0013).sin()).collect()).collect();
    let xqs: Vec<Q8Vec> = xs.iter().map(|x| cpu_gemv::quantize_q8(x)).collect();
    let nu = 14usize;
    for (name, mode) in [("base", 0u32), ("pf", 1), ("q4k4", 2)] {
        let reps = 3;
        let mut tot = 0f64;
        let mut sink = 0f64;
        for rep in 0..reps {
            let t0 = Instant::now();
            for layer in 0..40usize {
                let seed = rep * 131 + layer * 17;
                let slots: Vec<usize> = (0..nu).map(|u| layer * 256 + (u * 37 + seed) % 256).collect();
                let chunk = 64usize;
                let gcp = ff / chunk;
                let mut gu = vec![0f32; nu * 2 * ff];
                let gub = gu.as_mut_ptr() as usize;
                (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                    let u = ci / (2 * gcp);
                    let rem = ci % (2 * gcp);
                    let mat = rem / gcp;
                    let r0 = (rem % gcp) * chunk;
                    let sp = base + slots[u] * sb + mat * gb + r0 * grb;
                    let nrows = chunk;
                    let idx = u * 2 * ff + mat * ff + r0;
                    let out = unsafe { std::slice::from_raw_parts_mut((gub as *mut f32).add(idx), nrows) };
                    match mode {
                        0 => {
                            let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, nrows * grb) };
                            cpu_gemv::gemv_iq4_xs_q8(slice, nrows, &xqs[0], out);
                        }
                        1 => unsafe {
                            let mut r = 0;
                            while r + 4 <= nrows {
                                let (a0, a1, a2, a3) = dot4_iq4_prefetch(
                                    (sp + r * grb) as *const u8, (sp + (r + 1) * grb) as *const u8,
                                    (sp + (r + 2) * grb) as *const u8, (sp + (r + 3) * grb) as *const u8,
                                    &xqs[0], true);
                                out[r] = a0; out[r + 1] = a1; out[r + 2] = a2; out[r + 3] = a3;
                                r += 4;
                            }
                        },
                        _ => {
                            let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, nrows * grb) };
                            cpu_gemv::gemv_iq4_xs_q8(slice, nrows, &xqs[0], out);
                        }
                    }
                });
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
                    if mode == 2 {
                        unsafe {
                            let mut r = 0;
                            let nrows = dchunk;
                            while r + 4 <= nrows {
                                let (a0, a1, a2, a3) = dot4_q4k(
                                    (sp + r * 288) as *const u8, (sp + (r + 1) * 288) as *const u8,
                                    (sp + (r + 2) * 288) as *const u8, (sp + (r + 3) * 288) as *const u8,
                                    &xqs[0]);
                                out[r] = a0; out[r + 1] = a1; out[r + 2] = a2; out[r + 3] = a3;
                                r += 4;
                            }
                        }
                    } else {
                        let slice = unsafe { std::slice::from_raw_parts(sp as *const u8, dchunk * 288) };
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, &xqs[0], out);
                    }
                });
                sink += gu[0] as f64 + dn[0] as f64;
            }
            tot += t0.elapsed().as_secs_f64() * 1e3;
        }
        let ms = tot / reps as f64;
        let bytes = 40.0 * nu as f64 * sb as f64;
        println!("{name:6}: 40 layers {ms:6.1} ms -> {:.1} GB/s ({sink:.1})", bytes / 1e6 / ms);
    }
}
