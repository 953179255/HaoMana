//! CPU GEMV kernels for MoE experts that are not resident in the VRAM cache
//! (P2): IQ4_XS for `ffn_gate_exps` / `ffn_up_exps` and Q4_K for
//! `ffn_down_exps`. Hand-written x86_64 AVX2+FMA intrinsics with a scalar
//! fallback; the block layouts follow `haomana_gguf::dequant` exactly.

use haomana_gguf::dequant;

#[inline]
fn fp16_to_f32(h: u16) -> f32 {
    dequant::fp16_to_f32(h)
}

#[inline]
fn read_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// ------------------------------------------------------------------ scalar

fn dot_iq4_xs_row_scalar(w: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    let mut acc = 0f32;
    for blk in 0..k / 256 {
        let b = &w[blk * 136..(blk + 1) * 136];
        let d = fp16_to_f32(read_u16(b));
        let sh = read_u16(&b[2..]);
        let sl = &b[4..8];
        let qs = &b[8..136];
        let xb = &x[blk * 256..(blk + 1) * 256];
        for ib in 0..8 {
            let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
                | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let mut s = 0f32;
            for j in 0..16 {
                let q = qs[16 * ib + j];
                s += dequant::KVALUES_IQ4NL[(q & 15) as usize] as f32 * xb[32 * ib + j];
                s += dequant::KVALUES_IQ4NL[(q >> 4) as usize] as f32 * xb[32 * ib + 16 + j];
            }
            acc += dl * s;
        }
    }
    acc
}

fn dot_q4_k_row_scalar(w: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    let mut acc = 0f32;
    for blk in 0..k / 256 {
        let b = &w[blk * 144..(blk + 1) * 144];
        let d = fp16_to_f32(read_u16(b));
        let dmin = fp16_to_f32(read_u16(&b[2..]));
        let scales = &b[4..16];
        let qs = &b[16..144];
        let xb = &x[blk * 256..(blk + 1) * 256];
        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let dl0 = d * sc0 as f32;
            let ml0 = dmin * m0 as f32;
            let dl1 = d * sc1 as f32;
            let ml1 = dmin * m1 as f32;
            let mut s0 = 0f32;
            let mut s1 = 0f32;
            for l in 0..32 {
                let byte = qs[32 * g + l];
                s0 += (dl0 * (byte & 15) as f32 - ml0) * xb[64 * g + l];
                s1 += (dl1 * (byte >> 4) as f32 - ml1) * xb[64 * g + 32 + l];
            }
            acc += s0 + s1;
        }
    }
    acc
}

// ------------------------------------------------------------------ AVX2

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_xs_row_avx2(w: &[u8], x: &[f32]) -> f32 {
        let k = x.len();
        // KVALUES_IQ4NL as i8 in both 128-bit halves for pshufb
        let kv = _mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
        let mask = _mm_set1_epi8(0x0f);
        let mut total = 0f32;
        for blk in 0..k / 256 {
            let b = &w[blk * 136..(blk + 1) * 136];
            let d = fp16_to_f32(read_u16(b));
            let sh = read_u16(&b[2..]);
            let sl = &b[4..8];
            let qs = &b[8..136];
            let xb = &x[blk * 256..(blk + 1) * 256];
            for ib in 0..8 {
                let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                let q = _mm_loadu_si128(qs.as_ptr().add(16 * ib) as *const __m128i);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let lv = _mm_shuffle_epi8(kv, lo);
                let hv = _mm_shuffle_epi8(kv, hi);
                let xp = xb.as_ptr().add(32 * ib);
                let xp2 = xb.as_ptr().add(32 * ib + 16);
                let mut acc = _mm256_setzero_ps();
                // low nibbles -> x[0..16]
                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv));
                acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp), acc);
                let lv_hi = _mm_srli_si128(lv, 8);
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv_hi));
                acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(8)), acc);
                // high nibbles -> x[16..32]
                let g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv));
                acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp2), acc);
                let hv_hi = _mm_srli_si128(hv, 8);
                let g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv_hi));
                acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xp2.add(8)), acc);
                total += dl * hsum256(acc);
            }
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_k_row_avx2(w: &[u8], x: &[f32]) -> f32 {
        let k = x.len();
        let mask = _mm_set1_epi8(0x0f);
        let mut total = 0f32;
        for blk in 0..k / 256 {
            let b = &w[blk * 144..(blk + 1) * 144];
            let d = fp16_to_f32(read_u16(b));
            let dmin = fp16_to_f32(read_u16(&b[2..]));
            let scales = &b[4..16];
            let qs = &b[16..144];
            let xb = &x[blk * 256..(blk + 1) * 256];
            for g in 0..4 {
                let (sc0, m0) = get_scale_min_k4(2 * g, scales);
                let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
                let dl0 = d * sc0 as f32;
                let ml0 = dmin * m0 as f32;
                let dl1 = d * sc1 as f32;
                let ml1 = dmin * m1 as f32;
                let q = _mm256_loadu_si256(qs.as_ptr().add(32 * g) as *const __m256i);
                let lo = _mm256_and_si256(q, _mm256_set1_epi8(0x0f));
                let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), _mm256_set1_epi8(0x0f));
                let vdl0 = _mm256_set1_ps(dl0);
                let vml0 = _mm256_set1_ps(-ml0);
                let vdl1 = _mm256_set1_ps(dl1);
                let vml1 = _mm256_set1_ps(-ml1);
                let xlo = xb.as_ptr().add(64 * g);
                let xhi = xb.as_ptr().add(64 * g + 32);
                let mut acc = _mm256_setzero_ps();
                // process 32 low elements then 32 high elements in 4x8 chunks
                let lo_lo = _mm256_castsi256_si128(lo);
                let lo_hi = _mm256_extracti128_si256(lo, 1);
                let q0 = _mm256_cvtepu8_epi32(lo_lo);
                let q1 = _mm256_cvtepu8_epi32(_mm_srli_si128(lo_lo, 8));
                let q2 = _mm256_cvtepu8_epi32(lo_hi);
                let q3 = _mm256_cvtepu8_epi32(_mm_srli_si128(lo_hi, 8));
                for (i, qv) in [q0, q1, q2, q3].iter().enumerate() {
                    let xv = _mm256_loadu_ps(xlo.add(8 * i));
                    let qf = _mm256_cvtepi32_ps(*qv);
                    acc = _mm256_fmadd_ps(_mm256_fmadd_ps(qf, vdl0, vml0), xv, acc);
                }
                let hi_lo = _mm256_castsi256_si128(hi);
                let hi_hi = _mm256_extracti128_si256(hi, 1);
                let q0 = _mm256_cvtepu8_epi32(hi_lo);
                let q1 = _mm256_cvtepu8_epi32(_mm_srli_si128(hi_lo, 8));
                let q2 = _mm256_cvtepu8_epi32(hi_hi);
                let q3 = _mm256_cvtepu8_epi32(_mm_srli_si128(hi_hi, 8));
                for (i, qv) in [q0, q1, q2, q3].iter().enumerate() {
                    let xv = _mm256_loadu_ps(xhi.add(8 * i));
                    let qf = _mm256_cvtepi32_ps(*qv);
                    acc = _mm256_fmadd_ps(_mm256_fmadd_ps(qf, vdl1, vml1), xv, acc);
                }
                total += hsum256(acc);
            }
        }
        total
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dot product of one IQ4_XS row (`w.len() == x.len()/256*136`) with `x`.
#[inline]
pub fn dot_iq4_xs_row(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::dot_iq4_xs_row_avx2(w, x) };
        }
    }
    dot_iq4_xs_row_scalar(w, x)
}

/// Dot product of one Q4_K row (`w.len() == x.len()/256*144`) with `x`.
#[inline]
pub fn dot_q4_k_row(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::dot_q4_k_row_avx2(w, x) };
        }
    }
    dot_q4_k_row_scalar(w, x)
}

// ------------------------------------------------------------------ GEMV APIs

pub fn gemv_iq4_xs_avx2(w: &[u8], x: &[f32], out: &mut [f32], nrows: usize, k: usize) {
    let rb = k / 256 * 136;
    for r in 0..nrows {
        out[r] = dot_iq4_xs_row(&w[r * rb..(r + 1) * rb], &x[..k]);
    }
}

pub fn gemv_q4_k_avx2(w: &[u8], x: &[f32], out: &mut [f32], nrows: usize, k: usize) {
    let rb = k / 256 * 144;
    for r in 0..nrows {
        out[r] = dot_q4_k_row(&w[r * rb..(r + 1) * rb], &x[..k]);
    }
}

pub fn gemv_iq4_xs_scalar(w: &[u8], x: &[f32], out: &mut [f32], nrows: usize, k: usize) {
    let rb = k / 256 * 136;
    for r in 0..nrows {
        out[r] = dot_iq4_xs_row_scalar(&w[r * rb..(r + 1) * rb], &x[..k]);
    }
}

pub fn gemv_q4_k_scalar(w: &[u8], x: &[f32], out: &mut [f32], nrows: usize, k: usize) {
    let rb = k / 256 * 144;
    for r in 0..nrows {
        out[r] = dot_q4_k_row_scalar(&w[r * rb..(r + 1) * rb], &x[..k]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::dot;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 11
    }

    #[test]
    fn iq4_xs_matches_dequant_reference() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let k = 512;
        let nrows = 4;
        let rb = k / 256 * 136;
        let mut w = vec![0u8; rb * nrows];
        for blk in 0..w.len() / 136 {
            let b = &mut w[blk * 136..(blk + 1) * 136];
            // small fp16 d values (0x2000 ~ 3e-5 .. 0x3c00 = 1.0), random scales/qs
            let d = 0x2800u16 + (lcg(&mut seed) as u16 % 0x1000);
            b[0..2].copy_from_slice(&d.to_le_bytes());
            for v in b[2..].iter_mut() {
                *v = lcg(&mut seed) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
        let mut out = vec![0f32; nrows];
        gemv_iq4_xs_avx2(&w, &x, &mut out, nrows, k);
        for r in 0..nrows {
            let row = &w[r * rb..(r + 1) * rb];
            let mut dq = vec![0f32; k];
            dequant::dequantize_row(23, row, &mut dq).unwrap();
            let reference = dot(&x, &dq);
            let scalar = dot_iq4_xs_row_scalar(row, &x);
            let rel = ((out[r] - reference) as f64).abs() / (reference as f64).abs().max(1e-12);
            let rel_s = ((scalar - reference) as f64).abs() / (reference as f64).abs().max(1e-12);
            assert!(rel < 1e-5, "iq4_xs row {r}: avx2={} ref={} rel={rel}", out[r], reference);
            assert!(rel_s < 1e-5, "iq4_xs row {r}: scalar rel={rel_s}");
        }
    }

    #[test]
    fn q4_k_matches_dequant_reference() {
        let mut seed = 0xdead_beef_0bad_f00du64;
        let k = 512;
        let nrows = 4;
        let rb = k / 256 * 144;
        let mut w = vec![0u8; rb * nrows];
        for blk in 0..w.len() / 144 {
            let b = &mut w[blk * 144..(blk + 1) * 144];
            let d = 0x2800u16 + (lcg(&mut seed) as u16 % 0x1000);
            let dm = 0x2800u16 + (lcg(&mut seed) as u16 % 0x1000);
            b[0..2].copy_from_slice(&d.to_le_bytes());
            b[2..4].copy_from_slice(&dm.to_le_bytes());
            for v in b[4..].iter_mut() {
                *v = lcg(&mut seed) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).cos() * 0.5).collect();
        let mut out = vec![0f32; nrows];
        gemv_q4_k_avx2(&w, &x, &mut out, nrows, k);
        for r in 0..nrows {
            let row = &w[r * rb..(r + 1) * rb];
            let mut dq = vec![0f32; k];
            dequant::dequantize_row(12, row, &mut dq).unwrap();
            let reference = dot(&x, &dq);
            let scalar = dot_q4_k_row_scalar(row, &x);
            let rel = ((out[r] - reference) as f64).abs() / (reference as f64).abs().max(1e-12);
            let rel_s = ((scalar - reference) as f64).abs() / (reference as f64).abs().max(1e-12);
            assert!(rel < 1e-5, "q4_k row {r}: avx2={} ref={} rel={rel}", out[r], reference);
            assert!(rel_s < 1e-5, "q4_k row {r}: scalar rel={rel_s}");
        }
    }
}
