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

#[inline]
unsafe fn read_u16_ptr(p: *const u8) -> u16 {
    u16::from_le_bytes([*p, *p.add(1)])
}

#[inline]
unsafe fn get_scale_min_k4_ptr(j: usize, q: *const u8) -> (u8, u8) {
    if j < 4 {
        ((*q.add(j) & 63), (*q.add(j + 4) & 63))
    } else {
        (
            (*q.add(j + 4) & 15) | ((*q.add(j - 4) >> 6) << 4),
            (*q.add(j + 4) >> 4) | ((*q.add(j) >> 6) << 4),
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

/// q8 activation vector: 32-element groups with one f32 scale each (plus the
/// exact per-group sum of the original f32 values, used by Q4_K's min term).
pub struct Q8Vec {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub sum: Vec<f32>,
}

/// Quantise `x` to int8 in groups of 32 elements (max-abs scaling to [-127,127]).
pub fn quantize_q8(x: &[f32]) -> Q8Vec {
    let ng = x.len() / 32;
    let mut q = vec![0i8; ng * 32];
    let mut scale = vec![0f32; ng];
    let mut sum = vec![0f32; ng];
    for g in 0..ng {
        let xs = &x[g * 32..(g + 1) * 32];
        let mut amax = 0f32;
        let mut s = 0f32;
        for &v in xs {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
            s += v;
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for i in 0..32 {
            let v = (xs[i] * inv).round().clamp(-127.0, 127.0);
            q[g * 32 + i] = v as i8;
        }
        scale[g] = sc;
        sum[g] = s;
    }
    Q8Vec { q, scale, sum }
}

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
    #[target_feature(enable = "avx2")]
    pub unsafe fn prefetch(p: *const u8, bytes: usize) {
        let mut off = 0usize;
        while off < bytes {
            _mm_prefetch(p.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
    }

    /// Two IQ4_XS rows dotted against the same q8 vector: the xq group load
    /// (and its scale) is shared, and the two independent FMA accumulators
    /// hide the FMA latency that bounds the single-row dependency chain.
    /// Per-row arithmetic order is identical to `dot_iq4_xs_row_q8_avx2`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot2_iq4_xs_row_q8_avx2(w0: *const u8, w1: *const u8, q: &Q8Vec) -> (f32, f32) {
        let nb = q.q.len() / 256;
        let kv = _mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
        let mask = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let qbase = q.q.as_ptr();
        let sbase = q.scale.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for blk in 0..nb {
            if blk + 1 < nb {
                let n0 = w0.add((blk + 1) * 136);
                let n1 = w1.add((blk + 1) * 136);
                _mm_prefetch(n0 as *const i8, _MM_HINT_T0);
                _mm_prefetch(n0.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n0.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1 as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1.add(128) as *const i8, _MM_HINT_T0);
            }
            let b0 = w0.add(blk * 136);
            let b1 = w1.add(blk * 136);
            let d0 = fp16_to_f32(read_u16_ptr(b0));
            let d1 = fp16_to_f32(read_u16_ptr(b1));
            let sh0 = read_u16_ptr(b0.add(2));
            let sh1 = read_u16_ptr(b1.add(2));
            let sl0 = b0.add(4);
            let sl1 = b1.add(4);
            let qs0 = b0.add(8);
            let qs1 = b1.add(8);
            for ib in 0..8 {
                let ls0 = (((*sl0.add(ib >> 1) >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh0 >> (2 * ib)) & 3) as i32) << 4);
                let ls1 = (((*sl1.add(ib >> 1) >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh1 >> (2 * ib)) & 3) as i32) << 4);
                let dl0 = d0 * (ls0 - 32) as f32;
                let dl1 = d1 * (ls1 - 32) as f32;
                let g = blk * 8 + ib;
                let xq = _mm256_loadu_si256(qbase.add(g * 32) as *const __m256i);
                let sc = *sbase.add(g);
                // row 0
                let q16 = _mm_loadu_si128(qs0.add(16 * ib) as *const __m128i);
                let lo = _mm_and_si128(q16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                let lv = _mm_shuffle_epi8(kv, lo);
                let hv = _mm_shuffle_epi8(kv, hi);
                let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                let aw = _mm256_abs_epi8(wv);
                let sx = _mm256_sign_epi8(xq, wv);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p32),
                    _mm256_set1_ps(dl0 * sc),
                    acc0,
                );
                // row 1
                let q16 = _mm_loadu_si128(qs1.add(16 * ib) as *const __m128i);
                let lo = _mm_and_si128(q16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                let lv = _mm_shuffle_epi8(kv, lo);
                let hv = _mm_shuffle_epi8(kv, hi);
                let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                let aw = _mm256_abs_epi8(wv);
                let sx = _mm256_sign_epi8(xq, wv);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p32),
                    _mm256_set1_ps(dl1 * sc),
                    acc1,
                );
            }
        }
        (hsum256(acc0), hsum256(acc1))
    }

    /// Four IQ4_XS rows dotted against the same q8 vector: the xq group load and
    /// scale are shared, four independent accumulators hide the FMA latency, and
    /// the per-block header decode is hoisted out of the inner group loop.
    /// Per-row arithmetic order is identical to `dot_iq4_xs_row_q8_avx2`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot4_iq4_xs_row_q8_avx2(
        w0: *const u8,
        w1: *const u8,
        w2: *const u8,
        w3: *const u8,
        q: &Q8Vec,
    ) -> (f32, f32, f32, f32) {
        let nb = q.q.len() / 256;
        let kv = _mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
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
            if blk + 1 < nb {
                for r in 0..4 {
                    let np = wp[r].add((blk + 1) * 136);
                    _mm_prefetch(np as *const i8, _MM_HINT_T0);
                    _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(np.add(128) as *const i8, _MM_HINT_T0);
                }
            }
            let mut b = [std::ptr::null::<u8>(); 4];
            let mut dl = [[0f32; 8]; 4];
            for r in 0..4 {
                let p = wp[r].add(blk * 136);
                b[r] = p;
                let d = fp16_to_f32(read_u16_ptr(p));
                let sh = read_u16_ptr(p.add(2));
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
                    let q16 = _mm_loadu_si128(b[r].add(8 + 16 * ib) as *const __m128i);
                    let lo = _mm_and_si128(q16, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                    let lv = _mm_shuffle_epi8(kv, lo);
                    let hv = _mm_shuffle_epi8(kv, hi);
                    let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                    let aw = _mm256_abs_epi8(wv);
                    let sx = _mm256_sign_epi8(xq, wv);
                    let p16 = _mm256_maddubs_epi16(aw, sx);
                    let p32 = _mm256_madd_epi16(p16, ones);
                    acc[r] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p32),
                        _mm256_set1_ps(dl[r][ib] * sc),
                        acc[r],
                    );
                }
                acc0 = acc[0];
                acc1 = acc[1];
                acc2 = acc[2];
                acc3 = acc[3];
            }
        }
        (hsum256(acc0), hsum256(acc1), hsum256(acc2), hsum256(acc3))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_iq4_xs_q8_avx2(w: &[u8], nrows: usize, q: &Q8Vec, out: &mut [f32]) {
        let rb = q.q.len() / 256 * 136;
        let wp = w.as_ptr();
        if std::env::var("HAOMANA_CPU_R1").ok().as_deref() != Some("0") {
            let pf: usize = std::env::var("HAOMANA_CPU_PF")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            for r in 0..nrows {
                if pf > 0 && r + pf < nrows {
                    let np = wp.add((r + pf) * rb);
                    let mut off = 0usize;
                    while off < rb {
                        _mm_prefetch(np.add(off) as *const i8, _MM_HINT_T0);
                        off += 64;
                    }
                }
                out[r] = dot_iq4_xs_row_q8_avx2(&w[r * rb..(r + 1) * rb], q);
            }
            return;
        }
        let mut r = 0usize;
        while r + 3 < nrows {
            let (a0, a1, a2, a3) = dot4_iq4_xs_row_q8_avx2(
                wp.add(r * rb),
                wp.add((r + 1) * rb),
                wp.add((r + 2) * rb),
                wp.add((r + 3) * rb),
                q,
            );
            out[r] = a0;
            out[r + 1] = a1;
            out[r + 2] = a2;
            out[r + 3] = a3;
            r += 4;
        }
        while r + 1 < nrows {
            let (a0, a1) = dot2_iq4_xs_row_q8_avx2(wp.add(r * rb), wp.add((r + 1) * rb), q);
            out[r] = a0;
            out[r + 1] = a1;
            r += 2;
        }
        if r < nrows {
            out[r] = dot_iq4_xs_row_q8_avx2(&w[r * rb..(r + 1) * rb], q);
        }
    }

    /// Two Q4_K rows dotted against the same q8 vector (see `dot2_iq4_xs_row_q8_avx2`).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot2_q4_k_row_q8_avx2(w0: *const u8, w1: *const u8, q: &Q8Vec) -> (f32, f32) {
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
                let n0 = w0.add((blk + 1) * 144);
                let n1 = w1.add((blk + 1) * 144);
                _mm_prefetch(n0 as *const i8, _MM_HINT_T0);
                _mm_prefetch(n0.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n0.add(128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1 as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(n1.add(128) as *const i8, _MM_HINT_T0);
            }
            let b0 = w0.add(blk * 144);
            let b1 = w1.add(blk * 144);
            let d0 = fp16_to_f32(read_u16_ptr(b0));
            let dmin0 = fp16_to_f32(read_u16_ptr(b0.add(2)));
            let d1 = fp16_to_f32(read_u16_ptr(b1));
            let dmin1 = fp16_to_f32(read_u16_ptr(b1.add(2)));
            let scales0 = b0.add(4);
            let scales1 = b1.add(4);
            let qs0 = b0.add(16);
            let qs1 = b1.add(16);
            for g in 0..4 {
                let (sc0a, m0a) = get_scale_min_k4_ptr(2 * g, scales0);
                let (sc0b, m0b) = get_scale_min_k4_ptr(2 * g + 1, scales0);
                let (sc1a, m1a) = get_scale_min_k4_ptr(2 * g, scales1);
                let (sc1b, m1b) = get_scale_min_k4_ptr(2 * g + 1, scales1);
                let dl0a = d0 * sc0a as f32;
                let ml0a = dmin0 * m0a as f32;
                let dl0b = d0 * sc0b as f32;
                let ml0b = dmin0 * m0b as f32;
                let dl1a = d1 * sc1a as f32;
                let ml1a = dmin1 * m1a as f32;
                let dl1b = d1 * sc1b as f32;
                let ml1b = dmin1 * m1b as f32;
                let qv0 = _mm256_loadu_si256(qs0.add(32 * g) as *const __m256i);
                let lo0 = _mm256_and_si256(qv0, mask);
                let hi0 = _mm256_and_si256(_mm256_srli_epi16(qv0, 4), mask);
                let qv1 = _mm256_loadu_si256(qs1.add(32 * g) as *const __m256i);
                let lo1 = _mm256_and_si256(qv1, mask);
                let hi1 = _mm256_and_si256(_mm256_srli_epi16(qv1, 4), mask);
                let g0 = blk * 8 + 2 * g;
                let g1 = g0 + 1;
                let xq0 = _mm256_loadu_si256(qbase.add(g0 * 32) as *const __m256i);
                let xq1 = _mm256_loadu_si256(qbase.add(g1 * 32) as *const __m256i);
                let sc_g0 = *sbase.add(g0);
                let sc_g1 = *sbase.add(g1);
                let sum_g0 = *sumbase.add(g0);
                let sum_g1 = *sumbase.add(g1);
                // row 0
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, xq0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, xq1), ones);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p0),
                    _mm256_set1_ps(dl0a * sc_g0),
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p1),
                    _mm256_set1_ps(dl0b * sc_g1),
                    acc0,
                );
                total0 -= ml0a * sum_g0 + ml0b * sum_g1;
                // row 1
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, xq0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, xq1), ones);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p0),
                    _mm256_set1_ps(dl1a * sc_g0),
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p1),
                    _mm256_set1_ps(dl1b * sc_g1),
                    acc1,
                );
                total1 -= ml1a * sum_g0 + ml1b * sum_g1;
            }
        }
        (total0 + hsum256(acc0), total1 + hsum256(acc1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_q4_k_q8_avx2(w: &[u8], nrows: usize, q: &Q8Vec, out: &mut [f32]) {
        let rb = q.q.len() / 256 * 144;
        let wp = w.as_ptr();
        if std::env::var("HAOMANA_CPU_R1").ok().as_deref() != Some("0") {
            let pf: usize = std::env::var("HAOMANA_CPU_PF")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            for r in 0..nrows {
                if pf > 0 && r + pf < nrows {
                    let np = wp.add((r + pf) * rb);
                    let mut off = 0usize;
                    while off < rb {
                        _mm_prefetch(np.add(off) as *const i8, _MM_HINT_T0);
                        off += 64;
                    }
                }
                out[r] = dot_q4_k_row_q8_avx2(&w[r * rb..(r + 1) * rb], q);
            }
            return;
        }
        let mut r = 0usize;
        while r + 1 < nrows {
            let (a0, a1) = dot2_q4_k_row_q8_avx2(wp.add(r * rb), wp.add((r + 1) * rb), q);
            out[r] = a0;
            out[r + 1] = a1;
            r += 2;
        }
        if r < nrows {
            out[r] = dot_q4_k_row_q8_avx2(&w[r * rb..(r + 1) * rb], q);
        }
    }

    /// Expert-major batched IQ4_XS GEMV: each weight row is loaded/unpacked
    /// once and dotted with `N` token activation vectors (`qs`), writing each
    /// token's output into `outs[j]`. `N` is a const generic so the inner token
    /// loop unrolls into independent accumulator registers (no stack array /
    /// runtime loop overhead). Per-token numerics are identical to
    /// `gemv_iq4_xs_q8_avx2`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_iq4_xs_q8_multi_n<const N: usize>(
        w: &[u8],
        nrows: usize,
        qs: &[&Q8Vec],
        outs: &mut [&mut [f32]],
    ) {
        let k = qs[0].q.len();
        let nb = k / 256;
        let rb = nb * 136;
        let wbase = w.as_ptr();
        let mut qp = [std::ptr::null::<Q8Vec>(); N];
        let mut op = [std::ptr::null_mut::<f32>(); N];
        for j in 0..N {
            qp[j] = *qs.get_unchecked(j) as *const Q8Vec;
            op[j] = outs.get_unchecked_mut(j).as_mut_ptr();
        }
        let kv = _mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
        let mask = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        for r in 0..nrows {
            let row = wbase.add(r * rb);
            // Software prefetch the next row (every other cache line; two rows
            // ahead) while this row decodes.
            if r + 2 < nrows {
                let np = wbase.add((r + 2) * rb);
                let mut off = 0usize;
                while off < rb {
                    _mm_prefetch(np.add(off) as *const i8, _MM_HINT_T0);
                    off += 128;
                }
            }
            let mut acc = [_mm256_setzero_ps(); N];
            for blk in 0..nb {
                let b = row.add(blk * 136);
                let d = fp16_to_f32(read_u16_ptr(b));
                let sh = read_u16_ptr(b.add(2));
                let sl = b.add(4);
                let qbase = b.add(8);
                for ib in 0..8 {
                    let ls = (((*sl.add(ib >> 1) >> (4 * (ib & 1))) & 15) as i32)
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q16 = _mm_loadu_si128(qbase.add(16 * ib) as *const __m128i);
                    let lo = _mm_and_si128(q16, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                    let lv = _mm_shuffle_epi8(kv, lo);
                    let hv = _mm_shuffle_epi8(kv, hi);
                    let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                    let aw = _mm256_abs_epi8(wv);
                    let g = blk * 8 + ib;
                    for j in 0..N {
                        let qj = &**qp.get_unchecked(j);
                        let xq = _mm256_loadu_si256(
                            qj.q.as_ptr().add(g * 32) as *const __m256i
                        );
                        let sx = _mm256_sign_epi8(xq, wv);
                        let p16 = _mm256_maddubs_epi16(aw, sx);
                        let p32 = _mm256_madd_epi16(p16, ones);
                        let f = _mm256_cvtepi32_ps(p32);
                        let sc = _mm256_set1_ps(dl * *qj.scale.get_unchecked(g));
                        acc[j] = _mm256_fmadd_ps(f, sc, acc[j]);
                    }
                }
            }
            for j in 0..N {
                *op.get_unchecked(j).add(r) = hsum256(acc[j]);
            }
        }
    }

    /// Expert-major batched Q4_K GEMV (same semantics as the IQ4_XS variant).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_q4_k_q8_multi_n<const N: usize>(
        w: &[u8],
        nrows: usize,
        qs: &[&Q8Vec],
        outs: &mut [&mut [f32]],
    ) {
        let k = qs[0].q.len();
        let nb = k / 256;
        let rb = nb * 144;
        let wbase = w.as_ptr();
        let mut qp = [std::ptr::null::<Q8Vec>(); N];
        let mut op = [std::ptr::null_mut::<f32>(); N];
        for j in 0..N {
            qp[j] = *qs.get_unchecked(j) as *const Q8Vec;
            op[j] = outs.get_unchecked_mut(j).as_mut_ptr();
        }
        let ones = _mm256_set1_epi16(1);
        let mask = _mm256_set1_epi8(0x0f);
        for r in 0..nrows {
            let row = wbase.add(r * rb);
            if r + 2 < nrows {
                let np = wbase.add((r + 2) * rb);
                let mut off = 0usize;
                while off < rb {
                    _mm_prefetch(np.add(off) as *const i8, _MM_HINT_T0);
                    off += 128;
                }
            }
            let mut acc = [_mm256_setzero_ps(); N];
            let mut total = [0f32; N];
            for blk in 0..nb {
                let b = row.add(blk * 144);
                let d = fp16_to_f32(read_u16_ptr(b));
                let dmin = fp16_to_f32(read_u16_ptr(b.add(2)));
                let scales = b.add(4);
                let qbase = b.add(16);
                for g in 0..4 {
                    let (sc0, m0) = get_scale_min_k4_ptr(2 * g, scales);
                    let (sc1, m1) = get_scale_min_k4_ptr(2 * g + 1, scales);
                    let dl0 = d * sc0 as f32;
                    let ml0 = dmin * m0 as f32;
                    let dl1 = d * sc1 as f32;
                    let ml1 = dmin * m1 as f32;
                    let qv = _mm256_loadu_si256(qbase.add(32 * g) as *const __m256i);
                    let lo = _mm256_and_si256(qv, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                    let g0 = blk * 8 + 2 * g;
                    let g1 = g0 + 1;
                    for j in 0..N {
                        let qj = &**qp.get_unchecked(j);
                        let xq0 = _mm256_loadu_si256(
                            qj.q.as_ptr().add(g0 * 32) as *const __m256i
                        );
                        let xq1 = _mm256_loadu_si256(
                            qj.q.as_ptr().add(g1 * 32) as *const __m256i
                        );
                        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xq0), ones);
                        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xq1), ones);
                        acc[j] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p0),
                            _mm256_set1_ps(dl0 * *qj.scale.get_unchecked(g0)),
                            acc[j],
                        );
                        acc[j] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p1),
                            _mm256_set1_ps(dl1 * *qj.scale.get_unchecked(g1)),
                            acc[j],
                        );
                        total[j] -= ml0 * *qj.sum.get_unchecked(g0)
                            + ml1 * *qj.sum.get_unchecked(g1);
                    }
                }
            }
            for j in 0..N {
                *op.get_unchecked(j).add(r) = total[j] + hsum256(acc[j]);
            }
        }
    }

    /// IQ4_XS row dot against a q8-quantised activation vector (AVX2 int8 MACs).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_xs_row_q8_avx2(w: &[u8], q: &Q8Vec) -> f32 {
        let k = q.q.len();
        let kv = _mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
        let mask = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut accv = _mm256_setzero_ps();
        for blk in 0..k / 256 {
            let b = &w[blk * 136..(blk + 1) * 136];
            let d = fp16_to_f32(read_u16(b));
            let sh = read_u16(&b[2..]);
            let sl = &b[4..8];
            let qs = &b[8..136];
            for ib in 0..8 {
                let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                let q16 = _mm_loadu_si128(qs.as_ptr().add(16 * ib) as *const __m128i);
                let lo = _mm_and_si128(q16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
                let lv = _mm_shuffle_epi8(kv, lo);
                let hv = _mm_shuffle_epi8(kv, hi);
                let wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lv), hv, 1);
                let g = blk * 8 + ib;
                let xq = _mm256_loadu_si256(q.q.as_ptr().add(g * 32) as *const __m256i);
                // signed int8 weights x signed int8 activations via abs/sign
                let aw = _mm256_abs_epi8(wv);
                let sx = _mm256_sign_epi8(xq, wv);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones);
                let f = _mm256_cvtepi32_ps(p32);
                let sc = _mm256_set1_ps(dl * q.scale[g]);
                accv = _mm256_fmadd_ps(f, sc, accv);
            }
        }
        hsum256(accv)
    }

    /// Q4_K row dot against a q8-quantised activation vector (AVX2 int8 MACs).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_k_row_q8_avx2(w: &[u8], q: &Q8Vec) -> f32 {
        let k = q.q.len();
        let ones = _mm256_set1_epi16(1);
        let mask = _mm256_set1_epi8(0x0f);
        let mut accv = _mm256_setzero_ps();
        let mut total = 0f32;
        for blk in 0..k / 256 {
            let b = &w[blk * 144..(blk + 1) * 144];
            let d = fp16_to_f32(read_u16(b));
            let dmin = fp16_to_f32(read_u16(&b[2..]));
            let scales = &b[4..16];
            let qs = &b[16..144];
            for g in 0..4 {
                let (sc0, m0) = get_scale_min_k4(2 * g, scales);
                let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
                let dl0 = d * sc0 as f32;
                let ml0 = dmin * m0 as f32;
                let dl1 = d * sc1 as f32;
                let ml1 = dmin * m1 as f32;
                let qv = _mm256_loadu_si256(qs.as_ptr().add(32 * g) as *const __m256i);
                let lo = _mm256_and_si256(qv, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                let g0 = blk * 8 + 2 * g;
                let g1 = g0 + 1;
                let xq0 = _mm256_loadu_si256(q.q.as_ptr().add(g0 * 32) as *const __m256i);
                let xq1 = _mm256_loadu_si256(q.q.as_ptr().add(g1 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xq0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xq1), ones);
                accv = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p0),
                    _mm256_set1_ps(dl0 * q.scale[g0]),
                    accv,
                );
                accv = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p1),
                    _mm256_set1_ps(dl1 * q.scale[g1]),
                    accv,
                );
                total -= ml0 * q.sum[g0] + ml1 * q.sum[g1];
            }
        }
        total + hsum256(accv)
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

/// GEMV over a contiguous block of IQ4_XS rows with q8 activations, with
/// software prefetch of the following rows (the rows are cold in DRAM during
/// inference, so memory-level parallelism dominates).
pub fn gemv_iq4_xs_q8(w: &[u8], nrows: usize, q: &Q8Vec, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::gemv_iq4_xs_q8_avx2(w, nrows, q, out) };
        }
    }
    let rb = q.q.len() / 256 * 136;
    for r in 0..nrows {
        out[r] = dot_iq4_xs_row_q8_scalar(&w[r * rb..(r + 1) * rb], q);
    }
}

/// Expert-major batched IQ4_XS GEMV (see `avx2::gemv_iq4_xs_q8_multi_n`).
pub fn gemv_iq4_xs_q8_multi(w: &[u8], nrows: usize, qs: &[&Q8Vec], outs: &mut [&mut [f32]]) {
    if qs.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // Process in groups of at most 4 tokens (const-N specialisation).
            let mut qoff = 0usize;
            while qoff < qs.len() {
                let nq = (qs.len() - qoff).min(4);
                match nq {
                    1 => unsafe {
                        avx2::gemv_iq4_xs_q8_avx2(w, nrows, qs[qoff], &mut *outs[qoff])
                    },
                    2 => unsafe {
                        avx2::gemv_iq4_xs_q8_multi_n::<2>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 2],
                            &mut outs[qoff..qoff + 2],
                        )
                    },
                    3 => unsafe {
                        avx2::gemv_iq4_xs_q8_multi_n::<3>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 3],
                            &mut outs[qoff..qoff + 3],
                        )
                    },
                    _ => unsafe {
                        avx2::gemv_iq4_xs_q8_multi_n::<4>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 4],
                            &mut outs[qoff..qoff + 4],
                        )
                    },
                }
                qoff += nq;
            }
            return;
        }
    }
    let rb = qs[0].q.len() / 256 * 136;
    for (j, q) in qs.iter().enumerate() {
        for r in 0..nrows {
            outs[j][r] = dot_iq4_xs_row_q8_scalar(&w[r * rb..(r + 1) * rb], q);
        }
    }
}

/// Expert-major batched Q4_K GEMV (see `avx2::gemv_q4_k_q8_multi_n`).
pub fn gemv_q4_k_q8_multi(w: &[u8], nrows: usize, qs: &[&Q8Vec], outs: &mut [&mut [f32]]) {
    if qs.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            let mut qoff = 0usize;
            while qoff < qs.len() {
                let nq = (qs.len() - qoff).min(4);
                match nq {
                    1 => unsafe {
                        avx2::gemv_q4_k_q8_avx2(w, nrows, qs[qoff], &mut *outs[qoff])
                    },
                    2 => unsafe {
                        avx2::gemv_q4_k_q8_multi_n::<2>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 2],
                            &mut outs[qoff..qoff + 2],
                        )
                    },
                    3 => unsafe {
                        avx2::gemv_q4_k_q8_multi_n::<3>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 3],
                            &mut outs[qoff..qoff + 3],
                        )
                    },
                    _ => unsafe {
                        avx2::gemv_q4_k_q8_multi_n::<4>(
                            w,
                            nrows,
                            &qs[qoff..qoff + 4],
                            &mut outs[qoff..qoff + 4],
                        )
                    },
                }
                qoff += nq;
            }
            return;
        }
    }
    let rb = qs[0].q.len() / 256 * 144;
    for (j, q) in qs.iter().enumerate() {
        for r in 0..nrows {
            outs[j][r] = dot_q4_k_row_q8_scalar(&w[r * rb..(r + 1) * rb], q);
        }
    }
}

/// GEMV over a contiguous block of Q4_K rows with q8 activations + prefetch.
pub fn gemv_q4_k_q8(w: &[u8], nrows: usize, q: &Q8Vec, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::gemv_q4_k_q8_avx2(w, nrows, q, out) };
        }
    }
    let rb = q.q.len() / 256 * 144;
    for r in 0..nrows {
        out[r] = dot_q4_k_row_q8_scalar(&w[r * rb..(r + 1) * rb], q);
    }
}

/// Dot product of one IQ4_XS row with a q8-quantised activation vector.
#[inline]
pub fn dot_iq4_xs_row_q8(w: &[u8], q: &Q8Vec) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::dot_iq4_xs_row_q8_avx2(w, q) };
        }
    }
    dot_iq4_xs_row_q8_scalar(w, q)
}

/// Dot product of one Q4_K row with a q8-quantised activation vector.
#[inline]
pub fn dot_q4_k_row_q8(w: &[u8], q: &Q8Vec) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { avx2::dot_q4_k_row_q8_avx2(w, q) };
        }
    }
    dot_q4_k_row_q8_scalar(w, q)
}

fn dot_iq4_xs_row_q8_scalar(w: &[u8], q: &Q8Vec) -> f32 {
    let k = q.q.len();
    let mut acc = 0f32;
    for blk in 0..k / 256 {
        let b = &w[blk * 136..(blk + 1) * 136];
        let d = fp16_to_f32(read_u16(b));
        let sh = read_u16(&b[2..]);
        let sl = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
                | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let g = blk * 8 + ib;
            let xq = &q.q[g * 32..(g + 1) * 32];
            let mut s = 0i32;
            for j in 0..16 {
                let byte = qs[16 * ib + j];
                s += dequant::KVALUES_IQ4NL[(byte & 15) as usize] as i32 * xq[j] as i32;
                s += dequant::KVALUES_IQ4NL[(byte >> 4) as usize] as i32 * xq[16 + j] as i32;
            }
            acc += dl * q.scale[g] * s as f32;
        }
    }
    acc
}

fn dot_q4_k_row_q8_scalar(w: &[u8], q: &Q8Vec) -> f32 {
    let k = q.q.len();
    let mut acc = 0f32;
    for blk in 0..k / 256 {
        let b = &w[blk * 144..(blk + 1) * 144];
        let d = fp16_to_f32(read_u16(b));
        let dmin = fp16_to_f32(read_u16(&b[2..]));
        let scales = &b[4..16];
        let qs = &b[16..144];
        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let dl0 = d * sc0 as f32;
            let ml0 = dmin * m0 as f32;
            let dl1 = d * sc1 as f32;
            let ml1 = dmin * m1 as f32;
            let g0 = blk * 8 + 2 * g;
            let g1 = g0 + 1;
            let xq0 = &q.q[g0 * 32..(g0 + 1) * 32];
            let xq1 = &q.q[g1 * 32..(g1 + 1) * 32];
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                let byte = qs[32 * g + l];
                s0 += (byte & 15) as i32 * xq0[l] as i32;
                s1 += (byte >> 4) as i32 * xq1[l] as i32;
            }
            acc += dl0 * q.scale[g0] * s0 as f32 - ml0 * q.sum[g0];
            acc += dl1 * q.scale[g1] * s1 as f32 - ml1 * q.sum[g1];
        }
    }
    acc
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
    fn q8_paths_match_f32_reference() {
        let mut seed = 0x0bad_c0de_1234_5678u64;
        // IQ4_XS K=2048, 3 rows
        let k = 2048usize;
        let nrows = 3usize;
        let rb = k / 256 * 136;
        let mut w = vec![0u8; rb * nrows];
        for blk in 0..w.len() / 136 {
            let b = &mut w[blk * 136..(blk + 1) * 136];
            let d = 0x2800u16 + (lcg(&mut seed) as u16 % 0x1000);
            b[0..2].copy_from_slice(&d.to_le_bytes());
            for v in b[2..].iter_mut() {
                *v = lcg(&mut seed) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.007).sin() * 0.7).collect();
        let xq = quantize_q8(&x);
        for r in 0..nrows {
            let row = &w[r * rb..(r + 1) * rb];
            let ref_f = dot_iq4_xs_row(row, &x);
            let got = dot_iq4_xs_row_q8(row, &xq);
            let rel = ((got - ref_f) as f64).abs() / (ref_f as f64).abs().max(1e-12);
            assert!(rel < 5e-3, "iq4_xs q8 row {r}: got={got} ref={ref_f} rel={rel}");
        }
        // Multi-token const-N kernels must be bit-identical to the single-row path.
        for nq in 2..=4usize {
            let xqs: Vec<Q8Vec> = (0..nq)
                .map(|t| {
                    let xj: Vec<f32> =
                        (0..k).map(|i| ((i as f32) * 0.007 + t as f32 * 0.31).sin() * 0.7).collect();
                    quantize_q8(&xj)
                })
                .collect();
            let refs: Vec<&Q8Vec> = xqs.iter().collect();
            let mut outs: Vec<Vec<f32>> = (0..nq).map(|_| vec![0f32; nrows]).collect();
            let mut orefs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            gemv_iq4_xs_q8_multi(&w, nrows, &refs, &mut orefs);
            for j in 0..nq {
                for r in 0..nrows {
                    let single = dot_iq4_xs_row_q8(&w[r * rb..(r + 1) * rb], &xqs[j]);
                    assert_eq!(
                        outs[j][r].to_bits(),
                        single.to_bits(),
                        "iq4_xs multi N={nq} j={j} r={r}"
                    );
                }
            }
        }
        // Q4_K K=512, 4 rows
        let k = 512usize;
        let nrows = 4usize;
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
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.011).cos() * 0.7).collect();
        let xq = quantize_q8(&x);
        for r in 0..nrows {
            let row = &w[r * rb..(r + 1) * rb];
            let ref_f = dot_q4_k_row(row, &x);
            let got = dot_q4_k_row_q8(row, &xq);
            let rel = ((got - ref_f) as f64).abs() / (ref_f as f64).abs().max(1e-12);
            assert!(rel < 5e-3, "q4_k q8 row {r}: got={got} ref={ref_f} rel={rel}");
        }
        for nq in 2..=4usize {
            let xqs: Vec<Q8Vec> = (0..nq)
                .map(|t| {
                    let xj: Vec<f32> =
                        (0..k).map(|i| ((i as f32) * 0.011 + t as f32 * 0.31).cos() * 0.7).collect();
                    quantize_q8(&xj)
                })
                .collect();
            let refs: Vec<&Q8Vec> = xqs.iter().collect();
            let mut outs: Vec<Vec<f32>> = (0..nq).map(|_| vec![0f32; nrows]).collect();
            let mut orefs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            gemv_q4_k_q8_multi(&w, nrows, &refs, &mut orefs);
            for j in 0..nq {
                for r in 0..nrows {
                    let single = dot_q4_k_row_q8(&w[r * rb..(r + 1) * rb], &xqs[j]);
                    assert_eq!(
                        outs[j][r].to_bits(),
                        single.to_bits(),
                        "q4_k multi N={nq} j={j} r={r}"
                    );
                }
            }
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
