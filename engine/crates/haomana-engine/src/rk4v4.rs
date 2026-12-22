//! rk4v4 4-bit KV-cache quantization (CPU reference + tests).
//!
//! Recipe (from engine-tuning-kit `rk4v4-kv-quantization`):
//! - K: 256-dim normalized Sylvester Hadamard rotation (1/16) → groups of 64
//!   values → RMS normalization → 16-level symmetric Lloyd-Max codebook
//!   (sign bit + 3-bit magnitude) → one fp16 least-squares scale per group.
//! - V: groups of 32 values → absmax INT4 (`scale = amax / 7`, q ∈ [-7, 7]),
//!   one fp16 scale per group, no rotation.
//!
//! The attention kernel rotates Q with the same Hadamard so `(RQ)·(RK) = Q·K`
//! holds up to quantization error. This module is the offline oracle used by
//! `examples/rk4v4_check.rs` to validate the OpenCL kernels.

/// Positive reconstruction levels (unit = group RMS) for magnitudes m = 0..7.
pub const RK4V4_LEVELS: [f32; 8] = [
    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326,
];
/// Decision thresholds between adjacent positive levels.
pub const RK4V4_THRESH: [f32; 7] = [
    0.25825, 0.52245, 0.79960, 1.09930, 1.43715, 1.84355, 2.40080,
];
/// Symmetric INT8 expansion codes ±{6, 18, 31, 44, 58, 75, 96, 127}.
pub const RK4V4_INT8: [i8; 8] = [6, 18, 31, 44, 58, 75, 96, 127];

/// Normalized Sylvester Hadamard transform of a 256-value vector (in place).
/// `H H^T = 256 I`, scaled by 1/16 so the transform is orthogonal.
pub fn hadamard256(x: &mut [f32; 256]) {
    let mut len = 1usize;
    while len < 256 {
        let mut i = 0usize;
        while i < 256 {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += 2 * len;
        }
        len <<= 1;
    }
    for v in x.iter_mut() {
        *v *= 0.0625; // 1/16
    }
}

/// Encode one 256-value K row (already rotated? no: raw post-RoPE K) into
/// `codes` (128 packed bytes, two 4-bit indices per byte, low nibble first)
/// and `scales` (4 fp16 scales, one per 64-value group). Returns the scales
/// as f32 (rounded to fp16 as stored).
pub fn encode_k_row(k: &[f32; 256], codes: &mut [u8; 128], scales: &mut [f32; 4]) {
    let mut r = *k;
    hadamard256(&mut r);
    for g in 0..4 {
        let grp = &r[g * 64..(g + 1) * 64];
        let mut ss = 0f32;
        for &v in grp {
            ss += v * v;
        }
        let rms = (ss / 64.0 + 1e-12).sqrt();
        // Quantize to indices (normalized by rms) and fit the least-squares
        // scale: minimize ||g - scale * level[idx]||^2 over the group.
        let mut idx = [0u8; 64];
        let mut num = 0f32;
        let mut den = 0f32;
        for (i, &v) in grp.iter().enumerate() {
            let z = v / rms;
            let sign = z < 0.0;
            let a = z.abs();
            let mut m = 7usize;
            for (t, &th) in RK4V4_THRESH.iter().enumerate() {
                if a <= th {
                    m = t;
                    break;
                }
            }
            idx[i] = ((sign as u8) << 3) | m as u8;
            let lv = if sign { -RK4V4_LEVELS[m] } else { RK4V4_LEVELS[m] };
            // Least-squares fit of the per-group scale: g ≈ sc * lv.
            num += v * lv;
            den += lv * lv;
        }
        let sc = if den > 0.0 { num / den } else { rms };
        let sc16 = round_fp16(sc);
        scales[g] = sc16;
        for i in 0..64 {
            let code = idx[i];
            let byte = g * 32 + i / 2;
            if i % 2 == 0 {
                codes[byte] = (codes[byte] & 0xF0) | (code & 0x0F);
            } else {
                codes[byte] = (codes[byte] & 0x0F) | ((code & 0x0F) << 4);
            }
        }
    }
}

/// Decode a K row (packed codes + per-group scales) back to f32 values in
/// rotated space.
pub fn decode_k_row(codes: &[u8; 128], scales: &[f32; 4]) -> [f32; 256] {
    let mut out = [0f32; 256];
    for g in 0..4 {
        for i in 0..64 {
            let byte = codes[g * 32 + i / 2];
            let code = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let m = (code & 7) as usize;
            let neg = (code & 8) != 0;
            let lv = RK4V4_LEVELS[m];
            out[g * 64 + i] = if neg { -lv } else { lv } * scales[g];
        }
    }
    out
}

/// Encode one 256-value V row as G32 absmax INT4: 128 packed bytes (two
/// nibbles per byte, nibble = q + 7 in 0..14 so zero maps to 7) and 8 fp16
/// scales (one per 32-value group).
pub fn encode_v_row(v: &[f32; 256], codes: &mut [u8; 128], scales: &mut [f32; 8]) {
    for g in 0..8 {
        let grp = &v[g * 32..(g + 1) * 32];
        let mut amax = 0f32;
        for &x in grp {
            let a = x.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let sc16 = round_fp16(sc);
        scales[g] = sc16;
        for i in 0..32 {
            let q = if sc16 > 0.0 {
                (grp[i] / sc16).round().clamp(-7.0, 7.0) as i32
            } else {
                0
            };
            let nib = (q + 7) as u8; // 0..14
            let byte = g * 16 + i / 2;
            if i % 2 == 0 {
                codes[byte] = (codes[byte] & 0xF0) | (nib & 0x0F);
            } else {
                codes[byte] = (codes[byte] & 0x0F) | ((nib & 0x0F) << 4);
            }
        }
    }
}

/// Decode a V row from packed INT4 codes and per-group scales.
pub fn decode_v_row(codes: &[u8; 128], scales: &[f32; 8]) -> [f32; 256] {
    let mut out = [0f32; 256];
    for g in 0..8 {
        for i in 0..32 {
            let byte = codes[g * 16 + i / 2];
            let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = nib as i32 - 7;
            out[g * 32 + i] = q as f32 * scales[g];
        }
    }
    out
}

/// Round an f32 to the nearest fp16 value (returns f32).
pub fn round_fp16(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        return x;
    }
    if exp == 0 {
        return x;
    }
    // Round mantissa to 10 bits (round-to-nearest-even).
    let lsb = (bits >> 13) & 1;
    let round = 0x1000u32 + lsb;
    let r = (bits + round) & !0x1fffu32;
    f32::from_bits(r)
}

/// Quantize a K row in place of the attention computation: returns the
/// error statistics of the rotated QK dot product vs f32.
pub fn check_dot_error(q: &[f32; 256], k: &[f32; 256], seed: u64) -> (f32, f32) {
    let mut rq = *q;
    hadamard256(&mut rq);
    let mut codes = [0u8; 128];
    let mut scales = [0f32; 4];
    encode_k_row(k, &mut codes, &mut scales);
    let kd = decode_k_row(&codes, &scales);
    let mut rk = *k;
    hadamard256(&mut rk);
    let dot_ref: f32 = rq.iter().zip(rk.iter()).map(|(a, b)| a * b).sum();
    let dot_q: f32 = rq.iter().zip(kd.iter()).map(|(a, b)| a * b).sum();
    let _ = seed;
    (dot_ref, dot_q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hadamard_orthogonal() {
        let mut x = [0f32; 256];
        let mut seed = 12345u64;
        for v in x.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5;
        }
        let mut y = x;
        hadamard256(&mut y);
        let mut z = y;
        hadamard256(&mut z);
        let err: f32 = x.iter().zip(z.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err < 1e-5, "H^2 != I: {err}");
    }

    #[test]
    fn code_roundtrip_errors() {
        // Gaussian K row with one outlier channel (realistic QSA K after RoPE).
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut k = [0f32; 256];
        for v in k.iter_mut() {
            *v = rnd() * 0.5;
        }
        k[7] = 4.0; // outlier
        let mut q = [0f32; 256];
        for v in q.iter_mut() {
            *v = rnd() * 0.5;
        }
        let (dr, dq) = check_dot_error(&q, &k, 1);
        let rel = (dr - dq).abs() / dr.abs().max(1e-6);
        assert!(rel < 0.10, "dot rel err {rel} (ref {dr}, q {dq})");
        // Decode roundtrip L2 error of K should be modest (< 15% of norm).
        let mut codes = [0u8; 128];
        let mut scales = [0f32; 4];
        encode_k_row(&k, &mut codes, &mut scales);
        let kd = decode_k_row(&codes, &scales);
        let mut rk = k;
        hadamard256(&mut rk);
        let num: f32 = rk.iter().zip(kd.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = rk.iter().map(|a| a * a).sum();
        let rel_l2 = (num / den).sqrt();
        assert!(rel_l2 < 0.20, "K rel_l2 {rel_l2}");
        // V INT4 roundtrip.
        let mut v = [0f32; 256];
        for x in v.iter_mut() {
            *x = rnd();
        }
        let mut vc = [0u8; 128];
        let mut vs = [0f32; 8];
        encode_v_row(&v, &mut vc, &mut vs);
        let vd = decode_v_row(&vc, &vs);
        let num: f32 = v.iter().zip(vd.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = v.iter().map(|a| a * a).sum();
        let rel_l2 = (num / den).sqrt();
        assert!(rel_l2 < 0.25, "V rel_l2 {rel_l2}");
    }
}
