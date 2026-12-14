//! Scalar f32 reference dequantisers for the GGUF block formats HaoMana reads.
//!
//! This is the CPU reference used by tests / numeric checks for the GPU
//! dequant+GEMV kernels. Block layouts follow the published GGML format
//! tables (element order = block order).

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn read_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    if exp == 0 {
        let mag = (man as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -mag } else { mag };
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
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

/// Q8_0: 32 elements, 34 bytes.
pub fn dequantize_q8_0(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    for j in 0..32 {
        out[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// Q4_K: 256 elements, 144 bytes. y = (d*sc)*q - (dmin*m).
pub fn dequantize_q4_k(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    let dmin = fp16_to_f32(read_u16(&b[2..]));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        for l in 0..32 {
            let byte = qs[32 * g + l];
            out[64 * g + l] = d0 * (byte & 15) as f32 - n0;
            out[64 * g + 32 + l] = d1 * (byte >> 4) as f32 - n1;
        }
    }
}

/// Q5_K: 256 elements, 176 bytes.
pub fn dequantize_q5_k(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    let dmin = fp16_to_f32(read_u16(&b[2..]));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        for l in 0..32 {
            let byte = qs[32 * g + l];
            let q0 = (byte & 15) as usize | (((qh[l] >> (2 * g)) & 1) as usize) << 4;
            let q1 = (byte >> 4) as usize | (((qh[l] >> (2 * g + 1)) & 1) as usize) << 4;
            out[64 * g + l] = d0 * q0 as f32 - n0;
            out[64 * g + 32 + l] = d1 * q1 as f32 - n1;
        }
    }
}

/// Q6_K: 256 elements, 210 bytes.
pub fn dequantize_q6_k(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = fp16_to_f32(read_u16(&b[208..]));
    for n in 0..2 {
        for l in 0..32 {
            let h = qh[32 * n + l];
            let a = ql[64 * n + l];
            let c = ql[64 * n + 32 + l];
            let q0 = ((a & 15) | (((h >> 0) & 3) << 4)) as i32 - 32;
            let q1 = ((c & 15) | (((h >> 2) & 3) << 4)) as i32 - 32;
            let q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
            let q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
            let s = 8 * n + (l >> 4);
            let o = 128 * n + l;
            out[o] = (d * sc[s] as i8 as f32) * q0 as f32;
            out[o + 32] = (d * sc[s + 2] as i8 as f32) * q1 as f32;
            out[o + 64] = (d * sc[s + 4] as i8 as f32) * q2 as f32;
            out[o + 96] = (d * sc[s + 6] as i8 as f32) * q3 as f32;
        }
    }
}

/// IQ4_XS: 256 elements, 136 bytes. y = (d * (ls - 32)) * kvalue.
pub fn dequantize_iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    let sh = read_u16(&b[2..]);
    let sl = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32
            | (((sh >> (2 * ib)) & 3) as i32) << 4;
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let q = qs[16 * ib + j];
            out[32 * ib + j] = dl * KVALUES_IQ4NL[(q & 15) as usize] as f32;
            out[32 * ib + 16 + j] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

/// IQ4_NL: 32 elements, 18 bytes: d (f16), qs[16]; split halves like IQ4_XS.
/// `out[j] = d * kv[qs[j] & 15]`, `out[j + 16] = d * kv[qs[j] >> 4]`.
pub fn dequantize_iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    let qs = &b[2..18];
    for j in 0..16 {
        out[j] = d * KVALUES_IQ4NL[(qs[j] & 15) as usize] as f32;
        out[16 + j] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

/// Row byte size for `ne0` elements of type `ty` (GGUF ne0 = contiguous row width).
pub fn row_byte_size(ty: u32, ne0: usize) -> Option<usize> {
    let blck = blck_size(ty);
    let tsize = ggml_type_size_pub(ty)? as usize;
    if blck == 0 || ne0 % blck != 0 {
        return None;
    }
    Some(ne0 / blck * tsize)
}

/// Element block size (1 for plain types) and byte size per block.
pub fn type_layout(ty: u32) -> Option<(usize, usize)> {
    let blck = blck_size(ty);
    let tsize = ggml_type_size_pub(ty)? as usize;
    if blck == 0 {
        return None;
    }
    Some((blck, tsize))
}

fn blck_size(ty: u32) -> usize {
    match ty {
        0 | 1 | 30 => 1,
        2 | 8 | 20 => 32,
        12 | 13 | 14 | 23 => 256,
        _ => 0,
    }
}

fn ggml_type_size_pub(ty: u32) -> Option<u32> {
    // duplicating the small table keeps dequant.rs independent of lib.rs internals
    Some(match ty {
        0 => 4,
        1 => 2,
        30 => 2,
        2 => 18,
        8 => 34,
        12 => 144,
        13 => 176,
        14 => 210,
        20 => 18,
        23 => 136,
        _ => return None,
    })
}

/// Q4_0: 32 elements, 18 bytes (used by some small tensors / KV caches).
pub fn dequantize_q4_0(b: &[u8], out: &mut [f32]) {
    let d = fp16_to_f32(read_u16(b));
    for j in 0..16 {
        out[j] = ((b[2 + j] & 15) as i32 - 8) as f32 * d;
        out[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
    }
}

/// Dequantise `n` elements of tensor type `ty` from `data` into `out`.
/// Returns `Ok(())` when `out.len() >= n` and `data` holds the whole row.
pub fn dequantize_row(ty: u32, data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    let (blck, bytes): (usize, usize) = match ty {
        0 => {
            // F32
            if data.len() < n * 4 {
                return Err("short F32 data".into());
            }
            for i in 0..n {
                out[i] = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            }
            return Ok(());
        }
        1 => (1, 2),  // F16
        8 => (32, 34), // Q8_0
        2 => (32, 18), // Q4_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        20 => (32, 18), // IQ4_NL
        23 => (256, 136), // IQ4_XS
        30 => (1, 2),  // BF16
        other => return Err(format!("unsupported tensor type {other}")),
    };
    if n % blck != 0 {
        return Err(format!("element count {n} not a multiple of block {blck}"));
    }
    let nb = n / blck;
    if data.len() < nb * bytes {
        return Err(format!("short data: need {} bytes, have {}", nb * bytes, data.len()));
    }
    for i in 0..nb {
        let b = &data[i * bytes..(i + 1) * bytes];
        let o = &mut out[i * blck..(i + 1) * blck];
        match ty {
            1 => {
                for j in 0..blck {
                    o[j] = fp16_to_f32(read_u16(&b[j * 2..]));
                }
            }
            30 => {
                for j in 0..blck {
                    o[j] = bf16_to_f32(read_u16(&b[j * 2..]));
                }
            }
            8 => dequantize_q8_0(b, o),
            2 => dequantize_q4_0(b, o),
            12 => dequantize_q4_k(b, o),
            13 => dequantize_q5_k(b, o),
            14 => dequantize_q6_k(b, o),
            20 => dequantize_iq4_nl(b, o),
            23 => dequantize_iq4_xs(b, o),
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_conversion() {
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0xc000), -2.0);
    }

    #[test]
    fn iq4_xs_block_layout_and_scales() {
        let mut b = vec![0u8; 136];
        // d = 1.0 (fp16 0x3c00)
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        // ib0: ls = 33 -> (low nibble 1, high 2 bits 2) => dl = d * (33-32) = 1.0
        b[2..4].copy_from_slice(&0x0002u16.to_le_bytes());
        b[4] = 1; // scales_l low nibble for ib0 = 1
        b[8] = 0x20; // qs[0]: low nibble 0 -> kv[0] = -127, high nibble 2 -> kv[2] = -83
        let mut out = vec![0f32; 256];
        dequantize_iq4_xs(&b, &mut out);
        assert_eq!(out[0], -127.0);
        assert_eq!(out[16], -83.0);
        // ib1 has ls = 0 -> dl = -32; qs zeros -> kv[0] = -127
        assert_eq!(out[32], (-32.0) * (-127.0));
    }

    #[test]
    fn iq4_nl_split_halves() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        b[2] = 0x52; // low nibble 2 -> kv[2] = -83; high nibble 5 -> kv[5] = -35
        let mut out = vec![0f32; 32];
        dequantize_row(20, &b, &mut out).unwrap();
        assert_eq!(out[0], -83.0);
        assert_eq!(out[16], -35.0);
        assert_eq!(out[1], -127.0);
    }

    #[test]
    fn q4_k_first_subblock() {
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        b[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0
        b[4] = 1; // scales[0] = 1 -> sc0 = 1
        b[16] = 3; // qs[0] low nibble = 3
        let mut out = vec![0f32; 256];
        dequantize_q4_k(&b, &mut out);
        assert_eq!(out[0], 3.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[32], 0.0); // sc1 = 0
    }

    #[test]
    fn q8_0_and_zero_blocks() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        b[2] = 1;
        b[3] = (-2i8) as u8;
        let mut out = vec![0f32; 32];
        dequantize_q8_0(&b, &mut out);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 0.0);

        // zero blocks of the K formats decode to zeros
        for (ty, bytes) in [(12u32, 144usize), (13, 176), (14, 210)] {
            let data = vec![0u8; bytes];
            let mut o = vec![1f32; 256];
            dequantize_row(ty, &data, &mut o).unwrap();
            assert!(o.iter().all(|&v| v == 0.0), "type {ty}");
        }
    }

    #[test]
    fn f32_bf16_f16_rows() {
        let vals = [1.5f32, -2.25, 0.0];
        let f32bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0f32; 3];
        dequantize_row(0, &f32bytes, &mut out).unwrap();
        assert_eq!(out, vals);
        let bf: Vec<u8> = vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        out.fill(0.0);
        dequantize_row(30, &bf, &mut out).unwrap();
        assert_eq!(out, vals);
    }
}
