//! Bitwise check of the tiled stream MoE XMX kernels (`xmx_moe_t{BM}_{gu,down}`)
//! against the 16-row jobs (`xmx_moe_gu` / `xmx_moe_down`) on random data.
//!
//! Usage: `moe_tq_check [bm] [tokens] [seed]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let bm: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let tokens: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(300);
    let seed0: u64 = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(0x1234_5678_9abc_def0);
    // mode: "rand", or "probe" = every column c has constant weights 1 + (c % 4)
    // (column mapping probe; the activations then probe the k mapping).
    let probe = argv.get(4).map(|m| m == "probe").unwrap_or(false);
    let (n_exp, topk) = (64usize, 8usize);
    let (n, ff) = (2048usize, 512usize);
    let (gate_rb, down_rb) = (1088usize, 288usize);
    let gb = 512 * gate_rb;
    let db = 2048 * down_rb;
    let stride = 138 * 1024usize;
    let gu_off = n * 4;
    let act_off = gu_off + 2 * topk * ff * 4;
    let dn_off = act_off + topk * ff * 4;
    assert!(dn_off + topk * n * 4 <= stride);

    let mut seed = seed0;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    let mut by_exp: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_exp];
    for t in 0..tokens {
        let mut picked: Vec<usize> = Vec::with_capacity(topk);
        while picked.len() < topk {
            let e = (rnd() as usize) % n_exp;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        for (i, &e) in picked.iter().enumerate() {
            by_exp[e].push((t, i));
        }
    }
    let jobs: Vec<usize> = (0..n_exp).filter(|&e| !by_exp[e].is_empty()).collect();
    let nj = jobs.len();
    let max_rows = by_exp.iter().map(|v| v.len()).max().unwrap_or(1);
    let grid_m = max_rows.div_ceil(bm);

    // workspace ( activations ) + weights, all initialised
    let ws_bytes = tokens * stride;
    let d_ws = be.alloc_device(ws_bytes).unwrap();
    let mut ws = vec![0u8; ws_bytes];
    for (t, chunk) in ws.chunks_mut(stride).enumerate() {
        for (k, v) in chunk[..n * 4].chunks_exact_mut(4).enumerate() {
            let f = if probe {
                (((k % 13) as f32) - 6.0) / 4.0 + (t as f32) * 0.125
            } else {
                ((rnd() >> 8) as f32 / 16777216.0 - 0.5) * 0.5
            };
            v.copy_from_slice(&f.to_le_bytes());
        }
        for v in chunk[act_off..act_off + topk * ff * 4].chunks_exact_mut(4) {
            let f = ((rnd() >> 8) as f32 / 16777216.0 - 0.5) * 2.0;
            v.copy_from_slice(&f.to_le_bytes());
        }
        let _ = t;
    }
    be.copy_h2d(d_ws, ws.as_ptr(), ws_bytes).unwrap();
    // Weights: every row starts with a zeroed header (finite scales), the
    // rest is random payload (a different row pattern per matrix).
    // Small finite fp16 scales in every block header keep the products in a
    // sane range (random headers give huge/denormal scales).
    let mut mk = |total: usize, rb: usize, hdr: usize| -> Vec<u8> {
        let mut v = vec![0u8; total];
        for b in v[hdr..].iter_mut() {
            *b = rnd() as u8;
        }
        for row in v.chunks_mut(rb) {
            for blk in row.chunks_mut(136.min(rb)) {
                blk[0] = 0;
                blk[1] = 0x20; // fp16 0.125
                blk[2] = 0x55;
                blk[3] = 0x55;
            }
        }
        v
    };
    let mut gate = mk(nj * gb, gate_rb, 8);
    let mut up = mk(nj * gb, gate_rb, 8);
    let mut down = mk(nj * db, down_rb, 4);
    if probe {
        // IQ4_XS: scale 33 - 32 = 1 (slb = 0x11, sh = 0xaaaa), nibble 8 -> value d.
        for (mat, rows, rb) in [(0usize, nj * 512, gate_rb), (1, nj * 512, gate_rb)] {
            let v = if mat == 0 { &mut gate } else { &mut up };
            for (c, row) in v.chunks_mut(rb).enumerate() {
                let d = 1.0f32 + (c % 4) as f32;
                let dh = ((d - 1.0) as u16) << 12 | 0x3c00;
                for blk in row.chunks_mut(136) {
                    blk[0] = dh as u8;
                    blk[1] = (dh >> 8) as u8;
                    blk[2] = 0xaa;
                    blk[3] = 0xaa;
                    blk[4] = 0x11;
                    blk[5] = 0x11;
                    for q in blk[8..136].iter_mut() {
                        *q = 0x88;
                    }
                }
            }
            let _ = rows;
        }
        // Q4_K down (144 B blocks of 256): leave random.
    }
    let d_gate = be.alloc_device(gate.len()).unwrap();
    let d_up = be.alloc_device(up.len()).unwrap();
    let d_down = be.alloc_device(down.len()).unwrap();
    be.copy_h2d(d_gate, gate.as_ptr(), gate.len()).unwrap();
    be.copy_h2d(d_up, up.as_ptr(), up.len()).unwrap();
    be.copy_h2d(d_down, down.as_ptr(), down.len()).unwrap();

    // tiled tables (exact layout) and 16-row job tables
    let ent = nj * bm * grid_m;
    let d_xp = be.alloc_device(ent * 8).unwrap();
    let d_xd = be.alloc_device(ent * 8).unwrap();
    let d_y0 = be.alloc_device(ent * 8).unwrap();
    let d_y1 = be.alloc_device(ent * 8).unwrap();
    let d_yd = be.alloc_device(ent * 8).unwrap();
    let d_ba = be.alloc_device(nj * 8).unwrap();
    let d_bu = be.alloc_device(nj * 8).unwrap();
    let d_bd = be.alloc_device(nj * 8).unwrap();
    let d_jm = be.alloc_device(2 * nj * 4).unwrap();
    let mut xp = vec![0u64; ent];
    let mut xd = vec![0u64; ent];
    let mut y0 = vec![0u64; ent];
    let mut y1 = vec![0u64; ent];
    let mut yd = vec![0u64; ent];
    let mut ba = vec![0u64; nj];
    let mut bu = vec![0u64; nj];
    let mut bd = vec![0u64; nj];
    let mut jm = vec![0u32; 2 * nj];
    let mut off = 0usize;
    for (j, &e) in jobs.iter().enumerate() {
        let rows = &by_exp[e];
        ba[j] = d_gate + (j * gb) as u64;
        bu[j] = d_up + (j * gb) as u64;
        bd[j] = d_down + (j * db) as u64;
        jm[2 * j] = rows.len() as u32;
        jm[2 * j + 1] = off as u32;
        let nslots = rows.len().div_ceil(bm) * bm;
        for s in 0..nslots {
            let (t, i) = rows[s.min(rows.len() - 1)];
            let base = d_ws + (t * stride) as u64;
            xp[off + s] = base;
            xd[off + s] = base + (act_off + i * ff * 4) as u64;
            y0[off + s] = base + (gu_off + i * ff * 4) as u64;
            y1[off + s] = base + (gu_off + (topk + i) * ff * 4) as u64;
            yd[off + s] = base + (dn_off + i * n * 4) as u64;
        }
        off += nslots;
    }
    be.copy_h2d(d_xp, xp.as_ptr() as *const u8, ent * 8).unwrap();
    be.copy_h2d(d_xd, xd.as_ptr() as *const u8, ent * 8).unwrap();
    be.copy_h2d(d_y0, y0.as_ptr() as *const u8, ent * 8).unwrap();
    be.copy_h2d(d_y1, y1.as_ptr() as *const u8, ent * 8).unwrap();
    be.copy_h2d(d_yd, yd.as_ptr() as *const u8, ent * 8).unwrap();
    be.copy_h2d(d_ba, ba.as_ptr() as *const u8, nj * 8).unwrap();
    be.copy_h2d(d_bu, bu.as_ptr() as *const u8, nj * 8).unwrap();
    be.copy_h2d(d_bd, bd.as_ptr() as *const u8, nj * 8).unwrap();
    be.copy_h2d(d_jm, jm.as_ptr() as *const u8, 2 * nj * 4).unwrap();

    // old 16-row jobs
    let mut oj: Vec<(&[(usize, usize)], usize)> = Vec::new(); // (rows piece, expert)
    for (j, &e) in jobs.iter().enumerate() {
        for piece in by_exp[e].chunks(16) {
            oj.push((piece, j));
        }
    }
    let noj = oj.len();
    let o_ent = noj * 16;
    let o_xp = be.alloc_device(o_ent * 8).unwrap();
    let o_xd = be.alloc_device(o_ent * 8).unwrap();
    let o_y0 = be.alloc_device(o_ent * 8).unwrap();
    let o_y1 = be.alloc_device(o_ent * 8).unwrap();
    let o_yd = be.alloc_device(o_ent * 8).unwrap();
    let o_ba = be.alloc_device(noj * 8).unwrap();
    let o_bu = be.alloc_device(noj * 8).unwrap();
    let o_bd = be.alloc_device(noj * 8).unwrap();
    let o_jm = be.alloc_device(noj * 4).unwrap();
    let mut oxp = vec![0u64; o_ent];
    let mut oxd = vec![0u64; o_ent];
    let mut oy0 = vec![0u64; o_ent];
    let mut oy1 = vec![0u64; o_ent];
    let mut oyd = vec![0u64; o_ent];
    let mut oba = vec![0u64; noj];
    let mut obu = vec![0u64; noj];
    let mut obd = vec![0u64; noj];
    let mut ojm = vec![0u32; noj];
    for (k, (piece, j)) in oj.iter().enumerate() {
        let j = *j;
        oba[k] = ba[j];
        obu[k] = bu[j];
        obd[k] = bd[j];
        ojm[k] = piece.len() as u32;
        for s in 0..16 {
            let (t, i) = piece[s.min(piece.len() - 1)];
            let base = d_ws + (t * stride) as u64;
            oxp[k * 16 + s] = base;
            oxd[k * 16 + s] = base + (act_off + i * ff * 4) as u64;
            oy0[k * 16 + s] = base + (gu_off + i * ff * 4) as u64;
            oy1[k * 16 + s] = base + (gu_off + (topk + i) * ff * 4) as u64;
            oyd[k * 16 + s] = base + (dn_off + i * n * 4) as u64;
        }
    }
    be.copy_h2d(o_xp, oxp.as_ptr() as *const u8, o_ent * 8).unwrap();
    be.copy_h2d(o_xd, oxd.as_ptr() as *const u8, o_ent * 8).unwrap();
    be.copy_h2d(o_y0, oy0.as_ptr() as *const u8, o_ent * 8).unwrap();
    be.copy_h2d(o_y1, oy1.as_ptr() as *const u8, o_ent * 8).unwrap();
    be.copy_h2d(o_yd, oyd.as_ptr() as *const u8, o_ent * 8).unwrap();
    be.copy_h2d(o_ba, oba.as_ptr() as *const u8, noj * 8).unwrap();
    be.copy_h2d(o_bu, obu.as_ptr() as *const u8, noj * 8).unwrap();
    be.copy_h2d(o_bd, obd.as_ptr() as *const u8, noj * 8).unwrap();
    be.copy_h2d(o_jm, ojm.as_ptr() as *const u8, noj * 4).unwrap();
    be.synchronize().unwrap();

    let dump = |name: &str| -> Vec<u8> {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        let _ = name;
        v
    };
    let zero_rows = |ranges: &[(usize, usize)]| {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        for chunk in v.chunks_mut(stride) {
            for r in ranges {
                for b in chunk[r.0..r.1].iter_mut() {
                    *b = 0;
                }
            }
        }
        be.copy_h2d(d_ws, v.as_ptr(), ws_bytes).unwrap();
        be.synchronize().unwrap();
    };
    let gu_ranges = [(gu_off, gu_off + 2 * topk * ff * 4)];
    let dn_ranges = [(dn_off, dn_off + topk * n * 4)];

    let run_old_gu = || {
        zero_rows(&gu_ranges);
        be.launch_wg(
            "xmx_moe_gu",
            &[
                KernelArg::Ptr(o_xp),
                KernelArg::Ptr(o_y0),
                KernelArg::Ptr(o_y1),
                KernelArg::Ptr(o_ba),
                KernelArg::Ptr(o_bu),
                KernelArg::Ptr(o_jm),
                KernelArg::I32(n as i32),
                KernelArg::I32(2),
                KernelArg::I32(0),
                KernelArg::I32(gate_rb as i32),
                KernelArg::I32(1),
            ],
            [(2 * noj) as u32, 1, 1],
            32,
        )
        .unwrap();
        be.sync_inner().unwrap();
    };
    let suffix = std::env::var("MOE_TQ_SUFFIX").unwrap_or_default();
    let run_new_gu = || {
        zero_rows(&gu_ranges);
        let name = format!("xmx_moe_t{bm}_gu{suffix}");
        be.launch_wg(
            &name,
            &[
                KernelArg::Ptr(d_xp),
                KernelArg::Ptr(d_y0),
                KernelArg::Ptr(d_y1),
                KernelArg::Ptr(d_ba),
                KernelArg::Ptr(d_bu),
                KernelArg::Ptr(d_jm),
                KernelArg::I32(n as i32),
                KernelArg::I32(2),
                KernelArg::I32(grid_m as i32),
                KernelArg::I32(gate_rb as i32),
                KernelArg::I32(1),
            ],
            [(nj * grid_m * 4) as u32, 1, 1],
            32,
        )
        .unwrap();
        be.sync_inner().unwrap();
    };
    let run_old_dn = || {
        zero_rows(&dn_ranges);
        be.launch_wg(
            "xmx_moe_down",
            &[
                KernelArg::Ptr(o_xd),
                KernelArg::Ptr(o_yd),
                KernelArg::Ptr(o_yd),
                KernelArg::Ptr(o_bd),
                KernelArg::Ptr(o_jm),
                KernelArg::I32(ff as i32),
                KernelArg::I32((n / 512) as i32),
                KernelArg::I32(0),
                KernelArg::I32(down_rb as i32),
                KernelArg::I32(0),
            ],
            [((n / 512) * noj) as u32, 1, 1],
            32,
        )
        .unwrap();
        be.sync_inner().unwrap();
    };
    let run_new_dn = || {
        zero_rows(&dn_ranges);
        let name = format!("xmx_moe_t{bm}_down{suffix}");
        be.launch_wg(
            &name,
            &[
                KernelArg::Ptr(d_xd),
                KernelArg::Ptr(d_yd),
                KernelArg::Ptr(d_yd),
                KernelArg::Ptr(d_bd),
                KernelArg::Ptr(d_bu),
                KernelArg::Ptr(d_jm),
                KernelArg::I32(ff as i32),
                KernelArg::I32((n / 256) as i32),
                KernelArg::I32(grid_m as i32),
                KernelArg::I32(down_rb as i32),
                KernelArg::I32(0),
            ],
            [(nj * grid_m * (n / 256)) as u32, 1, 1],
            32,
        )
        .unwrap();
        be.sync_inner().unwrap();
    };
    let compare = |tag: &str, a: &[u8], b: &[u8], ranges: &[(usize, usize)]| -> bool {
        let (mut bad, mut total, mut maxd, mut first) = (0usize, 0usize, 0f32, None);
        for (ct, (ca, cb)) in a.chunks(stride).zip(b.chunks(stride)).enumerate() {
            for r in ranges {
                for (k, (x, y)) in ca[r.0..r.1].chunks_exact(4).zip(cb[r.0..r.1].chunks_exact(4)).enumerate() {
                    let fx = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
                    let fy = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
                    total += 1;
                    if fx.to_bits() != fy.to_bits() {
                        bad += 1;
                        maxd = maxd.max((fx - fy).abs());
                        if first.is_none() {
                            first = Some(format!("token {ct} off {} old={fx:.6e} new={fy:.6e}", r.0 + k * 4));
                        }
                    }
                }
            }
        }
        println!(
            "[{tag}] values={total} mismatches={bad} max_abs_diff={maxd:.3e} first={first:?}"
        );
        bad == 0
    };

    run_old_gu();
    let a = dump("old_gu");
    run_new_gu();
    let b = dump("new_gu");
    // CPU reference for token 0, rank 0 (gate): bf16(x) . dequantised column.
    {
        const KV: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let f16 = |b0: u8, b1: u8| -> f32 {
            let h = (b0 as u16) | ((b1 as u16) << 8);
            let sign = ((h >> 15) & 1) as f32;
            let exp = ((h >> 10) & 0x1f) as u32;
            let mant = (h & 0x3ff) as u32;
            let v = if exp == 0 {
                mant as f32 * 2f32.powi(-24)
            } else {
                (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
            };
            if sign == 1.0 { -v } else { v }
        };
        let bf = |f: f32| -> f32 {
            let u = f.to_bits();
            f32::from_bits(((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16)
        };
        let j0 = jobs
            .iter()
            .position(|&e| by_exp[e].first().map(|&(t, i)| t == 0 && i == 0) == Some(true))
            .expect("token 0 rank 0");
        let e0 = jobs[j0];
        let x: Vec<f32> = (0..n).map(|k| f32::from_le_bytes(ws[k * 4..k * 4 + 4].try_into().unwrap())).collect();
        let cols: Vec<f32> = (0..4)
            .map(|c| {
                let row = &gate[j0 * gb + c * gate_rb..j0 * gb + (c + 1) * gate_rb];
                let mut acc = 0f32;
                for k0 in (0..n).step_by(32) {
                    let bi = k0 >> 8;
                    let ib = (k0 & 255) >> 5;
                    let blk = &row[bi * 136..bi * 136 + 136];
                    let d = f16(blk[0], blk[1]);
                    let sh = blk[2] as u32 | ((blk[3] as u32) << 8);
                    let slb = blk[4 + (ib >> 1)] as u32;
                    let ls = ((slb >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls as i32 - 32) as f32;
                    let qs = &blk[8 + 16 * ib..8 + 16 * ib + 16];
                    for j in 0..16 {
                        let wl = bf(KV[(qs[j] & 15) as usize] as f32 * dl);
                        let wh = bf(KV[(qs[j] >> 4) as usize] as f32 * dl);
                        acc += bf(x[k0 + j]) * wl;
                        acc += bf(x[k0 + 16 + j]) * wh;
                    }
                }
                acc
            })
            .collect();
        let get = |v: &[u8], c: usize| f32::from_le_bytes(v[gu_off + c * 4..gu_off + c * 4 + 4].try_into().unwrap());
        eprintln!(
            "[ref] job {j0} expert {e0} cols 0..4: {:?}  old: {:?}  new: {:?}",
            cols,
            (0..4).map(|c| get(&a, c)).collect::<Vec<_>>(),
            (0..4).map(|c| get(&b, c)).collect::<Vec<_>>()
        );
    }
    {
        let show = |v: &[u8], tag: &str| {
            let cols: Vec<String> = (0..20)
                .map(|c| {
                    let o = gu_off + c * 4;
                    f32::from_le_bytes([v[o], v[o + 1], v[o + 2], v[o + 3]]).to_string()
                })
                .collect();
            eprintln!("[{tag}] token0 gate row cols 0..20: {}", cols.join(" "));
            let x: Vec<f32> = (0..n)
                .map(|k| {
                    let o = k * 4;
                    f32::from_le_bytes([v[o], v[o + 1], v[o + 2], v[o + 3]])
                })
                .collect();
            let _ = x;
        };
        show(&a, "old");
        show(&b, "new");
    }
    let ok_gu = compare("gu", &a, &b, &gu_ranges);
    run_old_dn();
    let a = dump("old_dn");
    run_new_dn();
    let b = dump("new_dn");
    let ok_dn = compare("down", &a, &b, &dn_ranges);
    if ok_gu && ok_dn {
        println!("PASS");
    } else {
        println!("FAIL");
        std::process::exit(1);
    }
}
