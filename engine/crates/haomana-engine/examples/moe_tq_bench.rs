//! Microbenchmark for the tiled stream MoE XMX kernels (`xmx_moe_t{BM}_{gu,down}`)
//! on the real routing/layout shape: `tokens` token rows at `stride_kb` KiB
//! stride, each routed to 8 distinct experts, random bytes as weights.
//!
//! Usage: `moe_tq_bench [bm] [tokens] [flags] [iters] [stride_kb] [n_experts]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let bm: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let tokens: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(3887);
    let flags: i32 = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let iters: u32 = argv.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    let stride_kb: usize = argv.get(5).and_then(|s| s.parse().ok()).unwrap_or(138);
    let n_exp: usize = argv.get(6).and_then(|s| s.parse().ok()).unwrap_or(256);
    let topk = 8usize;
    // Qwen4-35B-A3B expert shapes: gate/up [512][2048] IQ4_XS (1088 B per
    // row), down [2048][512] Q4_K (288 B per row).
    let (n, ff) = (2048usize, 512usize);
    let (gate_rb, down_rb) = (1088usize, 288usize);
    let gb = 512 * gate_rb;
    let db = 2048 * down_rb;
    // Token workspace like the prefill batch: mixed row, then per-rank
    // gate/up (2 x ff), act (ff) and down (n) rows.
    let stride = stride_kb * 1024;
    let gu_off = n * 4;
    let act_off = gu_off + 2 * topk * ff * 4;
    let dn_off = act_off + topk * ff * 4;
    assert!(dn_off + topk * n * 4 <= stride, "workspace row too small");

    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    // Routing: per token `topk` distinct experts.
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
    let max_rows = by_exp.iter().map(|v| v.len()).max().unwrap_or(1);
    let grid_m = max_rows.div_ceil(bm);
    let slots = bm * grid_m;
    let nj = jobs.len();

    let ws_bytes = tokens * stride;
    let d_ws = be.alloc_device(ws_bytes).unwrap();
    {
        let zero = vec![0u8; 8 << 20];
        let mut off = 0usize;
        while off < ws_bytes {
            let len = zero.len().min(ws_bytes - off);
            be.copy_h2d(d_ws + off as u64, zero.as_ptr(), len).unwrap();
            off += len;
        }
    }
    let d_gate = be.alloc_device(nj * gb).unwrap();
    let d_up = be.alloc_device(nj * gb).unwrap();
    let d_down = be.alloc_device(nj * db).unwrap();
    let ent = nj * slots;
    let d_xp = be.alloc_device(ent * 8).unwrap();
    let d_xd = be.alloc_device(ent * 8).unwrap();
    let d_y0 = be.alloc_device(ent * 8).unwrap();
    let d_y1 = be.alloc_device(ent * 8).unwrap();
    let d_yd = be.alloc_device(ent * 8).unwrap();
    let d_ba = be.alloc_device(nj * 8).unwrap();
    let d_bu = be.alloc_device(nj * 8).unwrap();
    let d_bd = be.alloc_device(nj * 8).unwrap();
    let d_jm = be.alloc_device(2 * nj * 4).unwrap();
    // Weights: every row starts with a zeroed header (finite scales), the
    // rest is random payload.
    let mut row = |hdr: usize, rb: usize| {
        let mut v = vec![0u8; rb];
        for b in v[hdr..].iter_mut() {
            *b = rnd() as u8;
        }
        v
    };
    for (d, nj_, total, rb, hdr) in [
        (d_gate, nj, gb, gate_rb, 8usize),
        (d_up, nj, gb, gate_rb, 8),
        (d_down, nj, db, down_rb, 4),
    ] {
        let r = row(hdr, rb);
        let _ = nj_;
        let mut pattern = Vec::with_capacity(total);
        while pattern.len() < total {
            pattern.extend_from_slice(&r);
        }
        be.copy_h2d(d, pattern.as_ptr(), total).unwrap();
    }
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
        ba[j] = d_gate + ((j * gb) as u64);
        bu[j] = d_up + ((j * gb) as u64);
        bd[j] = d_down + ((j * db) as u64);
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
    be.synchronize().unwrap();

    let suffix = std::env::var("MOE_TQ_SUFFIX").unwrap_or_default();
    let gu_name = format!("xmx_moe_t{bm}_gu{suffix}");
    let dn_name = format!("xmx_moe_t{bm}_down{suffix}");
    let gu_args = vec![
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
        KernelArg::I32(flags),
    ];
    let dn_args = vec![
        KernelArg::Ptr(d_xd),
        KernelArg::Ptr(d_yd),
        KernelArg::Ptr(d_yd),
        KernelArg::Ptr(d_bd),
        KernelArg::Ptr(d_bu),
        KernelArg::Ptr(d_jm),
        KernelArg::I32(ff as i32),
        KernelArg::I32(8),
        KernelArg::I32(grid_m as i32),
        KernelArg::I32(down_rb as i32),
        KernelArg::I32(flags & !1),
    ];
    let groups_gu = (nj * grid_m * 4) as u32;
    let groups_dn = (nj * grid_m * 8) as u32;
    let mut run = |name: &str, args: &[KernelArg], groups: u32| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..iters {
            let t = std::time::Instant::now();
            be.launch_wg(name, args, [groups, 1, 1], 32).unwrap();
            be.sync_inner().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        best
    };
    run(&gu_name, &gu_args, groups_gu);
    run(&dn_name, &dn_args, groups_dn);
    let t_gu = run(&gu_name, &gu_args, groups_gu);
    let t_dn = run(&dn_name, &dn_args, groups_dn);
    let uses: f64 = by_exp.iter().map(|v| v.len()).sum::<usize>() as f64;
    let flops_gu = uses * 2.0 * (2.0 * ff as f64 * n as f64) * 2.0;
    let flops_dn = uses * 2.0 * (n as f64 * ff as f64) * 2.0;
    println!(
        "bm={bm} tokens={tokens} jobs={nj} max_rows={max_rows} grid_m={grid_m} stride={stride_kb}K flags={flags}: gu {t_gu:.3} ms ({:.1} TFLOPS), down {t_dn:.3} ms ({:.1} TFLOPS)",
        flops_gu / (t_gu * 1e-3) / 1e12,
        flops_dn / (t_dn * 1e-3) / 1e12
    );
}
