//! Zero-copy test: run the tiled stream MoE XMX kernels with expert weights in
//! pinned host memory (CPU-readable, GPU directly dereferences) vs device VRAM.
//! Usage: `zc_moe_bench [bm] [tokens] [nexp] [reps]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let bm: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let tokens: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_exp: usize = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let reps: usize = argv.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    let (topk, n, ff) = (8usize, 2048usize, 512usize);
    let (gate_rb, down_rb) = (1088usize, 288usize);
    let gb = 512 * gate_rb;
    let db = 2048 * down_rb;
    let stride = 138 * 1024usize;
    let gu_off = n * 4;
    let act_off = gu_off + 2 * topk * ff * 4;
    let dn_off = act_off + topk * ff * 4;

    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    // deterministic routing (cluster-ish like real MoE so rows/expert vary)
    let mut by_exp: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_exp];
    for t in 0..tokens {
        let mut picked: Vec<usize> = Vec::new();
        while picked.len() < topk {
            let e = ((rnd() as usize) % 4 + (rnd() as usize) * 16 + picked.len() * 7) % n_exp;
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

    let ws_bytes = tokens * stride;
    let d_ws = be.alloc_device(ws_bytes).unwrap();
    let mut ws = vec![0u8; ws_bytes];
    for chunk in ws.chunks_mut(stride) {
        for (k, v) in chunk[..n * 4].chunks_exact_mut(4).enumerate() {
            let f = (((k % 13) as f32) - 6.0) / 4.0 + ((k * 7 % 97) as f32) * 0.01;
            v.copy_from_slice(&f.to_le_bytes());
        }
        for v in chunk[act_off..act_off + topk * ff * 4].chunks_exact_mut(4) {
            let f = ((rnd() >> 8) as f32 / 16777216.0 - 0.5) * 2.0;
            v.copy_from_slice(&f.to_le_bytes());
        }
    }
    be.copy_h2d(d_ws, ws.as_ptr(), ws_bytes).unwrap();

    let mk = |total: usize, rb: usize, hdr: usize, rnd: &mut dyn FnMut() -> u32| -> Vec<u8> {
        let mut v = vec![0u8; total];
        for b in v[hdr..].iter_mut() {
            *b = rnd() as u8;
        }
        for row in v.chunks_mut(rb) {
            for blk in row.chunks_mut(136.min(rb)) {
                blk[0] = 0;
                blk[1] = 0x20;
                blk[2] = 0x55;
                blk[3] = 0x55;
                if rb == 144 && blk.len() >= 4 {
                    blk[0] = 0;
                    blk[1] = 0x3c;
                }
            }
        }
        v
    };
    let gate = mk(nj * gb, gate_rb, 8, &mut rnd);
    let up = mk(nj * gb, gate_rb, 8, &mut rnd);
    let down = mk(nj * db, down_rb, 4, &mut rnd);

    // pinned host buffers (zero-copy source)
    let p_gate = be.alloc_host_pinned(gate.len()).unwrap();
    let p_up = be.alloc_host_pinned(up.len()).unwrap();
    let p_down = be.alloc_host_pinned(down.len()).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(gate.as_ptr(), p_gate as *mut u8, gate.len());
        std::ptr::copy_nonoverlapping(up.as_ptr(), p_up as *mut u8, up.len());
        std::ptr::copy_nonoverlapping(down.as_ptr(), p_down as *mut u8, down.len());
    }
    // device copies
    let d_gate = be.alloc_device(gate.len()).unwrap();
    let d_up = be.alloc_device(up.len()).unwrap();
    let d_down = be.alloc_device(down.len()).unwrap();
    be.copy_h2d(d_gate, gate.as_ptr(), gate.len()).unwrap();
    be.copy_h2d(d_up, up.as_ptr(), up.len()).unwrap();
    be.copy_h2d(d_down, down.as_ptr(), down.len()).unwrap();

    let ent = nj * bm * grid_m;
    let alloc_u64 = |n: usize| be.alloc_device(n * 8).unwrap();
    let d_xp = alloc_u64(ent);
    let d_xd = alloc_u64(ent);
    let d_y0 = alloc_u64(ent);
    let d_y1 = alloc_u64(ent);
    let d_yd = alloc_u64(ent);
    let d_ba = alloc_u64(nj);
    let d_bu = alloc_u64(nj);
    let d_bd = alloc_u64(nj);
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
    be.copy_h2d(d_jm, jm.as_ptr() as *const u8, 2 * nj * 4).unwrap();

    let run_gu = |gate_base: u64, up_base: u64, t: &mut f64| {
        let mut ba = vec![0u64; nj];
        let mut bu = vec![0u64; nj];
        for j in 0..nj {
            ba[j] = gate_base + (j * gb) as u64;
            bu[j] = up_base + (j * gb) as u64;
        }
        be.copy_h2d(d_ba, ba.as_ptr() as *const u8, nj * 8).unwrap();
        be.copy_h2d(d_bu, bu.as_ptr() as *const u8, nj * 8).unwrap();
        be.synchronize().unwrap();
        let name = format!("xmx_moe_t{bm}_gu");
        let t0 = Instant::now();
        for _ in 0..reps {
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
                    KernelArg::I32(ff as i32 / 256),
                    KernelArg::I32(grid_m as i32),
                    KernelArg::I32(gate_rb as i32),
                    KernelArg::I32(1),
                ],
                [(nj * grid_m * (ff / 256) * 2) as u32, 1, 1],
                32,
            )
            .unwrap();
            be.sync_inner().unwrap();
        }
        *t = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    };
    let run_dn = |down_base: u64, t: &mut f64| {
        let mut bd = vec![0u64; nj];
        for j in 0..nj {
            bd[j] = down_base + (j * db) as u64;
        }
        be.copy_h2d(d_bd, bd.as_ptr() as *const u8, nj * 8).unwrap();
        be.synchronize().unwrap();
        let name = format!("xmx_moe_t{bm}_down");
        let t0 = Instant::now();
        for _ in 0..reps {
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
        }
        *t = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    };

    let mut t_dev_gu = 0f64;
    let mut t_pin_gu = 0f64;
    run_gu(d_gate, d_up, &mut t_dev_gu);
    let gu_dev = {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        v
    };
    // zero gu output and rerun from pinned (bitwise compare needs same input state:
    // gu output does not feed gate/up so just compare the whole gu region; the
    // kernel overwrites it deterministically)
    run_gu(p_gate as u64, p_up as u64, &mut t_pin_gu);
    let gu_pin = {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        v
    };
    let mut t_dev_dn = 0f64;
    let mut t_pin_dn = 0f64;
    // reset acts/gu from device's deterministic state: re-run dev gu first
    let mut tmp = 0f64;
    run_gu(d_gate, d_up, &mut tmp);
    run_dn(d_down, &mut t_dev_dn);
    let dn_dev = {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        v
    };
    run_gu(d_gate, d_up, &mut tmp);
    run_dn(p_down as u64, &mut t_pin_dn);
    let dn_pin = {
        let mut v = vec![0u8; ws_bytes];
        be.copy_d2h(v.as_mut_ptr(), d_ws, ws_bytes).unwrap();
        be.synchronize().unwrap();
        v
    };
    let cmp = |a: &[u8], b: &[u8], r: (usize, usize)| -> (usize, f32) {
        let (mut bad, mut maxd) = (0usize, 0f32);
        for (ca, cb) in a.chunks(stride).zip(b.chunks(stride)) {
            for (x, y) in ca[r.0..r.1].chunks_exact(4).zip(cb[r.0..r.1].chunks_exact(4)) {
                let fx = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
                let fy = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
                if fx.to_bits() != fy.to_bits() {
                    bad += 1;
                    maxd = maxd.max((fx - fy).abs());
                }
            }
        }
        (bad, maxd)
    };
    let (bgu, dgu) = cmp(&gu_dev, &gu_pin, (gu_off, gu_off + 2 * topk * ff * 4));
    let (bdn, ddn) = cmp(&dn_dev, &dn_pin, (dn_off, dn_off + topk * n * 4));
    let gu_bytes = (nj * (gb + gb)) as f64;
    let dn_bytes = (nj * db) as f64;
    println!(
        "jobs={nj} max_rows={max_rows} grid_m={grid_m} bm={bm} tokens={tokens} exp={n_exp}"
    );
    println!(
        "gu  : dev {:.3} ms ({:.1} GB/s) | pinned {:.3} ms ({:.1} GB/s) | bad={bgu} maxd={dgu:.3e}",
        t_dev_gu,
        gu_bytes / 1e6 / t_dev_gu,
        t_pin_gu,
        gu_bytes / 1e6 / t_pin_gu
    );
    println!(
        "down: dev {:.3} ms ({:.1} GB/s) | pinned {:.3} ms ({:.1} GB/s) | bad={bdn} maxd={ddn:.3e}",
        t_dev_dn,
        dn_bytes / 1e6 / t_dev_dn,
        t_pin_dn,
        dn_bytes / 1e6 / t_pin_dn
    );
}
