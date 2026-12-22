//! Prefill sparse QSA attention micro-benchmark: times
//! hm_qsa_attn_v2_sel_grp8b on realistic f400-like geometry (m tokens,
//! n_kv = pos0+b+1, n_sel = min(n_kv, width_cap)) and reports effective
//! bandwidth over the gathered K/V rows.
//!
//! Usage: qsa_sel_bench [pos0] [m] [width] [iters] [kernel]
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let pos0: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let m: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let width: usize = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(2051);
    let iters: usize = argv.get(4).and_then(|s| s.parse().ok()).unwrap_or(10);
    let kname = argv.get(5).cloned().unwrap_or_else(|| "hm_qsa_attn_v2_sel_grp8b".into());
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    let group = nh / nkv;
    let max_ctx = pos0 + m + 64;
    let stride = 8192usize; // ws slot floats (>= nh*2*hd = 8192)
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
    };
    let qn: Vec<f32> = (0..m * stride).map(|_| rnd()).collect();
    let q_full: Vec<f32> = (0..m * stride).map(|_| rnd()).collect();
    let k_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    let v_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    // block-selected ids: 4-cell blocks evenly spread, sorted (like qsa_select_cells)
    let nblk = width / 4;
    let mut ids: Vec<u32> = Vec::with_capacity(m * width);
    for b in 0..m {
        let n_kv = pos0 + b + 1;
        let n_sel = n_kv.min(width);
        let nb = n_sel / 4;
        let mut v: Vec<u32> = (0..nb).map(|i| ((i as u64 * (n_kv as u64 / 4)) / nb as u64) as u32 * 4).collect();
        v.sort_unstable();
        let mut out = Vec::new();
        'o: for blk in v { for k in 0..4u32 { if out.len() == n_sel { break 'o; } out.push(blk + k); } }
        while out.len() < width { out.push((n_kv.saturating_sub(1)) as u32); }
        ids.extend_from_slice(&out);
    }
    let _ = nblk;
    let alloc = |v: &[f32]| {
        let d = be.alloc_device(v.len() * 4).unwrap();
        be.copy_h2d(d, v.as_ptr() as *const u8, v.len() * 4).unwrap();
        d
    };
    let d_qn = alloc(&qn);
    let d_qf = alloc(&q_full);
    let d_k = alloc(&k_cache);
    let d_v = alloc(&v_cache);
    // bf16 variant: K/V rounded to bf16 on the host (so the f32 and bf16
    // kernels must agree bitwise) and stored as ushort rows.
    let to_bf16 = |v: &[f32]| -> Vec<u16> {
        v.iter()
            .map(|&x| {
                let b = x.to_bits();
                let r = 0x7fffu32.wrapping_add((b >> 16) & 1);
                ((b + r) >> 16) as u16
            })
            .collect()
    };
    let is_xmx = kname.starts_with("xmx_");
    let is16 = kname.contains("16") || is_xmx;
    let (d_k16, d_v16) = if is16 {
        let k16 = to_bf16(&k_cache);
        let v16 = to_bf16(&v_cache);
        let a = be.alloc_device(k16.len() * 2).unwrap();
        let b = be.alloc_device(v16.len() * 2).unwrap();
        be.copy_h2d(a, k16.as_ptr() as *const u8, k16.len() * 2).unwrap();
        be.copy_h2d(b, v16.as_ptr() as *const u8, v16.len() * 2).unwrap();
        (a, b)
    } else {
        (0, 0)
    };
    let d_ids = be.alloc_device(ids.len() * 4).unwrap();
    be.copy_h2d(d_ids, ids.as_ptr() as *const u8, ids.len() * 4).unwrap();
    let d_attn = be.alloc_device(m * stride * 4).unwrap();
    be.synchronize().unwrap();
    let (pk, pv) = if is16 { (d_k16, d_v16) } else { (d_k, d_v) };
    let args = vec![
        KernelArg::Ptr(d_attn),
        KernelArg::Ptr(d_ids),
        KernelArg::Ptr(d_qn),
        KernelArg::Ptr(d_qf),
        KernelArg::Ptr(pk),
        KernelArg::Ptr(pv),
        KernelArg::U32(pos0 as u32),
        KernelArg::U32(nkv as u32),
        KernelArg::U32(hd as u32),
        KernelArg::U32(group as u32),
        KernelArg::U32(width as u32),
        KernelArg::F32(scale),
        KernelArg::U32(stride as u32),
    ];
    let gx = if kname.contains("sel_mt") && !kname.contains("grp") { nh } else { nkv };
    let grid = if is_xmx { [(nkv * m) as u32, 1, 1] } else { [gx as u32, m as u32, 1] };
    let wgsz = if is_xmx { 32 } else { 256 };
    for _ in 0..2 {
        be.launch_wg(&kname, &args, grid, wgsz).unwrap();
    }
    be.synchronize().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..iters {
        be.launch_wg(&kname, &args, grid, wgsz).unwrap();
    }
    be.synchronize().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    // unique K/V bytes touched (8 heads share K/V per kv head; 2 kv heads)
    let sel_tot: usize = (0..m).map(|b| (pos0 + b + 1).min(width)).sum();
    let bytes = sel_tot * nkv * hd * 4 * 2;
    println!(
        "{kname} pos0={pos0} m={m} width={width}: {ms:.3} ms ({:.1} GB/s unique K+V, {:.2} ms/tok)",
        bytes as f64 / (ms * 1e-3) / 1e9,
        ms / m as f64
    );
    if is16 {
        // Bitwise check vs the f32 kernel on bf16-rounded K/V.
        let k16: Vec<u16> = to_bf16(&k_cache);
        let v16: Vec<u16> = to_bf16(&v_cache);
        let kf: Vec<f32> = k16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let vf: Vec<f32> = v16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let dkf = alloc(&kf);
        let dvf = alloc(&vf);
        let d_ref = be.alloc_device(m * stride * 4).unwrap();
        let d_bf = be.alloc_device(m * stride * 4).unwrap();
        let a_ref = vec![
            KernelArg::Ptr(d_ref), KernelArg::Ptr(d_ids), KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf), KernelArg::Ptr(dkf), KernelArg::Ptr(dvf),
            KernelArg::U32(pos0 as u32), KernelArg::U32(nkv as u32), KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32), KernelArg::U32(width as u32), KernelArg::F32(scale),
            KernelArg::U32(stride as u32),
        ];
        let a_bf = vec![
            KernelArg::Ptr(d_bf), KernelArg::Ptr(d_ids), KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf), KernelArg::Ptr(d_k16), KernelArg::Ptr(d_v16),
            KernelArg::U32(pos0 as u32), KernelArg::U32(nkv as u32), KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32), KernelArg::U32(width as u32), KernelArg::F32(scale),
            KernelArg::U32(stride as u32),
        ];
        be.launch_wg("hm_qsa_attn_v2_sel_grp8b", &a_ref, [nkv as u32, m as u32, 1], 256).unwrap();
        be.launch_wg(&kname, &a_bf, grid, wgsz).unwrap();
        be.synchronize().unwrap();
        let mut r = vec![0u8; m * stride * 4];
        let mut b = vec![0u8; m * stride * 4];
        be.copy_d2h(r.as_mut_ptr(), d_ref, r.len()).unwrap();
        be.copy_d2h(b.as_mut_ptr(), d_bf, b.len()).unwrap();
        let rf: &[f32] = unsafe { std::slice::from_raw_parts(r.as_ptr() as *const f32, m * stride) };
        let bf: &[f32] = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, m * stride) };
        let mut diff = 0usize;
        let mut maxd = 0f32;
        for i in 0..m * stride {
            if rf[i].to_bits() != bf[i].to_bits() {
                diff += 1;
                let d = (rf[i] - bf[i]).abs();
                if d > maxd { maxd = d; }
            }
        }
        println!("  vs f32 kernel (bf16-rounded KV): {diff} differing floats, max_abs={maxd:e}");
        if std::env::var_os("QSA_BENCH_DBG").is_some() {
            for h in 0..2 {
                let o = h * hd;
                let r = rf[o];
                let b = bf[o];
                println!("   head{h}: ref={r:e} bf={b:e} ratio={:.4}", if r.abs() > 0.0 { b / r } else { 0.0 });
            }
        }
    }
}
