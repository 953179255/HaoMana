//! Numeric check + timing of the fused decode MoE mega-kernel
//! (`esimd_moe_mega`) against the CPU reference on real layer-0 experts.
//! Usage: moe_mega_check [model.gguf] [grid] [max_spins]
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::reference::f32_to_bf16_f32;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn rand_f32(seed0: u64, n: usize) -> Vec<f32> {
    let mut seed = seed0;
    let mut x = vec![0f32; n];
    for v in x.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
    }
    x
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        std::env::var("HAOMANA_MODEL")
            .unwrap_or_else(|_| "G:/AI/strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into())
    });
    let grid: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let max_spins: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(20_000_000);
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    let (n, ff) = (2048usize, 512usize);
    let topk = 8usize;
    let exps: Vec<usize> = vec![3, 17, 42, 100, 150, 200, 220, 255];
    let h = exps.len();

    let gate = Weight::new(&g, "blk.0.ffn_gate_exps.weight").expect("gate");
    let up = Weight::new(&g, "blk.0.ffn_up_exps.weight").expect("up");
    let down = Weight::new(&g, "blk.0.ffn_down_exps.weight").expect("down");
    let gate_rb = gate.row_bytes;
    let down_rb = down.row_bytes;
    let gate_bytes = ff * gate_rb;
    let up_bytes = ff * gate_rb;
    let down_bytes = n * down_rb;
    let slot = gate_bytes + up_bytes + down_bytes;

    let raw = be.alloc_device(slot * h + 64).expect("alloc rec");
    let base0 = raw + 32;
    let mut rec = vec![0u8; slot * h];
    for (i, &e) in exps.iter().enumerate() {
        let dst = i * slot;
        rec[dst..dst + gate_bytes].copy_from_slice(gate.rows_bytes(e * ff, ff));
        rec[dst + gate_bytes..dst + gate_bytes + up_bytes]
            .copy_from_slice(up.rows_bytes(e * ff, ff));
        rec[dst + gate_bytes + up_bytes..dst + slot].copy_from_slice(down.rows_bytes(e * n, n));
    }
    be.copy_h2d(base0, rec.as_ptr(), rec.len()).expect("h2d rec");
    let bases: Vec<u64> = (0..h).map(|i| base0 + (i * slot) as u64).collect();

    let x_host = rand_f32(0xabc, n);
    let x = be.alloc_device(n * 4).expect("alloc x");
    be.copy_h2d(x, x_host.as_ptr() as *const u8, n * 4).expect("h2d x");

    // CPU reference acts/downs.
    let mut acts_ref = vec![0f32; (h + 1) * ff];
    let mut downs_ref = vec![0f32; (h + 1) * n];
    for (ei, &e) in exps.iter().enumerate() {
        let gw = gate.rows(e * ff, ff);
        let uw = up.rows(e * ff, ff);
        let gv = gw.gemv_vec(&x_host).expect("cpu gate");
        let uv = uw.gemv_vec(&x_host).expect("cpu up");
        for j in 0..ff {
            let a = gv[j] / (1.0 + (-gv[j]).exp());
            acts_ref[ei * ff + j] = f32_to_bf16_f32(a * uv[j]);
        }
        let dw = down.rows(e * n, n);
        let dv = dw.gemv_vec(&acts_ref[ei * ff..(ei + 1) * ff]).expect("cpu down");
        downs_ref[ei * n..(ei + 1) * n].copy_from_slice(&dv);
    }

    let acts = be.alloc_device((h + 1) * ff * 4 + 256).expect("acts");
    let downs = be.alloc_device((h + 1) * n * 4 + 256).expect("downs");
    let sg_off = 2 * topk * ff;
    let gu = be.alloc_device((sg_off + 2 * ff) * 4).expect("gu");
    let gil = be.alloc_device(n * 4).expect("gil");
    let g_gate = be.alloc_device(4).expect("ggate");
    let shared_row_bytes = (ff / 32) * 34;
    let shared_w = be.alloc_device(n * shared_row_bytes + 64).expect("shared");
    let y = be.alloc_device(n * 4).expect("y");
    let cpu_partial = be.alloc_device(n * 4).expect("partial");
    let bar = be.alloc_device(512).expect("bar");
    let flag = be.alloc_device(64).expect("flag");
    let zeros = vec![0u8; 512];
    be.copy_h2d(bar, zeros.as_ptr(), 512).expect("zero bar");
    be.copy_h2d(flag, zeros.as_ptr(), 64).expect("zero flag");
    be.copy_h2d(gil, vec![0u8; n * 4].as_ptr(), n * 4).expect("zero gil");
    be.copy_h2d(shared_w, vec![0u8; n * shared_row_bytes].as_ptr(), n * shared_row_bytes)
        .expect("zero shared");
    be.sync_inner().expect("sync");

    let weights = [0.15f32, 0.05, 0.2, 0.1, 0.08, 0.12, 0.18, 0.12];
    let bsel = |i: usize| -> u64 { if i < h { bases[i] } else { 0 } };
    let wsel = |i: usize| -> f32 { if i < h { weights[i] } else { 0.0 } };
    let mut args: Vec<KernelArg> = vec![KernelArg::Ptr(acts), KernelArg::Ptr(x)];
    for i in 0..8 {
        args.push(KernelArg::U64(bsel(i)));
    }
    args.extend([
        KernelArg::U32(n as u32),
        KernelArg::U32(ff as u32),
        KernelArg::U32(h as u32),
        KernelArg::U32(gate_bytes as u32),
        KernelArg::U32(gate_rb as u32),
        KernelArg::Ptr(gu),
        KernelArg::Ptr(gil),
        KernelArg::Ptr(g_gate),
        KernelArg::U32(sg_off as u32),
        KernelArg::U32((h * ff) as u32),
        KernelArg::Ptr(downs),
        KernelArg::Ptr(shared_w),
        KernelArg::U32((gate_bytes + up_bytes) as u32),
        KernelArg::U32(shared_row_bytes as u32),
        KernelArg::U32(down_rb as u32),
        KernelArg::Ptr(y),
        KernelArg::Ptr(cpu_partial),
        KernelArg::U32(0),
    ]);
    for i in 0..8 {
        args.push(KernelArg::F32(wsel(i)));
    }
    args.extend([
        KernelArg::Ptr(bar),
        KernelArg::U32(1),
        KernelArg::U32(grid),
        KernelArg::U32(max_spins),
        KernelArg::Ptr(flag),
    ]);
    let iters: u32 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    if iters > 1 {
        // steady-state per-launch time of the mega kernel (no CPU wait)
        for g in 1..=iters {
            let a = args.len() - 4;
            args[a] = KernelArg::U32(g);
        }
        // args: [... bar, gen, grid, max_spins, flag] -> gen index is len-4? fixed below
        let mut targs = args.clone();
        let n_args = targs.len();
        // indices: bar at len-4? fields: ..., w7, bar, gen, grid, max_spins, flag
        let gen_idx = n_args - 4;
        let _ = gen_idx;
        let t = Instant::now();
        for g in 1..=iters {
            targs[gen_idx] = KernelArg::U32(g);
            be.launch_wg("esimd_moe_mega", &targs, [grid, 1, 1], 32).expect("mega");
        }
        be.sync_inner().expect("sync");
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("[mega_bench] mega grid={grid} avg={us:.1}us/launch");
        return;
    }
    let t = Instant::now();
    be.launch_wg("esimd_moe_mega", &args, [grid, 1, 1], 32).expect("mega");
    be.append_barrier().expect("barrier");
    be.sync_inner().expect("sync");
    let ms = t.elapsed().as_secs_f64() * 1e3;

    let mut acts_gpu = vec![0f32; (h + 1) * ff];
    be.copy_d2h(acts_gpu.as_mut_ptr() as *mut u8, acts, acts_gpu.len() * 4).expect("d2h acts");
    let mut downs_gpu = vec![0f32; (h + 1) * n];
    be.copy_d2h(downs_gpu.as_mut_ptr() as *mut u8, downs, downs_gpu.len() * 4).expect("d2h downs");
    let mut y_gpu = vec![0f32; n];
    be.copy_d2h(y_gpu.as_mut_ptr() as *mut u8, y, n * 4).expect("d2h y");
    let mut gg = [0f32; 1];
    be.copy_d2h(gg.as_mut_ptr() as *mut u8, g_gate, 4).expect("d2h gg");
    let mut barh = vec![0u32; 64];
    be.copy_d2h(barh.as_mut_ptr() as *mut u8, bar, 256).expect("d2h bar");

    let rel_err = |a: &[f32], b: &[f32]| -> f64 {
        let mut es = 0f64;
        let mut rs = 0f64;
        for i in 0..a.len() {
            let d = (a[i] - b[i]) as f64;
            es += d * d;
            rs += (b[i] as f64) * (b[i] as f64);
        }
        (es / rs.max(1e-30)).sqrt()
    };
    let el_acts = rel_err(&acts_gpu[..h * ff], &acts_ref[..h * ff]);
    let el_down = rel_err(&downs_gpu[..h * n], &downs_ref[..h * n]);
    // combine reference: g_gate = sigmoid(0) = 0.5 (gil zero); shared down = 0.
    let y_ref: Vec<f32> = (0..n)
        .map(|j| {
            let v = 0.0f32 * 0.5
                + weights.iter().enumerate().map(|(i, w)| w * downs_ref[i * n + j]).sum::<f32>();
            f32_to_bf16_f32(v)
        })
        .collect();
    let el_y = rel_err(&y_gpu, &y_ref);
    println!(
        "[mega_check] grid={grid} {ms:.1}ms acts_rel={el_acts:.3e} downs_rel={el_down:.3e} y_rel={el_y:.3e} gg={:.5} bar0={} bar16={} timeout_flag={}",
        gg[0], barh[0], barh[16], barh[32]
    );
    if el_y > 1e-2 {
        for j in 0..6 {
            println!("  y[{j}] gpu={:.6} ref={:.6}  acts gpu={:.6} ref={:.6}", y_gpu[j], y_ref[j], acts_gpu[j], acts_ref[j]);
        }
    }
}
