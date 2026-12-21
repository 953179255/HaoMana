//! Numeric check of the ESIMD decode MoE kernels (`esimd_moe_gu_act`,
//! `esimd_moe_down`) against the CPU reference on real layer-0 experts.
//! Usage: moe_esimd_check [model.gguf]

use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::reference::f32_to_bf16_f32;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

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
            .unwrap_or_else(|_| "models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into())
    });
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    let (n, ff) = (2048usize, 512usize);
    let topk = 8usize;
    let exps: Vec<usize> = vec![3, 17]; // two experts, h = 2
    let h = exps.len();

    let gate = Weight::new(&g, "blk.0.ffn_gate_exps.weight").expect("gate");
    let up = Weight::new(&g, "blk.0.ffn_up_exps.weight").expect("up");
    let down = Weight::new(&g, "blk.0.ffn_down_exps.weight").expect("down");
    let gate_rb = gate.row_bytes;
    let up_rb = up.row_bytes;
    let down_rb = down.row_bytes;
    let gate_bytes = ff * gate_rb;
    let up_bytes = ff * up_rb;
    let down_bytes = n * down_rb;
    let slot = gate_bytes + up_bytes + down_bytes;
    println!(
        "[moe_check] gate_rb={gate_rb} up_rb={up_rb} down_rb={down_rb} slot={slot} ty={}/{}/{}",
        gate.ty, up.ty, down.ty
    );

    // One device record per expert: gate | up | down.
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

    // x = mixed (n floats), bf16-rounded like the engine's mixed buffer.
    let x_host = rand_f32(0xabc, n);
    let x = be.alloc_device(n * 4).expect("alloc x");
    be.copy_h2d(x, x_host.as_ptr() as *const u8, n * 4).expect("h2d x");

    // CPU reference: acts[e*ff + j] = bf16(silu(g)*u); y[e*n + r] = dot(down, acts).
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

    // Device buffers: acts[(h+1)*ff], downs[(h+1)*n], gu[(2*topk+2)*ff] (shared at sg_off),
    // gil (n floats), g_gate (1 float).
    let acts = be.alloc_device((h + 1) * ff * 4).expect("acts");
    let downs = be.alloc_device((h + 1) * n * 4).expect("downs");
    let sg_off = 2 * topk * ff;
    let gu = be.alloc_device((sg_off + 2 * ff) * 4).expect("gu");
    let gil = be.alloc_device(n * 4).expect("gil");
    let g_gate = be.alloc_device(4).expect("ggate");
    let shared_row_bytes = (ff / 32) * 34; // Q8_0, K = ff
    let shared_w = be.alloc_device(n * shared_row_bytes + 64).expect("shared");
    be.copy_h2d(gil, vec![0u8; n * 4].as_ptr(), n * 4).expect("zero gil");
    be.copy_h2d(shared_w, vec![0u8; n * shared_row_bytes].as_ptr(), n * shared_row_bytes).expect("zero shared");
    // sentinel so a no-op launch is visible
    be.copy_h2d(acts, vec![1234f32; (h + 1) * ff].as_ptr() as *const u8, (h + 1) * ff * 4).expect("sentinel");
    be.sync_inner().expect("sync");

    // ---- esimd_moe_gu_act
    let bsel = |i: usize| -> u64 { if i < h { bases[i] } else { 0 } };
    let mut args: Vec<KernelArg> = vec![
        KernelArg::Ptr(acts),
        KernelArg::Ptr(x),
    ];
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
    ]);
    let grid = ((h * ff / 2).div_ceil(32) + 2) as u32;
    be.launch_wg("esimd_moe_gu_act", &args, [grid, 1, 1], 32).expect("gu_act");
    be.sync_inner().expect("sync");

    let mut acts_gpu = vec![0f32; (h + 1) * ff];
    be.copy_d2h(acts_gpu.as_mut_ptr() as *mut u8, acts, acts_gpu.len() * 4).expect("d2h acts");
    let mut max_abs = 0f32;
    let mut err_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..h * ff {
        let d = (acts_gpu[i] - acts_ref[i]).abs();
        max_abs = max_abs.max(d);
        err_sq += (d as f64) * (d as f64);
        ref_sq += (acts_ref[i] as f64) * (acts_ref[i] as f64);
    }
    let rel = (err_sq / ref_sq.max(1e-30)).sqrt();
    let gpu_max = acts_gpu.iter().take(h * ff).fold(0f32, |a, &b| a.max(b.abs()));
    let mut gg = [0f32; 1];
    be.copy_d2h(gg.as_mut_ptr() as *mut u8, g_gate, 4).expect("d2h gg");
    println!("[moe_check] gu_act acts: max_abs={max_abs:.4e} rel_l2={rel:.4e} gpu_max={gpu_max:.6e} gg={:.4e}", gg[0]);
    println!("[moe_check] sentinel check acts[0..4]={:?} acts_shared[0..4]={:?}", &acts_gpu[0..4], &acts_gpu[h*ff..h*ff+4]);
    if rel > 1e-3 {
        for j in 0..8 {
            println!("  row {j}: gpu={:.5} cpu={:.5}", acts_gpu[j], acts_ref[j]);
        }
    }

    // ---- esimd_moe_down
    let mut dargs: Vec<KernelArg> = vec![
        KernelArg::Ptr(downs),
        KernelArg::Ptr(acts),
    ];
    for i in 0..8 {
        dargs.push(KernelArg::U64(bsel(i)));
    }
    dargs.extend([
        KernelArg::Ptr(shared_w),
        KernelArg::U32((gate_bytes + up_bytes) as u32),
        KernelArg::U32(shared_row_bytes as u32),
        KernelArg::U32(ff as u32),
        KernelArg::U32(n as u32),
        KernelArg::U32(h as u32),
        KernelArg::U32(down_rb as u32),
    ]);
    let dgrid = ((h + 1) * n).div_ceil(128) as u32;
    be.launch_wg("esimd_moe_down", &dargs, [dgrid, 1, 1], 32).expect("down");
    be.sync_inner().expect("sync");

    let mut downs_gpu = vec![0f32; (h + 1) * n];
    be.copy_d2h(downs_gpu.as_mut_ptr() as *mut u8, downs, downs_gpu.len() * 4).expect("d2h downs");
    let mut max_abs2 = 0f32;
    let mut err_sq2 = 0f64;
    let mut ref_sq2 = 0f64;
    for i in 0..h * n {
        let d = (downs_gpu[i] - downs_ref[i]).abs();
        max_abs2 = max_abs2.max(d);
        err_sq2 += (d as f64) * (d as f64);
        ref_sq2 += (downs_ref[i] as f64) * (downs_ref[i] as f64);
    }
    let rel2 = (err_sq2 / ref_sq2.max(1e-30)).sqrt();
    println!("[moe_check] down y: max_abs={max_abs2:.4e} rel_l2={rel2:.4e}");
    if rel2 > 1e-3 {
        for j in 0..8 {
            println!("  row {j}: gpu={:.5} cpu={:.5}", downs_gpu[j], downs_ref[j]);
        }
    }
}
