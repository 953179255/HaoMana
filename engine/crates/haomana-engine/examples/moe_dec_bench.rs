//! Time the single-token decode routed MoE ESIMD kernels (gu_act 2-row vs
//! 4-row, down 4-row) at the engine's decode geometry: h=8 experts, n=2048,
//! ff=512, both on VRAM-resident weights. Reports us/launch and effective GB/s.
//! Usage: moe_dec_bench [model.gguf] [experts=8] [iters=100]
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        std::env::var("HAOMANA_MODEL")
            .unwrap_or_else(|_| "G:/AI/strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".into())
    });
    let h: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let iters: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(100);
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    let (n, ff) = (2048usize, 512usize);
    let topk = 8usize;
    let gate = Weight::new(&g, "blk.0.ffn_gate_exps.weight").expect("gate");
    let up = Weight::new(&g, "blk.0.ffn_up_exps.weight").expect("up");
    let down = Weight::new(&g, "blk.0.ffn_down_exps.weight").expect("down");
    let gate_rb = gate.row_bytes;
    let down_rb = down.row_bytes;
    let gate_bytes = ff * gate_rb;
    let up_bytes = ff * gate_rb;
    let down_bytes = n * down_rb;
    let slot = gate_bytes + up_bytes + down_bytes;
    let raw = be.alloc_device(slot * h + 64).expect("rec");
    let base0 = raw + 32;
    let mut rec = vec![0u8; slot * h];
    for i in 0..h {
        let e = 3 + i * 31;
        let dst = i * slot;
        rec[dst..dst + gate_bytes].copy_from_slice(gate.rows_bytes(e * ff, ff));
        rec[dst + gate_bytes..dst + gate_bytes + up_bytes].copy_from_slice(up.rows_bytes(e * ff, ff));
        rec[dst + gate_bytes + up_bytes..dst + slot].copy_from_slice(down.rows_bytes(e * n, n));
    }
    be.copy_h2d(base0, rec.as_ptr(), rec.len()).expect("h2d rec");
    let bases: Vec<u64> = (0..h).map(|i| base0 + (i * slot) as u64).collect();

    let x = be.alloc_device(n * 4).expect("x");
    be.copy_h2d(x, vec![0.01f32; n].as_ptr() as *const u8, n * 4).expect("x");
    let acts = be.alloc_device((h + 1) * ff * 4 + 256).expect("acts");
    let downs = be.alloc_device((h + 1) * n * 4 + 256).expect("downs");
    let sg_off = 2 * topk * ff;
    let gu = be.alloc_device((sg_off + 2 * ff) * 4).expect("gu");
    let gil = be.alloc_device(n * 4).expect("gil");
    let g_gate = be.alloc_device(4).expect("ggate");
    let shared_row_bytes = (ff / 32) * 34;
    let shared_w = be.alloc_device(n * shared_row_bytes + 64).expect("shared");
    be.copy_h2d(gil, vec![0u8; n * 4].as_ptr(), n * 4).unwrap();
    be.copy_h2d(shared_w, vec![0u8; n * shared_row_bytes].as_ptr(), n * shared_row_bytes).unwrap();
    be.sync_inner().unwrap();

    let gu_args = |k: &str| -> (Vec<KernelArg>, Vec<u32>) {
        let mut a: Vec<KernelArg> = vec![KernelArg::Ptr(acts), KernelArg::Ptr(x)];
        for i in 0..8 {
            let b = if i < h { bases[i] } else { 0 };
            a.push(KernelArg::U64(b));
        }
        a.extend([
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
        let grid = if k == "esimd_moe_gu_act_r4" {
            ((h * ff / 4).div_ceil(32) + 2) as u32
        } else {
            ((h * ff / 2).div_ceil(32) + 2) as u32
        };
        (a, vec![grid, 1, 1])
    };
    let bytes_gu = (h * gate_bytes * 2) as f64;
    for k in ["esimd_moe_gu_act", "esimd_moe_gu_act_r4"] {
        let (a, grid) = gu_args(k);
        be.launch_wg(k, &a, [grid[0], 1, 1], 32).expect("launch");
        be.sync_inner().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            be.launch_wg(k, &a, [grid[0], 1, 1], 32).unwrap();
        }
        be.sync_inner().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{k}: {us:.2} us/launch  {:.0} GB/s (grid {})", bytes_gu / us / 1e3, grid[0]);
    }

    let mut dargs: Vec<KernelArg> = vec![KernelArg::Ptr(downs), KernelArg::Ptr(acts)];
    for i in 0..8 {
        let b = if i < h { bases[i] } else { 0 };
        dargs.push(KernelArg::U64(b));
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
    let dgrid = (((h + 1) * n) as f64 / 128.0).ceil() as u32;
    be.launch_wg("esimd_moe_down", &dargs, [dgrid, 1, 1], 32).expect("down");
    be.sync_inner().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        be.launch_wg("esimd_moe_down", &dargs, [dgrid, 1, 1], 32).unwrap();
    }
    be.sync_inner().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let bytes_dn = (h * down_bytes + n * shared_row_bytes) as f64;
    println!("esimd_moe_down: {us:.2} us/launch  {:.0} GB/s (grid {dgrid})", bytes_dn / us / 1e3);
}
