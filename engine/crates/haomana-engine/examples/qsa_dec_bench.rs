//! Decode-path QSA attention micro-benchmark: per-head `hm_qsa_attn_v2`
//! against a grouped prototype that shares each K/V row between the 8 query
//! heads of a kv head. Also checks the grouped kernel's output against the
//! per-head kernel (bitwise).
//!
//! Usage: `qsa_dec_bench [n_sel] [max_ctx] [iters]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let n_sel: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(2051);
    let max_ctx: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(8192);
    let iters: usize = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    let group = nh / nkv;
    let lstride = max_ctx;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let pos = max_ctx - 1;
    let n_kv = pos + 1;
    let n_sel = n_sel.min(n_kv);
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
    };
    let qn: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
    let q_full: Vec<f32> = (0..nh * 2 * hd).map(|_| rnd()).collect();
    let k_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    let v_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    // selected ids: evenly spread blocks over the context, sorted like a real selection
    let ids: Vec<u32> = (0..n_sel).map(|i| ((i as u64 * n_kv as u64) / n_sel as u64) as u32).collect();
    let alloc = |v: &[f32]| {
        let d = be.alloc_device(v.len() * 4).unwrap();
        be.copy_h2d(d, v.as_ptr() as *const u8, v.len() * 4).unwrap();
        d
    };
    let d_qn = alloc(&qn);
    let d_qf = alloc(&q_full);
    let d_k = alloc(&k_cache);
    let d_v = alloc(&v_cache);
    let d_ids = be.alloc_device(ids.len() * 4).unwrap();
    be.copy_h2d(d_ids, ids.as_ptr() as *const u8, ids.len() * 4).unwrap();
    let out_bytes = nh * hd * 4 + nh * lstride * 4;
    let d_attn = be.alloc_device(nh * hd * 4).unwrap();
    let d_logits = be.alloc_device(nh * lstride * 4).unwrap();
    be.synchronize().unwrap();
    let args = |d_a: u64, d_l: u64| -> Vec<KernelArg> {
        vec![
            KernelArg::Ptr(d_a),
            KernelArg::Ptr(d_l),
            KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_k),
            KernelArg::Ptr(d_v),
            KernelArg::Ptr(d_ids),
            KernelArg::U32(1),
            KernelArg::U32(n_kv as u32),
            KernelArg::U32(n_sel as u32),
            KernelArg::U32(nkv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32),
            KernelArg::U32(lstride as u32),
            KernelArg::F32(scale),
        ]
    };
    let run_ref = || {
        be.launch_wg("hm_qsa_attn_v2", &args(d_attn, d_logits), [nh as u32, 1, 1], 256).unwrap();
    };
    run_ref();
    be.synchronize().unwrap();
    let mut ref_out = vec![0f32; nh * hd];
    be.copy_d2h(ref_out.as_mut_ptr() as *mut u8, d_attn, nh * hd * 4).unwrap();
    for (label, ids_v) in [
        ("spread", ids.clone()),
        ("rand4", {
            // block-4 clusters sorted like qsa_select_cells output
            let mut v: Vec<u32> = (0..(n_sel / 4) as u32).map(|i| ((i as u64 * (n_kv as u64 / 4)) / ((n_sel / 4) as u64)) as u32 * 4).collect();
            v.sort_unstable();
            let mut out = Vec::new();
            'o: for b in v { for k in 0..4u32 { if out.len() == n_sel { break 'o; } out.push(b + k); } }
            out
        }),
    ] {
        be.copy_h2d(d_ids, ids_v.as_ptr() as *const u8, ids_v.len() * 4).unwrap();
        be.synchronize().unwrap();
        run_ref();
        be.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            run_ref();
        }
        be.synchronize().unwrap();
        let ref_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        // cold-cache variant: flush L2 by streaming a 64 MB buffer through a simple kernel
        let flush = be.alloc_device(64 * 1024 * 1024).unwrap();
        let mut cold = 0f64;
        for _ in 0..iters {
            be.launch_wg("hm_bf16_round", &[KernelArg::Ptr(flush), KernelArg::U32(16 * 1024 * 1024)], [65536, 1, 1], 64).unwrap();
            be.synchronize().unwrap();
            let t = std::time::Instant::now();
            run_ref();
            be.synchronize().unwrap();
            cold += t.elapsed().as_secs_f64() * 1e3;
        }
        let cold_ms = cold / iters as f64;
        println!("hm_qsa_attn_v2  {label:<7} cold-cache: {:.3} ms/launch", cold_ms);
        println!("hm_qsa_attn_v2  {label:<7} n_sel={n_sel} max_ctx={max_ctx}: {:.3} ms/launch ({:.1} GB/s of unique K+V)", ref_ms, (n_sel * hd * 4 * 2 * nkv) as f64 / (ref_ms * 1e-3) / 1e9);
    }
    be.copy_h2d(d_ids, ids.as_ptr() as *const u8, ids.len() * 4).unwrap();
    be.synchronize().unwrap();
    let ref_ms = 0.0f64;

    // grouped decode: existing hm_qsa_attn_v2_sel_grp8b with m = 1 token
    {
        let d_attn2 = be.alloc_device(nh * hd * 4).unwrap();
        let gargs = vec![
            KernelArg::Ptr(d_attn2),
            KernelArg::Ptr(d_ids),
            KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_k),
            KernelArg::Ptr(d_v),
            KernelArg::U32(pos as u32),
            KernelArg::U32(nkv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32),
            KernelArg::U32(n_sel as u32),
            KernelArg::F32(scale),
            KernelArg::U32(0),
        ];
        be.launch_wg("hm_qsa_attn_v2_sel_grp8b", &gargs, [nkv as u32, 1, 1], 256).unwrap();
        be.synchronize().unwrap();
        let mut out2 = vec![0f32; nh * hd];
        be.copy_d2h(out2.as_mut_ptr() as *mut u8, d_attn2, nh * hd * 4).unwrap();
        let nbit = ref_out.iter().zip(&out2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let md = ref_out.iter().zip(&out2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let t = std::time::Instant::now();
        for _ in 0..iters {
            be.launch_wg("hm_qsa_attn_v2_sel_grp8b", &gargs, [nkv as u32, 1, 1], 256).unwrap();
        }
        be.synchronize().unwrap();
        let grp_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("grp8b(m=1)      n_sel={n_sel} max_ctx={max_ctx}: {:.3} ms/launch, bitwise differs {nbit}/{}, max_abs {md:.3e}", grp_ms, nh * hd);
        let _ = out_bytes;
    }

    // split-cell decode attention: grid [nh, nsplits], then merge
    for nsplits in [4usize, 8, 9, 16] {
        let pstride = hd + 4;
        let d_part = be.alloc_device(nh * nsplits * pstride * 4).unwrap();
        let d_attn3 = be.alloc_device(nh * hd * 4).unwrap();
        let mul = [nkv as u32, 1, 1];
        let _ = mul;
        let run_split = || {
            be.launch_wg(
                "hm_qsa_attn_dec",
                &[
                    KernelArg::Ptr(d_part),
                    KernelArg::Ptr(d_ids),
                    KernelArg::Ptr(d_qn),
                    KernelArg::Ptr(d_k),
                    KernelArg::Ptr(d_v),
                    KernelArg::U32(pos as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(group as u32),
                    KernelArg::U32(n_sel as u32),
                    KernelArg::U32(nsplits as u32),
                    KernelArg::F32(scale),
                    KernelArg::U32(pstride as u32),
                    KernelArg::U32(1),
                ],
                [nh as u32, nsplits as u32, 1],
                256,
            )
            .unwrap();
            be.launch_wg(
                "hm_qsa_attn_dec_merge",
                &[
                    KernelArg::Ptr(d_attn3),
                    KernelArg::Ptr(d_part),
                    KernelArg::Ptr(d_qf),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(nsplits as u32),
                    KernelArg::U32(pstride as u32),
                ],
                [nh as u32, 1, 1],
                256,
            )
            .unwrap();
        };
        run_split();
        be.synchronize().unwrap();
        let mut out3 = vec![0f32; nh * hd];
        be.copy_d2h(out3.as_mut_ptr() as *mut u8, d_attn3, nh * hd * 4).unwrap();
        let md = ref_out.iter().zip(&out3).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // f64 CPU reference over the same selection (contiguous ids in this bench)
        let mut cpu = vec![0f32; nh * hd];
        for h in 0..nh {
            let kv = h / group;
            let mut sc = vec![0f64; n_sel];
            let mut mx = f64::MIN;
            for t in 0..n_sel {
                let id = ids[t] as usize;
                let mut acc = 0f64;
                for d in 0..hd {
                    acc += (qn[h * hd + d] as f64) * (k_cache[id * nkv * hd + kv * hd + d] as f64);
                }
                sc[t] = acc * scale as f64;
                if sc[t] > mx { mx = sc[t]; }
            }
            let mut sum = 0f64;
            for t in 0..n_sel { sc[t] = (sc[t] - mx).exp(); sum += sc[t]; }
            for d in 0..hd {
                let mut acc = 0f64;
                for t in 0..n_sel {
                    let id = ids[t] as usize;
                    acc += (sc[t] / sum) * (v_cache[id * nkv * hd + kv * hd + d] as f64);
                }
                let gate = q_full[h * 2 * hd + hd + d] as f64;
                let sig = 1.0 / (1.0 + (-gate).exp());
                let bits = ((acc * sig) as f32).to_bits();
                cpu[h * hd + d] = f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000);
            }
        }
        let ev2 = ref_out.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let esp = out3.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        be.copy_h2d(d_ids, ids.as_ptr() as *const u8, ids.len() * 4).unwrap();
        be.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            run_split();
        }
        be.synchronize().unwrap();
        let hot = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let flush = be.alloc_device(64 * 1024 * 1024).unwrap();
        let mut cold = 0f64;
        for _ in 0..iters {
            be.launch_wg("hm_bf16_round", &[KernelArg::Ptr(flush), KernelArg::U32(16 * 1024 * 1024)], [65536, 1, 1], 64).unwrap();
            be.synchronize().unwrap();
            let t = std::time::Instant::now();
            run_split();
            be.synchronize().unwrap();
            cold += t.elapsed().as_secs_f64() * 1e3;
        }
        let _ = flush;
        println!("split nsplits={nsplits:<2} hot: {hot:.3} ms, cold: {:.3} ms, max_abs vs v2 {md:.3e}, vs f64: v2 {ev2:.3e} split {esp:.3e}", cold / iters as f64);
    }
    let _ = out_bytes;
}
