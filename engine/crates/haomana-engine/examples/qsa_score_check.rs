//! Numerical check: batched `hm_qsa_idx_score_mt` against the per-token
//! `hm_qsa_idx_score`, bitwise, on random data.
//!
//! Usage: `qsa_score_check [m] [pos0] [seed]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let m: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let pos0: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let seed0: u64 = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(0x1234_5678_9abc_def0);
    let idim = 128usize;
    let ikh = 4usize;
    let rblock = 4usize;
    let stride_q = 4096usize;
    let nb = (pos0 + m) / rblock;
    let row = nb + 2;
    let mut seed = seed0;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.6
    };
    let q: Vec<f32> = (0..m * stride_q).map(|_| rnd()).collect();
    // pooled keys are stored as bf16 in the engine (see hm_qsa_idx_score).
    let pooled: Vec<u16> = (0..nb * idim)
        .map(|_| {
            let v = rnd();
            let bits = v.to_bits();
            let r = 0x7fffu32 + ((bits >> 16) & 1);
            (((bits.wrapping_add(r)) & 0xffff_0000) >> 16) as u16
        })
        .collect();
    let dead: Vec<f32> = (0..idim).map(|_| rnd()).collect();
    let d_q = be.alloc_device(q.len() * 4).unwrap();
    let d_pooled = be.alloc_device(pooled.len() * 2).unwrap();
    let d_dead = be.alloc_device(dead.len() * 4).unwrap();
    let d_out_t = be.alloc_device(m * row * 4).unwrap();
    let d_out_b = be.alloc_device(m * row * 4).unwrap();
    be.copy_h2d(d_q, q.as_ptr() as *const u8, q.len() * 4).unwrap();
    be.copy_h2d(d_pooled, pooled.as_ptr() as *const u8, pooled.len() * 2).unwrap();
    be.copy_h2d(d_dead, dead.as_ptr() as *const u8, dead.len() * 4).unwrap();

    for b in 0..m {
        let n_bid = ((pos0 + b + 1) / rblock) as u32;
        be.launch(
            "hm_qsa_idx_score",
            &[
                KernelArg::Ptr(d_out_t + (b * row * 4) as u64),
                KernelArg::Ptr(d_q + (b * stride_q * 4) as u64),
                KernelArg::Ptr(d_pooled),
                KernelArg::Ptr(d_dead),
                KernelArg::U32(idim as u32),
                KernelArg::U32(ikh as u32),
                KernelArg::U32(n_bid),
            ],
            [n_bid + 1, 1, 1],
        )
        .unwrap();
    }
    be.append_barrier().unwrap();
    let strips = ((nb + 1).div_ceil(64 * 4)) as u32;
    be.launch_wg(
        "hm_qsa_idx_score_mt",
        &[
            KernelArg::Ptr(d_out_b),
            KernelArg::Ptr(d_q),
            KernelArg::Ptr(d_pooled),
            KernelArg::Ptr(d_dead),
            KernelArg::U32(idim as u32),
            KernelArg::U32(ikh as u32),
            KernelArg::U32(pos0 as u32),
            KernelArg::U32(rblock as u32),
            KernelArg::U32(row as u32),
            KernelArg::U32(stride_q as u32),
        ],
        [strips, m as u32, 1],
        64,
    )
    .unwrap();
    be.append_barrier().unwrap();
    let mut out_t = vec![0f32; m * row];
    let mut out_b = vec![0f32; m * row];
    be.copy_d2h(out_t.as_mut_ptr() as *mut u8, d_out_t, m * row * 4).unwrap();
    be.copy_d2h(out_b.as_mut_ptr() as *mut u8, d_out_b, m * row * 4).unwrap();
    be.synchronize().unwrap();

    let mut bad_tokens = 0usize;
    let mut bad = 0usize;
    let mut maxdiff = 0f32;
    let mut by_j_mod = [0usize; 4];
    let mut first: Option<String> = None;
    let mut nonzero = 0usize;
    for b in 0..m {
        let n_bid = (pos0 + b + 1) / rblock;
        let mut tb = 0usize;
        for j in 0..=n_bid {
            let x = out_t[b * row + j];
            let y = out_b[b * row + j];
            if x != 0.0 {
                nonzero += 1;
            }
            if x.to_bits() != y.to_bits() {
                tb += 1;
                by_j_mod[j % 4] += 1;
                maxdiff = maxdiff.max((x - y).abs());
                if first.is_none() {
                    first = Some(format!("b={b} j={j} per-token={x:.9e} batched={y:.9e}"));
                }
            }
        }
        if tb > 0 {
            bad_tokens += 1;
            bad += tb;
        }
    }
    println!(
        "m={m} pos0={pos0} nb={nb} nonzero_per_token_scores={nonzero} tokens_with_diff={bad_tokens} cells_diff={bad} by_j_mod4={by_j_mod:?} max_abs={maxdiff:.3e} first={first:?}"
    );
    if bad == 0 {
        println!("PASS");
    } else {
        println!("FAIL");
        std::process::exit(1);
    }
}
