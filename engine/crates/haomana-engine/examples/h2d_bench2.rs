//! Pageable-mmap vs pinned-bounce H2D copy bandwidth for one streaming layer.
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::L0Backend;
use std::time::Instant;

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").expect("open");
    let layers = 40usize;
    let names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let mut ws: Vec<Vec<Weight>> = Vec::new();
    for l in 0..layers {
        ws.push(names.iter().map(|n| Weight::new(&g, &format!("blk.{l}.{n}")).unwrap()).collect());
    }
    let layer_bytes: usize = ws[0].iter().map(|w| w.rows_bytes(0, w.nrows).len()).sum();
    println!("layer_bytes={layer_bytes} ({:.1} MiB)", layer_bytes as f64 / 1048576.0);
    let be = L0Backend::new().expect("l0");
    let dev = be.alloc_device(layer_bytes).expect("dev");
    let pin = be.alloc_host_pinned(layer_bytes).expect("pin");

    // warm page cache of the whole mmap (read every 4 KiB)
    let t = Instant::now();
    let mut acc = 0u64;
    for l in 0..layers {
        for w in &ws[l] {
            let b = w.rows_bytes(0, w.nrows);
            let mut i = 0usize;
            while i < b.len() {
                acc ^= b[i] as u64;
                i += 4096;
            }
        }
    }
    println!("warm-touch in {:.0}ms acc={acc:x}", t.elapsed().as_secs_f64() * 1e3);

    let run = |mode: u32| -> Vec<f64> {
        let mut ms = Vec::new();
        for l in 0..layers {
            let t = Instant::now();
            let mut off = 0usize;
            if mode == 0 {
                for w in &ws[l] {
                    let b = w.rows_bytes(0, w.nrows);
                    unsafe {
                        std::ptr::copy_nonoverlapping(b.as_ptr(), (pin + off as u64) as *mut u8, b.len());
                    }
                    off += b.len();
                }
                let mut doff = 0u64;
                for w in &ws[l] {
                    let b = w.rows_bytes(0, w.nrows);
                    be.copy_h2d_async_copyq(dev + doff, (pin + doff) as *const u8, b.len()).unwrap();
                    doff += b.len() as u64;
                }
                be.copyq_sync().unwrap();
            } else {
                let mut doff = 0u64;
                for w in &ws[l] {
                    let b = w.rows_bytes(0, w.nrows);
                    be.copy_h2d_async_copyq(dev + doff, b.as_ptr(), b.len()).unwrap();
                    doff += b.len() as u64;
                }
                be.copyq_sync().unwrap();
            }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms
    };
    for mode in [0u32, 1u32] {
        let ms = run(mode);
        let tot: f64 = ms.iter().sum();
        let mut s = ms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{}: total={tot:.0}ms avg={:.2} med={:.2} -> {:.2} GB/s",
            if mode == 0 { "pinned-bounce" } else { "direct-pageable" },
            tot / layers as f64,
            s[layers / 2],
            (layer_bytes * layers) as f64 / 1e9 / (tot / 1e3)
        );
    }
    let _ = be.free(dev);
    let _ = be.free(pin);
}
