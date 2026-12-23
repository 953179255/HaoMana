//! Probe whether ESIMD atomics work on pinned host memory (zeMemAllocHost).
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().expect("l0");
    let out = be.alloc_device(256).expect("out dev");
    let bar = be.alloc_host_pinned(64).expect("bar pinned");
    unsafe {
        let p = bar as *mut u32;
        for i in 0..16 {
            *p.add(i) = 0;
        }
        *p.add(0) = 77;
        *p.add(4) = 12345;
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    for mode in 0u32..3 {
        let r = be.launch_wg(
            "esimd_grid_atomic_probe",
            &[
                KernelArg::Ptr(out),
                KernelArg::Ptr(bar),
                KernelArg::U32(mode),
            ],
            [1, 1, 1],
            32,
        );
        let s = be.sync_inner();
        let v = unsafe { std::slice::from_raw_parts(bar as *const u32, 8) };
        let mut ov = [0u32; 8];
        let c = be.copy_d2h(ov.as_mut_ptr() as *mut u8, out, 32);
        println!(
            "mode {mode}: launch={:?} sync={:?} copy={:?} bar={:?} out={:?}",
            r.is_ok(),
            s.is_ok(),
            c.is_ok(),
            &v[..5],
            &ov[..4]
        );
    }
}
