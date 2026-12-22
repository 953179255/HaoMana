//! Probe: can an L0 kernel read/write a `zeMemAllocHost` (pinned host) buffer
//! passed as a kernel pointer? Prints PASS/FAIL with the observed value.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().expect("l0");
    let p = be.alloc_host_pinned(4096).expect("pinned");
    unsafe {
        let s = p as *mut f32;
        for i in 0..16 {
            *s.add(i) = 7.0 + i as f32;
        }
    }
    let r = be.launch("hm_zero", &[KernelArg::Ptr(p), KernelArg::U32(4)], [1, 1, 1]);
    println!("launch: {r:?}");
    let sr = be.sync_inner();
    println!("sync: {sr:?}");
    let v = unsafe { std::slice::from_raw_parts(p as *const f32, 8) };
    println!("after hm_zero(4): {:?} (expect [0,0,0,0,11,12,13,14])", v);
    let ok = v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 && v[3] == 0.0 && v[4] == 11.0;
    println!("HOST_KERNEL_ACCESS: {}", if ok { "PASS" } else { "FAIL" });
    let _ = be.free(p);
}
