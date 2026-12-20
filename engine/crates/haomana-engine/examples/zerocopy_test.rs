//! Test whether GPU kernels can access zeMemAllocHost pinned pointers directly (zero-copy).
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().expect("l0");
    let n = 4096usize;
    let bytes = n * 4;
    let pin = be.alloc_host_pinned(bytes).expect("pin");
    let hp = unsafe { std::slice::from_raw_parts_mut(pin as *mut f32, n) };
    for v in hp.iter_mut() {
        *v = 1.234567f32;
    }
    println!("before: host[0]={} host[100]={}", hp[0], hp[100]);
    // Kernel reads/writes the host pointer directly.
    match be.launch(
        "hm_bf16_round",
        &[KernelArg::Ptr(pin), KernelArg::U32(n as u32)],
        [(n as u32).div_ceil(256), 1, 1],
    ) {
        Ok(()) => {
            let r = be.sync_inner();
            println!("launch ok, sync={:?}", r);
            println!("after:  host[0]={} host[100]={}", hp[0], hp[100]);
        }
        Err(e) => println!("launch failed: {e}"),
    }
    // Also test a device-side pointer derived from pinned via zeMemAllocHost? Not applicable.
    let _ = be.free(pin);
}
