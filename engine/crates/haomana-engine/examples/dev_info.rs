//! Print GPU geometry (EUs/subslices/slices) from Level Zero properties.
use haomana_kernels_l0::L0Backend;
fn main() {
    let be = L0Backend::new().expect("l0");
    let (clk, thr, simd, eus, subs, slices) = be.hw_props();
    println!(
        "clock={clk}MHz threads_per_eu={thr} simd_width={simd} eus_per_subslice={eus} subslices_per_slice={subs} slices={slices} total_eus={}",
        eus * subs * slices
    );
}
