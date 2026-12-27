//! Plan A backend: Rust host + Level Zero (`ze_loader.dll`) + AOT kernels.
//!
//! Dynamically resolves the Level Zero C entry points from `ze_loader.dll`
//! (no import lib, no oneAPI runtime), loads offline compiled native kernel
//! binaries (`ocloc compile -device bmg_g21`), allocates USM device + pinned
//! host memory (`zeMemAllocHost`), launches kernels, copies results back and
//! reads device timestamps.
//!
//! The full kernel suite lives in `kernels/prebuilt/haomana_bmg.bin`
//! (kernels/src/haomana.cl): quantised GEMV for BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS
//! plus the T1 pipeline-check kernel. `L0Backend::launch` appends kernels to the
//! immediate command list; host work is only needed once per batch of GEMVs.

use haomana_kernels::{DeviceInfo, KernelBackend, KernelError, Result};

#[cfg(windows)]
pub mod sycl;

/// A scalar kernel argument passed to `zeKernelSetArgumentValue`.
#[derive(Clone, Copy, Debug)]
pub enum KernelArg {
    Ptr(u64),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
}

/// Kernel names present in `haomana_bmg.bin` (all use a 64-wide workgroup).
pub const KERNEL_NAMES: &[&str] = &[
    "haomana_gemv_bf16",
    "hm_gemv_bf16",
    "hm_gemv_q8_0",
    "hm_gemv_q4_k",
    "hm_gemv_q5_k",
    "hm_gemv_q6_k",
    "hm_gemv_iq4_xs",
    // GEMV v2 (coalesced vector loads, warp-per-row, local x tile)
    "hm_gemv_bf16_v2",
    "hm_gemv_q8_0_v2",
    "hm_gemv_q4_k_v2",
    "hm_gemv_q5_k_v2",
    "hm_gemv_q6_k_v2",
    "hm_gemv_iq4_xs_v2",
    // state / elementwise / reduction kernels (device-resident pipeline)
    "hm_zero",
    "hm_bf16_round",
    "hm_gr_norm",
    "hm_mtp_kv_norm_b",
    "hm_mtp_kv_add_b",
    "hm_mtp_kv_rope_b",
    "hm_gr_lo",
    "hm_gr_inject",
    "hm_gr_mix",
    "hm_gr_write",
    "hm_gdn_conv",
    "hm_gdn_l2",
    "hm_gdn_gate",
    "hm_gdn_step",
    "hm_silu_mul_bf16",
    "hm_act_routed",
    "hm_dot_gate",
    "hm_moe_combine",
    "hm_ple_prep",
    "hm_ple_gate",
    "hm_ple_norm",
    "hm_ple_commit",
    "hm_ple_prep_mt",
    "hm_ple_gate_mt",
    "hm_ple_norm_mt",
    "hm_ple_commit_mt",
    "hm_ple_ring_write",
    // QSA attention / indexer
    "hm_qsa_norm_rope",
    "hm_qsa_pool_block",
    "hm_qsa_idx_score",
    "hm_qsa_attn",
    // P1.2 batch / fused kernels
    "hm_gemv_batch",
    "hm_moe_gu_routed_v2",
    "hm_moe_gu_uses_v2",
    "hm_moe_down_uses_v2",
    "hm_moe_gu_uses_v3",
    "hm_moe_down_uses_v3",
    "hm_moe_act_uses_mt",
    "hm_moe_combine_uses_mt",
    "hm_moe_gu_grouped_iq4",
    "hm_moe_down_grouped_q4k",
    "hm_moe_down_routed_v2",
    "hm_moe_act_all",
    "hm_moe_combine_v2",
    "hm_moe_combine_v2_args",
    "hm_gr_norm_w",
    "hm_gr_norm_w_mt",
    "hm_gr_up_mix",
    "hm_gr_up_apply_mt",
    "hm_splitk_reduce",
    "hm_gdn_conv_gate_mt",
    "hm_gdn_step3_mt",
    "hm_gdn_qk_norm_mt",
    "hm_gdn_step5_mt",
    "hm_gdn_step5_split_mt",
    "hm_gdn_step5_slm_mt",
    "hm_gdn_out_norm_mt",
    "hm_gdn_conv_gate",
    "hm_gdn_step2",
    "hm_gdn_step3",
    "hm_gdn_step3_gen",
    "hm_qsa_rope_table",
    "hm_qsa_norm_rope_m",
    "hm_qsa_attn_v2",
    "hm_qsa_attn_v2_mt",
    // batched sparse QSA path for chunks past the indexer top-k width
    "hm_qsa_attn_v2_sel_mt",
    "hm_qsa_attn_dec",
    "hm_qsa_attn_dec_grp8",
    "hm_qsa_attn_dec_merge",
    "hm_qsa_attn_v2_sel_grp",
    "hm_qsa_attn_v2_sel_grp8",
    "hm_qsa_attn_v2_sel_grp8b",
    "hm_qsa_kv16_pack",
    "hm_qsa_kv_quant_q8_mt",
    "hm_qsa_attn_v2_q8_mt",
    "hm_qsa_idx_score_mt",
    "hm_qsa_norm_rope_mt",
    // prefill multi-token GEMV / GR up-mix
    "hm_gemv_bf16_mt",
    "hm_gemv_q8_0_mt",
    "hm_gemv_q5_k_mt",
    "hm_gr_up_mix_mt",
    // MTP draft layer + greedy argmax
    "hm_gemv_q6_k_mt",
    "hm_mtp_moe_q8_gu",
    "hm_mtp_moe_q8_down",
    "hm_argmax_rows",
    "hm_moe_combine_v2_mt",
    "hm_argmax_split",
    "hm_argmax_merge",
    "hm_add_streams",
    // DFlash2 draft device pipeline + multi-row GEMV (M<=8)
    "hm_qsa_kv_quant",
    "hm_qsa_attn_v2_q8",
    "hm_qsa_kv_quant_rk4",
    "hm_qsa_q_rot_rk4",
    "hm_qsa_attn_v2_rk4",
    "hm_qsa_raw_bf16",
    "hm_qsa_kv_quant_rk4_mt",
    "hm_qsa_q_rot_rk4_mt",
    "hm_qsa_norm_rope_mt_q",
    "hm_qsa_attn_v2_rk4_mt",
    "hm_qsa_attn_v2_rk4_sel_mt",
    "hm_qsa_attn_dec_rk4",
    "hm_qsa_attn_v2_rk4_sel_grp8b",
    "hm_df_rmsnorm",
    "hm_df_conv",
    "hm_df_qkv_rope",
    "hm_df_attn",
    "hm_df_swiglu",
    "hm_df_kv_inject",
    "hm_df_gemv_q8",
    "hm_df_gemv_bf16",
    "hm_gemv_q6_k_m8",
];

#[cfg(windows)]
mod imp {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    /// Offline-compiled native binary (Xe2 / bmg_g21), see kernels/build_kernels.bat.
    const KERNELS_BIN: &[u8] = include_bytes!("../../../kernels/prebuilt/haomana_bmg.bin");
    /// SYCL/ESIMD XMX (DPAS) GEMM module, see kernels/build_xmx.bat.
    const XMX_BIN: &[u8] = include_bytes!("../../../kernels/prebuilt/haomana_xmx_bmg.bin");
    /// SYCL/ESIMD dense decode GEMV module (Plan B Phase 1), see kernels/build_gemv.bat.
    const GEMV_BIN: &[u8] = include_bytes!("../../../kernels/prebuilt/haomana_gemv_bmg.bin");
    /// Kernel names inside GEMV_BIN (SYCL AOT mangled typeinfo names), 32-thread WGs.
    const GEMV_KERNEL_NAMES: &[(&str, &str)] = &[
        ("_ZTSN7hmesimd9DenseGemvILi0EEE", "esimd_q8_k1"),
        ("_ZTSN7hmesimd9DenseGemvILi1EEE", "esimd_q5k_k1"),
        ("_ZTSN7hmesimd9DenseGemvILi2EEE", "esimd_q6k_k1"),
        ("_ZTSN7hmesimd9DenseGemvILi3EEE", "esimd_bf16_k1"),
        ("_ZTSN7hmesimd9DenseGemvILi0EEE", "esimd_q8_k4"),
        ("_ZTSN7hmesimd9DenseGemvILi1EEE", "esimd_q5k_k4"),
        ("_ZTSN7hmesimd9DenseGemvILi2EEE", "esimd_q6k_k4"),
        ("_ZTSN7hmesimd9DenseGemvILi3EEE", "esimd_bf16_k4"),
        ("_ZTSN7hmesimd11DenseGemvMtILi0EEE", "esimd_mt_q8_k1"),
        ("_ZTSN7hmesimd11DenseGemvMtILi1EEE", "esimd_mt_q5k_k1"),
        ("_ZTSN7hmesimd11DenseGemvMtILi2EEE", "esimd_mt_q6k_k1"),
        ("_ZTSN7hmesimd11DenseGemvMtILi3EEE", "esimd_mt_bf16_k1"),
        ("_ZTSN7hmesimd11DenseGemvMtILi0EEE", "esimd_mt_q8_k4"),
        ("_ZTSN7hmesimd14DenseGemvBatchE", "esimd_batch"),
        ("_ZTSN7hmesimd12DenseGrUpMixE", "esimd_gr_up_mix"),
        ("_ZTSN7hmesimd8GrUpMixRILi2EEE", "esimd_gr_up_mix2"),
        ("_ZTSN7hmesimd8GrUpMixRILi4EEE", "esimd_gr_up_mix4"),
        ("_ZTSN7hmesimd15DenseGemvBatchTILi0EEE", "esimd_batch_q8"),
        ("_ZTSN7hmesimd15DenseGemvBatchTILi1EEE", "esimd_batch_q5k"),
        ("_ZTSN7hmesimd15DenseGemvBatchTILi2EEE", "esimd_batch_q6k"),
        ("_ZTSN7hmesimd15DenseGemvBatchTILi3EEE", "esimd_batch_bf16"),
        ("_ZTSN7hmesimd11MoeGuActIq4E", "esimd_moe_gu_act"),
        ("_ZTSN7hmesimd10MoeDownQ4KE", "esimd_moe_down"),
        ("_ZTSN7hmesimd13MoeGuActIq4MtE", "esimd_moe_gu_act_mt"),
        ("_ZTSN7hmesimd12MoeDownQ4KMtE", "esimd_moe_down_mt"),
        ("_ZTSN7hmesimd12DenseGemvMt4E", "esimd_gemv_mt4"),
        ("_ZTSN7hmesimd12DenseGemvMt2E", "esimd_gemv_mt2"),
        ("_ZTSN7hmesimd13DenseGemvQ8R2E", "esimd_q8_r2"),
        ("_ZTSN7hmesimd16DenseGemvBatch2RILi0EEE", "esimd_batch_q8_r2"),
        ("_ZTSN7hmesimd16DenseGemvBatch2RILi1EEE", "esimd_batch_q5k_r2"),
        ("_ZTSN7hmesimd12GridSyncTestE", "esimd_grid_sync_test"),
        ("_ZTSN7hmesimd15GridAtomicProbeE", "esimd_grid_atomic_probe"),
        ("_ZTSN7hmesimd12GridTreeTestE", "esimd_grid_tree_test"),
        ("_ZTSN7hmesimd12GridFastTestE", "esimd_grid_fast_test"),
        ("_ZTSN7hmesimd7MoeMegaE", "esimd_moe_mega"),
        ("_ZTSN7hmesimd13MoeGuActIq4R4E", "esimd_moe_gu_act_r4"),
    ];
    /// Kernel names inside XMX_BIN (SYCL AOT mangled typeinfo names).
    const XMX_KERNEL_NAMES: &[(&str, &str)] = &[
        ("_ZTSN5hmxmx11HmGemmQ8XmxE", "xmx_q8"),
        ("_ZTSN5hmxmx13HmQ8ScreenXmxE", "xmx_q8_screen"),
        ("_ZTSN5hmxmx14HmQ8TilemapXmxE", "xmx_q8_tilemap"),
        ("_ZTSN5hmxmx12HmGemmQ8Xmx4E", "xmx_q8_m32"),
        ("_ZTSN5hmxmx12HmGemmQ5KXmxE", "xmx_q5k"),
        ("_ZTSN5hmxmx13HmGemmQ5KXmx4E", "xmx_q5k_m32"),
        ("_ZTSN5hmxmx12HmTileQ5KXmxE", "xmx_tile_q5k"),
        ("_ZTSN5hmxmx11HmTileQ8XmxE", "xmx_tile_q8"),
        ("_ZTSN5hmxmx12HmTileQ6KXmxE", "xmx_tile_q6k"),
        ("_ZTSN5hmxmx13HmMoeGuIq4XmxE", "xmx_moe_gu"),
        ("_ZTSN5hmxmx15HmMoeDownQ4KXmxE", "xmx_moe_down"),
        ("_ZTSN5hmxmx16HmMoeT16GuIq4XmxE", "xmx_moe_t16_gu"),
        ("_ZTSN5hmxmx16HmMoeT32GuIq4XmxE", "xmx_moe_t32_gu"),
        ("_ZTSN5hmxmx16HmMoeT64GuIq4XmxE", "xmx_moe_t64_gu"),
        ("_ZTSN5hmxmx17HmMoeT128GuIq4XmxE", "xmx_moe_t128_gu"),
        ("_ZTSN5hmxmx18HmMoeT16DownQ4KXmxE", "xmx_moe_t16_down"),
        ("_ZTSN5hmxmx18HmMoeT32DownQ4KXmxE", "xmx_moe_t32_down"),
        ("_ZTSN5hmxmx18HmMoeT64DownQ4KXmxE", "xmx_moe_t64_down"),
        ("_ZTSN5hmxmx19HmMoeT128DownQ4KXmxE", "xmx_moe_t128_down"),
        ("_ZTSN5hmxmx18HmMoeT16GuIq4Xmx32E", "xmx_moe_t16_gu32"),
        ("_ZTSN5hmxmx18HmMoeT32GuIq4Xmx32E", "xmx_moe_t32_gu32"),
        ("_ZTSN5hmxmx18HmMoeT64GuIq4Xmx32E", "xmx_moe_t64_gu32"),
        ("_ZTSN5hmxmx19HmMoeT128GuIq4Xmx32E", "xmx_moe_t128_gu32"),
        ("_ZTSN5hmxmx20HmMoeT16DownQ4KXmx32E", "xmx_moe_t16_down32"),
        ("_ZTSN5hmxmx20HmMoeT32DownQ4KXmx32E", "xmx_moe_t32_down32"),
        ("_ZTSN5hmxmx20HmMoeT64DownQ4KXmx32E", "xmx_moe_t64_down32"),
        ("_ZTSN5hmxmx21HmMoeT128DownQ4KXmx32E", "xmx_moe_t128_down32"),
        ("_ZTSN5hmxmx12HmSplitQ8XmxE", "xmx_split_q8"),
        ("_ZTSN5hmxmx13HmTile32Q8XmxE", "xmx_tile32_q8"),
        ("_ZTSN5hmxmx11HmGgBf16XmxE", "xmx_gg_bf16"),
        ("_ZTSN5hmxmx12HmDequantXmxE", "xmx_dequant"),
        ("_ZTSN5hmxmx13HmGgBf16Xmx32E", "xmx_gg_bf16_32"),
        ("_ZTSN5hmxmx16HmQsaSparse16XmxE", "xmx_qsa_sparse16"),
        ("_ZTSN5hmxmx17HmQsaSparseRk4XmxE", "xmx_qsa_sparse_rk4"),
    ];

    pub type ZeResult = u32;
    const ZE_SUCCESS: ZeResult = 0;

    const STYPE_DEVICE_PROPERTIES: u32 = 0x3;
    const STYPE_CONTEXT_DESC: u32 = 0xd;
    const STYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
    const STYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
    const STYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
    const STYPE_MODULE_DESC: u32 = 0x1b;
    const STYPE_KERNEL_DESC: u32 = 0x1d;
    const MODULE_FORMAT_NATIVE: u32 = 1;
    const DEVICE_TYPE_GPU: u32 = 1;
    const INIT_GPU: u32 = 1;

    #[repr(C)]
    pub struct ZeContextDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
    }
    #[repr(C)]
    pub struct ZeCommandQueueDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub ordinal: u32,
        pub index: u32,
        pub flags: u32,
        pub mode: u32,
        pub priority: u32,
    }
    /// `ze_command_queue_group_properties_t` (Level Zero 1.x ABI).
    #[repr(C)]
    pub struct ZeCommandQueueGroupProperties {
        pub stype: u32,
        pub p_next: *mut c_void,
        pub flags: u32,
        pub max_memory_fill_pattern_size: usize,
        pub num_queues: u32,
    }
    #[repr(C)]
    pub struct ZeDeviceMemAllocDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
        pub ordinal: u32,
    }
    #[repr(C)]
    pub struct ZeHostMemAllocDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
    }
    #[repr(C)]
    pub struct ZeModuleDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub format: u32,
        pub input_size: usize,
        pub input_module: *const u8,
        pub build_flags: *const u8,
        pub constants: *const c_void,
    }
    #[repr(C)]
    pub struct ZeKernelDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
        pub kernel_name: *const u8,
    }
    const STYPE_COMMAND_LIST_DESC: u32 = 0xf;
    const STYPE_EVENT_POOL_DESC: u32 = 0x10;
    const STYPE_EVENT_DESC: u32 = 0x11;
    /// ZE_COMMAND_LIST_FLAG_IN_ORDER (bit 3).
    const COMMAND_LIST_FLAG_IN_ORDER: u32 = 1 << 3;
    /// ZE_EVENT_POOL_FLAG_HOST_VISIBLE.
    const EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1;
    /// ZE_EVENT_SCOPE_FLAG_DEVICE (bit 1) / HOST (bit 2).
    pub const EVENT_SCOPE_DEVICE: u32 = 1 << 1;
    pub const EVENT_SCOPE_HOST: u32 = 1 << 2;

    #[repr(C)]
    pub struct ZeCommandListDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub command_queue_group_ordinal: u32,
        pub flags: u32,
    }
    #[repr(C)]
    pub struct ZeEventPoolDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
        pub count: u32,
    }
    #[repr(C)]
    pub struct ZeEventDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub index: u32,
        pub signal: u32,
        pub wait: u32,
    }
    #[repr(C)]
    pub struct ZeGroupCount {
        pub x: u32,
        pub y: u32,
        pub z: u32,
    }
    /// Deprecated 1.x `ze_device_properties_t` layout (same as the 181-line probe).
    #[repr(C)]
    pub struct ZeDeviceProperties {
        pub stype: u32,
        pub p_next: *mut c_void,
        pub dev_type: u32,
        pub vendor_id: u32,
        pub device_id: u32,
        pub flags: u32,
        pub subdevice_id: u32,
        pub core_clock_rate: u32,
        pub max_mem_alloc_size: u64,
        pub max_hardware_contexts: u32,
        pub max_command_queue_priority: u32,
        pub num_threads_per_eu: u32,
        pub physical_eu_simd_width: u32,
        pub num_eus_per_subslice: u32,
        pub num_subslices_per_slice: u32,
        pub num_slices: u32,
        pub timer_resolution: u64,
        pub timestamp_valid_bits: u32,
        pub kernel_timestamp_valid_bits: u32,
        pub uuid: [u8; 16],
        pub name: [u8; 256],
    }
    impl Default for ZeDeviceProperties {
        fn default() -> Self {
            unsafe { std::mem::zeroed() }
        }
    }

    type FnInit = unsafe extern "system" fn(u32) -> ZeResult;
    type FnDriverGet = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> ZeResult;
    type FnDeviceGet = unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> ZeResult;
    type FnDeviceGetProps = unsafe extern "system" fn(*mut c_void, *mut ZeDeviceProperties) -> ZeResult;
    type FnDeviceGetMemProps =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut ZeDeviceMemoryProperties) -> ZeResult;
    type FnDeviceGetQueueGroups =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut ZeCommandQueueGroupProperties) -> ZeResult;
    #[repr(C)]
    pub struct ZeDeviceMemoryProperties {
        pub stype: u32,
        pub p_next: *mut c_void,
        pub flags: u32,
        pub max_clock_rate: u32,
        pub max_bus_width: u32,
        pub total_size: u64,
        pub name: [u8; 256],
    }
    impl Default for ZeDeviceMemoryProperties {
        fn default() -> Self {
            unsafe { std::mem::zeroed() }
        }
    }
    type FnContextCreate = unsafe extern "system" fn(*mut c_void, *const ZeContextDesc, *mut *mut c_void) -> ZeResult;
    type FnCmdListCreateImmediate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeCommandQueueDesc, *mut *mut c_void) -> ZeResult;
    type FnAppendMemCopy =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, usize, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendLaunch =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeGroupCount, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendTimestamp =
        unsafe extern "system" fn(*mut c_void, *mut u64, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendBarrier =
        unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnHostSync = unsafe extern "system" fn(*mut c_void, u64) -> ZeResult;
    type FnMemAllocDevice =
        unsafe extern "system" fn(*mut c_void, *const ZeDeviceMemAllocDesc, usize, usize, *mut c_void, *mut *mut c_void) -> ZeResult;
    type FnMemAllocHost =
        unsafe extern "system" fn(*mut c_void, *const ZeHostMemAllocDesc, usize, usize, *mut *mut c_void) -> ZeResult;
    type FnMemFree = unsafe extern "system" fn(*mut c_void, *mut c_void) -> ZeResult;
    type FnModuleCreate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeModuleDesc, *mut *mut c_void, *mut *mut c_void) -> ZeResult;
    type FnLogGetString = unsafe extern "system" fn(*mut c_void, *mut usize, *mut u8) -> ZeResult;
    type FnDestroy = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnKernelCreate = unsafe extern "system" fn(*mut c_void, *const ZeKernelDesc, *mut *mut c_void) -> ZeResult;
    type FnKernelSetGroupSize = unsafe extern "system" fn(*mut c_void, u32, u32, u32) -> ZeResult;
    type FnKernelSetArg = unsafe extern "system" fn(*mut c_void, u32, usize, *const c_void) -> ZeResult;
    type FnCmdListCreate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeCommandListDesc, *mut *mut c_void) -> ZeResult;
    type FnCmdListClose = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnCmdListReset = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnQueueCreate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeCommandQueueDesc, *mut *mut c_void) -> ZeResult;
    type FnQueueExecute =
        unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut c_void) -> ZeResult;
    type FnQueueSync = unsafe extern "system" fn(*mut c_void, u64) -> ZeResult;
    type FnEventPoolCreate =
        unsafe extern "system" fn(*mut c_void, *const ZeEventPoolDesc, u32, *mut *mut c_void, *mut *mut c_void) -> ZeResult;
    type FnEventCreate = unsafe extern "system" fn(*mut c_void, *const ZeEventDesc, *mut *mut c_void) -> ZeResult;
    type FnEventHostSignal = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnEventHostSync = unsafe extern "system" fn(*mut c_void, u64) -> ZeResult;
    type FnEventHostReset = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnAppendWaitOnEvents = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendSignalEvent = unsafe extern "system" fn(*mut c_void, *mut c_void) -> ZeResult;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    struct Fns {
        init: FnInit,
        driver_get: FnDriverGet,
        device_get: FnDeviceGet,
        device_get_props: FnDeviceGetProps,
        device_get_mem_props: FnDeviceGetMemProps,
        device_get_queue_groups: FnDeviceGetQueueGroups,
        context_create: FnContextCreate,
        cmdlist_create_immediate: FnCmdListCreateImmediate,
        append_mem_copy: FnAppendMemCopy,
        append_launch: FnAppendLaunch,
        append_timestamp: FnAppendTimestamp,
        append_barrier: FnAppendBarrier,
        host_sync: FnHostSync,
        mem_alloc_device: FnMemAllocDevice,
        mem_alloc_host: FnMemAllocHost,
        mem_free: FnMemFree,
        module_create: FnModuleCreate,
        log_get_string: FnLogGetString,
        log_destroy: FnDestroy,
        kernel_create: FnKernelCreate,
        kernel_set_group_size: FnKernelSetGroupSize,
        kernel_set_arg: FnKernelSetArg,
        kernel_destroy: FnDestroy,
        module_destroy: FnDestroy,
        cmdlist_destroy: FnDestroy,
        context_destroy: FnDestroy,
        cmdlist_create: FnCmdListCreate,
        cmdlist_close: FnCmdListClose,
        cmdlist_reset: FnCmdListReset,
        queue_create: FnQueueCreate,
        queue_execute: FnQueueExecute,
        queue_sync: FnQueueSync,
        queue_destroy: FnDestroy,
        event_pool_create: FnEventPoolCreate,
        event_create: FnEventCreate,
        event_host_signal: FnEventHostSignal,
        event_host_sync: FnEventHostSync,
        event_host_reset: FnEventHostReset,
        append_wait_events: FnAppendWaitOnEvents,
        append_signal_event: FnAppendSignalEvent,
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &[u8]) -> std::result::Result<T, KernelError> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            return Err(KernelError::Backend(format!(
                "ze_loader.dll is missing symbol {}",
                String::from_utf8_lossy(&name[..name.len() - 1])
            )));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }

    fn check(r: ZeResult, what: &str) -> Result<()> {
        if r == ZE_SUCCESS {
            Ok(())
        } else {
            Err(KernelError::Backend(format!("{what} failed: 0x{r:08x}")))
        }
    }

    fn c_name(bytes: &[u8]) -> String {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).to_string()
    }

    pub struct L0Backend {
        lib: *mut c_void,
        f: Fns,
        driver: *mut c_void,
        device: *mut c_void,
        ctx: *mut c_void,
        cmd: *mut c_void,
        /// Immediate command list on the copy-only queue group (falls back to `cmd`).
        copy_cmd: *mut c_void,
        /// Second immediate compute list created with ZE_COMMAND_QUEUE_FLAG_IN_ORDER
        /// (opt-in via HAOMANA_INORDER=1): the single-token decode path switches
        /// `cmd` to it (barriers skipped, the driver orders commands). Prefill and
        /// MTP verify keep the relaxed list where independent kernels overlap.
        cmd_ino: *mut c_void,
        /// True while `cmd` is the in-order list.
        ino_active: std::sync::atomic::AtomicBool,
        /// Dedicated regular command queue (compute group 0) that executes
        /// recorded command lists (`execute_list` / `sync_queue`).
        reg_queue: *mut c_void,
        /// Active recording target: while non-null, `cur_cmd` routes kernel,
        /// copy and barrier appends to this regular command list.
        rec: std::cell::Cell<*mut c_void>,
        /// Live recorded command lists (destroyed on drop).
        reg_lists: Mutex<Vec<*mut c_void>>,
        /// True when the last command appended to the active compute list was a
        /// barrier (used to skip back-to-back duplicate barriers).
        last_barrier: std::cell::Cell<bool>,
        bar_dedup: bool,
        module: *mut c_void,
        kernels: HashMap<&'static str, *mut c_void>,
        _xmx_modules: Vec<*mut c_void>,
        xmx_kernels: HashMap<&'static str, *mut c_void>,
        ts_slot: Mutex<u64>,
        info: DeviceInfo,
        props: ZeDeviceProperties,
        launches: AtomicU64,
        barriers: AtomicU64,
        group_sizes: Mutex<HashMap<String, u32>>,
        /// Per-kernel launch counters (opt-in via HAOMANA_LAUNCH_PROF=1).
        launch_prof: bool,
        launch_counts: Mutex<HashMap<String, u64>>,
    }
    unsafe impl Send for L0Backend {}
    unsafe impl Sync for L0Backend {}

    impl L0Backend {
        pub fn new() -> Result<Self> {
            unsafe {
                let lib = LoadLibraryA(b"ze_loader.dll\0".as_ptr());
                if lib.is_null() {
                    return Err(KernelError::Backend("cannot load ze_loader.dll".into()));
                }
                let f = Fns {
                    init: sym(lib, b"zeInit\0")?,
                    driver_get: sym(lib, b"zeDriverGet\0")?,
                    device_get: sym(lib, b"zeDeviceGet\0")?,
                    device_get_props: sym(lib, b"zeDeviceGetProperties\0")?,
                    device_get_mem_props: sym(lib, b"zeDeviceGetMemoryProperties\0")?,
                    device_get_queue_groups: sym(lib, b"zeDeviceGetCommandQueueGroupProperties\0")?,
                    context_create: sym(lib, b"zeContextCreate\0")?,
                    cmdlist_create_immediate: sym(lib, b"zeCommandListCreateImmediate\0")?,
                    append_mem_copy: sym(lib, b"zeCommandListAppendMemoryCopy\0")?,
                    append_launch: sym(lib, b"zeCommandListAppendLaunchKernel\0")?,
                    append_timestamp: sym(lib, b"zeCommandListAppendWriteGlobalTimestamp\0")?,
                    append_barrier: sym(lib, b"zeCommandListAppendBarrier\0")?,
                    host_sync: sym(lib, b"zeCommandListHostSynchronize\0")?,
                    mem_alloc_device: sym(lib, b"zeMemAllocDevice\0")?,
                    mem_alloc_host: sym(lib, b"zeMemAllocHost\0")?,
                    mem_free: sym(lib, b"zeMemFree\0")?,
                    module_create: sym(lib, b"zeModuleCreate\0")?,
                    log_get_string: sym(lib, b"zeModuleBuildLogGetString\0")?,
                    log_destroy: sym(lib, b"zeModuleBuildLogDestroy\0")?,
                    kernel_create: sym(lib, b"zeKernelCreate\0")?,
                    kernel_set_group_size: sym(lib, b"zeKernelSetGroupSize\0")?,
                    kernel_set_arg: sym(lib, b"zeKernelSetArgumentValue\0")?,
                    kernel_destroy: sym(lib, b"zeKernelDestroy\0")?,
                    module_destroy: sym(lib, b"zeModuleDestroy\0")?,
                    cmdlist_destroy: sym(lib, b"zeCommandListDestroy\0")?,
                    context_destroy: sym(lib, b"zeContextDestroy\0")?,
                    cmdlist_create: sym(lib, b"zeCommandListCreate\0")?,
                    cmdlist_close: sym(lib, b"zeCommandListClose\0")?,
                    cmdlist_reset: sym(lib, b"zeCommandListReset\0")?,
                    queue_create: sym(lib, b"zeCommandQueueCreate\0")?,
                    queue_execute: sym(lib, b"zeCommandQueueExecuteCommandLists\0")?,
                    queue_sync: sym(lib, b"zeCommandQueueSynchronize\0")?,
                    queue_destroy: sym(lib, b"zeCommandQueueDestroy\0")?,
                    event_pool_create: sym(lib, b"zeEventPoolCreate\0")?,
                    event_create: sym(lib, b"zeEventCreate\0")?,
                    event_host_signal: sym(lib, b"zeEventHostSignal\0")?,
                    event_host_sync: sym(lib, b"zeEventHostSynchronize\0")?,
                    event_host_reset: sym(lib, b"zeEventHostReset\0")?,
                    append_wait_events: sym(lib, b"zeCommandListAppendWaitOnEvents\0")?,
                    append_signal_event: sym(lib, b"zeCommandListAppendSignalEvent\0")?,
                };
                check((f.init)(INIT_GPU), "zeInit")?;

                let mut n = 0u32;
                check((f.driver_get)(&mut n, std::ptr::null_mut()), "zeDriverGet(count)")?;
                if n == 0 {
                    return Err(KernelError::Backend("no Level Zero driver".into()));
                }
                let mut drivers = vec![std::ptr::null_mut::<c_void>(); n as usize];
                check((f.driver_get)(&mut n, drivers.as_mut_ptr()), "zeDriverGet")?;
                let driver = drivers[0];

                let mut nd = 0u32;
                check((f.device_get)(driver, &mut nd, std::ptr::null_mut()), "zeDeviceGet(count)")?;
                if nd == 0 {
                    return Err(KernelError::Backend("no Level Zero device".into()));
                }
                let mut devs = vec![std::ptr::null_mut::<c_void>(); nd as usize];
                check((f.device_get)(driver, &mut nd, devs.as_mut_ptr()), "zeDeviceGet")?;

                let mut chosen: Option<(*mut c_void, ZeDeviceProperties)> = None;
                for d in devs {
                    let mut props = ZeDeviceProperties::default();
                    props.stype = STYPE_DEVICE_PROPERTIES;
                    let r = (f.device_get_props)(d, &mut props);
                    if r == ZE_SUCCESS && props.dev_type == DEVICE_TYPE_GPU {
                        chosen = Some((d, props));
                        break;
                    }
                }
                let (device, props) = chosen
                    .ok_or_else(|| KernelError::Backend("no GPU device via Level Zero".into()))?;

                let cdesc = ZeContextDesc {
                    stype: STYPE_CONTEXT_DESC,
                    p_next: std::ptr::null(),
                    flags: 0,
                };
                let mut ctx: *mut c_void = std::ptr::null_mut();
                check((f.context_create)(driver, &cdesc, &mut ctx), "zeContextCreate")?;

                // Primary compute immediate command list: default (relaxed)
                // ordering, so independent kernels can overlap (prefill, MTP verify).
                let qdesc = ZeCommandQueueDesc {
                    stype: STYPE_COMMAND_QUEUE_DESC,
                    p_next: std::ptr::null(),
                    ordinal: 0,
                    index: 0,
                    flags: 0,
                    mode: 0, // default
                    priority: 0,
                };
                let mut cmd: *mut c_void = std::ptr::null_mut();
                check(
                    (f.cmdlist_create_immediate)(ctx, device, &qdesc, &mut cmd),
                    "zeCommandListCreateImmediate",
                )?;

                // In-order compute list (default on; HAOMANA_INORDER=0 disables): used by the
                // single-token decode path, where every command is separated by a
                // barrier and the driver's in-order execution replaces them
                // (measured -0.5..-1.2 ms/tok on sky530 decode, token gate PASS).
                let mut cmd_ino: *mut c_void = std::ptr::null_mut();
                if std::env::var("HAOMANA_INORDER").map(|v| v != "0").unwrap_or(true) {
                    let qdesc_ino = ZeCommandQueueDesc {
                        stype: STYPE_COMMAND_QUEUE_DESC,
                        p_next: std::ptr::null(),
                        ordinal: 0,
                        index: 0,
                        flags: 2, // ZE_COMMAND_QUEUE_FLAG_IN_ORDER
                        mode: 0,
                        priority: 0,
                    };
                    let mut c: *mut c_void = std::ptr::null_mut();
                    if (f.cmdlist_create_immediate)(ctx, device, &qdesc_ino, &mut c) == ZE_SUCCESS
                        && !c.is_null()
                    {
                        cmd_ino = c;
                    }
                }

                // Dedicated copy-engine queue (queue group with COPY but not
                // COMPUTE): staging H2D copies on the compute queue block the
                // kernels behind them and close the L0 batch. Best effort: on
                // devices without a copy-only group this stays the compute list.
                let mut copy_cmd: *mut c_void = cmd;
                {
                    let mut nqg = 0u32;
                    if (f.device_get_queue_groups)(device, &mut nqg, std::ptr::null_mut()) == ZE_SUCCESS && nqg > 0 {
                        let mut qgs: Vec<ZeCommandQueueGroupProperties> = (0..nqg)
                            .map(|_| unsafe { std::mem::zeroed() })
                            .collect();
                        for q in qgs.iter_mut() {
                            q.stype = 0x6; // ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES
                        }
                        if (f.device_get_queue_groups)(device, &mut nqg, qgs.as_mut_ptr()) == ZE_SUCCESS {
                            for (i, q) in qgs.iter().enumerate() {
                                let is_copy = (q.flags & 2) != 0; // COPY
                                let is_compute = (q.flags & 1) != 0; // COMPUTE
                                if is_copy && !is_compute && q.num_queues > 0 {
                                    let cq = ZeCommandQueueDesc {
                                        stype: STYPE_COMMAND_QUEUE_DESC,
                                        p_next: std::ptr::null(),
                                        ordinal: i as u32,
                                        index: 0,
                                        flags: 0,
                                        mode: 1, // ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS
                                        priority: 0,
                                    };
                                    let mut ccmd: *mut c_void = std::ptr::null_mut();
                                    if (f.cmdlist_create_immediate)(ctx, device, &cq, &mut ccmd) == ZE_SUCCESS
                                        && !ccmd.is_null()
                                    {
                                        copy_cmd = ccmd;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }

                // Load the AOT native module (ocloc output) with all kernels.
                let mdesc = ZeModuleDesc {
                    stype: STYPE_MODULE_DESC,
                    p_next: std::ptr::null(),
                    format: MODULE_FORMAT_NATIVE,
                    input_size: KERNELS_BIN.len(),
                    input_module: KERNELS_BIN.as_ptr(),
                    build_flags: b"\0".as_ptr(),
                    constants: std::ptr::null(),
                };
                let mut module: *mut c_void = std::ptr::null_mut();
                let mut log: *mut c_void = std::ptr::null_mut();
                let mr = (f.module_create)(ctx, device, &mdesc, &mut module, &mut log);
                if mr != ZE_SUCCESS {
                    let mut msg = format!("zeModuleCreate failed: 0x{mr:08x}");
                    if !log.is_null() {
                        let mut len = 0usize;
                        if (f.log_get_string)(log, &mut len, std::ptr::null_mut()) == ZE_SUCCESS && len > 0 {
                            let mut buf = vec![0u8; len + 1];
                            (f.log_get_string)(log, &mut len, buf.as_mut_ptr());
                            msg.push_str(&format!("; build log: {}", c_name(&buf)));
                        }
                        (f.log_destroy)(log);
                    }
                    return Err(KernelError::Backend(msg));
                }

                let mut kernels: HashMap<&'static str, *mut c_void> = HashMap::new();
                for &name in super::KERNEL_NAMES {
                    let mut cname = name.as_bytes().to_vec();
                    cname.push(0);
                    let kdesc = ZeKernelDesc {
                        stype: STYPE_KERNEL_DESC,
                        p_next: std::ptr::null(),
                        flags: 0,
                        kernel_name: cname.as_ptr(),
                    };
                    let mut kernel: *mut c_void = std::ptr::null_mut();
                    if let Err(e) = check((f.kernel_create)(module, &kdesc, &mut kernel), name) {
                        for k in kernels.values() {
                            (f.kernel_destroy)(*k);
                        }
                        (f.module_destroy)(module);
                        (f.cmdlist_destroy)(cmd);
                        (f.context_destroy)(ctx);
                        return Err(e);
                    }
                    check((f.kernel_set_group_size)(kernel, 64, 1, 1), "zeKernelSetGroupSize(64)")?;
                    kernels.insert(name, kernel);
                }

                // Second module: SYCL/ESIMD XMX GEMM kernels (loaded best-effort;
                // an unsupported driver just leaves the XMX path unavailable).
                let mut xmx_kernels: HashMap<&'static str, *mut c_void> = HashMap::new();
                let mut xmx_modules: Vec<*mut c_void> = Vec::new();
                {
                    // Container format: u32 count, then per ELF: u64 length + bytes.
                    let mut p = 0usize;
                    let count = if XMX_BIN.len() >= 4 {
                        u32::from_le_bytes(XMX_BIN[0..4].try_into().unwrap()) as usize
                    } else {
                        0
                    };
                    p += 4;
                    for _ in 0..count {
                        if p + 8 > XMX_BIN.len() {
                            break;
                        }
                        let len = u64::from_le_bytes(XMX_BIN[p..p + 8].try_into().unwrap()) as usize;
                        p += 8;
                        if p + len > XMX_BIN.len() {
                            break;
                        }
                        let blob = &XMX_BIN[p..p + len];
                        p += len;
                        let xmdesc = ZeModuleDesc {
                            stype: STYPE_MODULE_DESC,
                            p_next: std::ptr::null(),
                            format: MODULE_FORMAT_NATIVE,
                            input_size: blob.len(),
                            input_module: blob.as_ptr(),
                            build_flags: b"\0".as_ptr(),
                            constants: std::ptr::null(),
                        };
                        let mut xlog: *mut c_void = std::ptr::null_mut();
                        let mut xmx_module: *mut c_void = std::ptr::null_mut();
                        let xr = (f.module_create)(ctx, device, &xmdesc, &mut xmx_module, &mut xlog);
                        if xr == ZE_SUCCESS {
                            xmx_modules.push(xmx_module);
                            for &(rawname, alias) in XMX_KERNEL_NAMES {
                                let mut cname = rawname.as_bytes().to_vec();
                                cname.push(0);
                                let kdesc = ZeKernelDesc {
                                    stype: STYPE_KERNEL_DESC,
                                    p_next: std::ptr::null(),
                                    flags: 0,
                                    kernel_name: cname.as_ptr(),
                                };
                                let mut kernel: *mut c_void = std::ptr::null_mut();
                                if (f.kernel_create)(xmx_module, &kdesc, &mut kernel) == ZE_SUCCESS {
                                    let _ = (f.kernel_set_group_size)(kernel, 1, 1, 1);
                                    xmx_kernels.insert(alias, kernel);
                                }
                            }
                        } else if !xlog.is_null() {
                            (f.log_destroy)(xlog);
                        }
                    }
                }

                // Third module: SYCL/ESIMD dense decode GEMV kernels (Plan B
                // Phase 1, best-effort like the XMX module). 32-thread WGs.
                {
                    let mut p = 0usize;
                    let count = if GEMV_BIN.len() >= 4 {
                        u32::from_le_bytes(GEMV_BIN[0..4].try_into().unwrap()) as usize
                    } else {
                        0
                    };
                    p += 4;
                    for _ in 0..count {
                        if p + 8 > GEMV_BIN.len() {
                            break;
                        }
                        let len = u64::from_le_bytes(GEMV_BIN[p..p + 8].try_into().unwrap()) as usize;
                        p += 8;
                        if p + len > GEMV_BIN.len() {
                            break;
                        }
                        let blob = &GEMV_BIN[p..p + len];
                        p += len;
                        let gdesc = ZeModuleDesc {
                            stype: STYPE_MODULE_DESC,
                            p_next: std::ptr::null(),
                            format: MODULE_FORMAT_NATIVE,
                            input_size: blob.len(),
                            input_module: blob.as_ptr(),
                            build_flags: b" ".as_ptr(),
                            constants: std::ptr::null(),
                        };
                        let mut glog: *mut c_void = std::ptr::null_mut();
                        let mut gmod: *mut c_void = std::ptr::null_mut();
                        let gr = (f.module_create)(ctx, device, &gdesc, &mut gmod, &mut glog);
                        if gr == ZE_SUCCESS {
                            xmx_modules.push(gmod);
                            for &(rawname, alias) in GEMV_KERNEL_NAMES {
                                let mut cname = rawname.as_bytes().to_vec();
                                cname.push(0);
                                let kdesc = ZeKernelDesc {
                                    stype: STYPE_KERNEL_DESC,
                                    p_next: std::ptr::null(),
                                    flags: 0,
                                    kernel_name: cname.as_ptr(),
                                };
                                let mut kernel: *mut c_void = std::ptr::null_mut();
                                if (f.kernel_create)(gmod, &kdesc, &mut kernel) == ZE_SUCCESS {
                                    let _ = (f.kernel_set_group_size)(kernel, 32, 1, 1);
                                    xmx_kernels.insert(alias, kernel);
                                }
                            }
                        } else if !glog.is_null() {
                            (f.log_destroy)(glog);
                        }
                    }
                }

                let mut ts_ptr: *mut c_void = std::ptr::null_mut();
                let hdesc = ZeHostMemAllocDesc {
                    stype: STYPE_HOST_MEM_ALLOC_DESC,
                    p_next: std::ptr::null(),
                    flags: 1, // BIAS_CACHED
                };
                check((f.mem_alloc_host)(ctx, &hdesc, 64, 64, &mut ts_ptr), "zeMemAllocHost(ts)")?;

                let info = DeviceInfo {
                    name: c_name(&props.name),
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    vram_bytes: 0, // total VRAM query lands with the memory work in T4
                };
                // Regular compute queue (group 0) for recorded command lists.
                let qdesc_reg = ZeCommandQueueDesc {
                    stype: STYPE_COMMAND_QUEUE_DESC,
                    p_next: std::ptr::null(),
                    ordinal: 0,
                    index: 0,
                    flags: 0,
                    mode: 0,
                    priority: 0,
                };
                let mut reg_queue: *mut c_void = std::ptr::null_mut();
                check(
                    (f.queue_create)(ctx, device, &qdesc_reg, &mut reg_queue),
                    "zeCommandQueueCreate",
                )?;
                let mut group_sizes = HashMap::new();
                for &name in super::KERNEL_NAMES {
                    group_sizes.insert(name.to_string(), 64u32);
                }
                Ok(L0Backend {
                    lib,
                    f,
                    driver,
                    device,
                    ctx,
                    cmd,
                    copy_cmd,
                    cmd_ino,
                    ino_active: std::sync::atomic::AtomicBool::new(false),
                    reg_queue,
                    rec: std::cell::Cell::new(std::ptr::null_mut()),
                    reg_lists: Mutex::new(Vec::new()),
                    last_barrier: std::cell::Cell::new(false),
                    bar_dedup: std::env::var("HAOMANA_BAR_DEDUP").ok().as_deref() == Some("1"),
                    module,
                    kernels,
                    _xmx_modules: xmx_modules,
                    xmx_kernels,
                    ts_slot: Mutex::new(ts_ptr as u64),
                    info,
                    props,
                    launches: AtomicU64::new(0),
                    barriers: AtomicU64::new(0),
                    group_sizes: Mutex::new(group_sizes),
                    launch_prof: std::env::var_os("HAOMANA_LAUNCH_PROF").is_some(),
                    launch_counts: Mutex::new(HashMap::new()),
                })
            }
        }

        /// Device memory heaps (VRAM + shared system memory), as reported by Level Zero.
        pub fn memory_properties(&self) -> Vec<(String, u64)> {
            unsafe {
                let mut n = 0u32;
                if (self.f.device_get_mem_props)(self.device, &mut n, std::ptr::null_mut()) != ZE_SUCCESS || n == 0 {
                    return Vec::new();
                }
                let mut v: Vec<ZeDeviceMemoryProperties> = (0..n).map(|_| ZeDeviceMemoryProperties::default()).collect();
                for m in v.iter_mut() {
                    m.stype = 0x10; // ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES (0x10)
                }
                if (self.f.device_get_mem_props)(self.device, &mut n, v.as_mut_ptr()) != ZE_SUCCESS {
                    return Vec::new();
                }
                v.into_iter().take(n as usize).map(|m| (c_name(&m.name), m.total_size)).collect()
            }
        }

        pub fn timer_resolution(&self) -> u64 {
            self.props.timer_resolution
        }
        pub fn timestamp_valid_bits(&self) -> u32 {
            self.props.timestamp_valid_bits
        }
        pub fn max_mem_alloc_size(&self) -> u64 {
            self.props.max_mem_alloc_size
        }
        pub fn core_clock_rate(&self) -> u32 {
            self.props.core_clock_rate
        }
        /// Basic hardware geometry from zeDeviceGetProperties.
        pub fn hw_props(&self) -> (u32, u32, u32, u32, u32, u32) {
            (
                self.props.core_clock_rate,
                self.props.num_threads_per_eu,
                self.props.physical_eu_simd_width,
                self.props.num_eus_per_subslice,
                self.props.num_subslices_per_slice,
                self.props.num_slices,
            )
        }

        /// Pinned host allocation with an explicit `ze_host_mem_alloc_flags_t` (for bandwidth experiments).
        pub fn alloc_host_pinned_flags(&self, bytes: usize, flags: u32) -> Result<u64> {
            let desc = ZeHostMemAllocDesc {
                stype: STYPE_HOST_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags,
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_host)(self.ctx, &desc, bytes.max(1), 64, &mut p) },
                "zeMemAllocHost(flags)",
            )?;
            Ok(p as u64)
        }

        /// Append a barrier so later commands wait for all earlier ones (in particular
        /// across compute and copy engines: raw appends may otherwise overlap).
        /// Switch the active compute list between the relaxed list and the
        /// in-order list (no-op when no in-order list exists). While the in-order
        /// list is active, `append_barrier` is a no-op: the driver enforces the
        /// command dependencies itself.
        /// True when the in-order compute list was created (HAOMANA_INORDER=1).
        pub fn has_inorder(&self) -> bool {
            !self.cmd_ino.is_null()
        }

        pub fn set_inorder(&self, on: bool) {
            if self.cmd_ino.is_null() {
                return;
            }
            self.last_barrier.set(false);
            self.ino_active.store(on, Ordering::Relaxed);
        }

        #[inline]
        fn cur_cmd(&self) -> *mut c_void {
            let r = self.rec.get();
            if !r.is_null() {
                return r;
            }
            if self.cmd_ino.is_null() {
                return self.cmd;
            }
            if self.ino_active.load(Ordering::Relaxed) {
                self.cmd_ino
            } else {
                self.cmd
            }
        }

        /// Start recording a regular compute command list (queue group 0,
        /// `in_order` = ZE_COMMAND_LIST_FLAG_IN_ORDER). While recording,
        /// `launch` / `launch_wg` / `copy_*_async` / `append_barrier` append
        /// to the list instead of the immediate list. Close it with
        /// `record_end`, then execute it with `execute_list` + `sync_queue`.
        /// Recording cannot be nested.
        pub fn record_begin(&self, in_order: bool) -> Result<u64> {
            if !self.rec.get().is_null() {
                return Err(KernelError::Backend("record_begin: already recording".into()));
            }
            let desc = ZeCommandListDesc {
                stype: STYPE_COMMAND_LIST_DESC,
                p_next: std::ptr::null(),
                command_queue_group_ordinal: 0,
                flags: if in_order { COMMAND_LIST_FLAG_IN_ORDER } else { 0 },
            };
            let mut cl: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.cmdlist_create)(self.ctx, self.device, &desc, &mut cl) },
                "zeCommandListCreate",
            )?;
            self.last_barrier.set(false);
            self.rec.set(cl);
            self.reg_lists.lock().unwrap().push(cl);
            Ok(cl as u64)
        }

        /// Close the list opened by `record_begin` and switch appends back to
        /// the immediate list.
        pub fn record_end(&self, list: u64) -> Result<()> {
            if self.rec.get() as u64 != list {
                return Err(KernelError::Backend("record_end: not the active list".into()));
            }
            self.rec.set(std::ptr::null_mut());
            self.last_barrier.set(false);
            check(unsafe { (self.f.cmdlist_close)(list as *mut c_void) }, "zeCommandListClose")
        }

        /// Submit a closed list on the regular queue (asynchronous; wait with
        /// `sync_queue`, or an event for overlap with the immediate list).
        pub fn execute_list(&self, list: u64) -> Result<()> {
            let mut l = list as *mut c_void;
            check(
                unsafe { (self.f.queue_execute)(self.reg_queue, 1, &mut l, std::ptr::null_mut()) },
                "zeCommandQueueExecuteCommandLists",
            )
        }

        /// Submit several closed lists in order on the regular queue.
        pub fn execute_lists(&self, lists: &[u64]) -> Result<()> {
            let mut v: Vec<*mut c_void> = lists.iter().map(|&l| l as *mut c_void).collect();
            check(
                unsafe {
                    (self.f.queue_execute)(
                        self.reg_queue,
                        v.len() as u32,
                        v.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandQueueExecuteCommandLists",
            )
        }

        /// Host-synchronize the regular queue (all submitted lists complete).
        pub fn sync_queue(&self) -> Result<()> {
            check(
                unsafe { (self.f.queue_sync)(self.reg_queue, u64::MAX) },
                "zeCommandQueueSynchronize",
            )
        }

        /// Reset a closed list so it can be recorded again.
        pub fn reset_list(&self, list: u64) -> Result<()> {
            self.last_barrier.set(false);
            check(unsafe { (self.f.cmdlist_reset)(list as *mut c_void) }, "zeCommandListReset")
        }

        /// Destroy a recorded list (not executing, not recording).
        pub fn destroy_list(&self, list: u64) -> Result<()> {
            if self.rec.get() as u64 == list {
                self.rec.set(std::ptr::null_mut());
            }
            check(unsafe { (self.f.cmdlist_destroy)(list as *mut c_void) }, "zeCommandListDestroy")?;
            self.reg_lists.lock().unwrap().retain(|&p| p as u64 != list);
            Ok(())
        }

        /// Append a wait on host-signalable / device events to the active list.
        pub fn append_wait_events(&self, events: &[u64]) -> Result<()> {
            let mut v: Vec<*mut c_void> = events.iter().map(|&e| e as *mut c_void).collect();
            self.last_barrier.set(false);
            check(
                unsafe { (self.f.append_wait_events)(self.cur_cmd(), v.len() as u32, v.as_mut_ptr()) },
                "zeCommandListAppendWaitOnEvents",
            )
        }

        /// Append an event signal to the active list.
        pub fn append_signal_event(&self, event: u64) -> Result<()> {
            self.last_barrier.set(false);
            check(
                unsafe { (self.f.append_signal_event)(self.cur_cmd(), event as *mut c_void) },
                "zeCommandListAppendSignalEvent",
            )
        }

        /// Create an event pool with host-visible events.
        pub fn create_event_pool(&self, count: u32) -> Result<u64> {
            let desc = ZeEventPoolDesc {
                stype: STYPE_EVENT_POOL_DESC,
                p_next: std::ptr::null(),
                flags: EVENT_POOL_FLAG_HOST_VISIBLE,
                count,
            };
            let mut pool: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.event_pool_create)(self.ctx, &desc, 0, std::ptr::null_mut(), &mut pool) },
                "zeEventPoolCreate",
            )?;
            Ok(pool as u64)
        }

        /// Create an event in `pool` at `index`. `signal`/`wait` are scope
        /// flags (`EVENT_SCOPE_HOST` flushes to host visibility).
        pub fn create_event(&self, pool: u64, index: u32, signal: u32, wait: u32) -> Result<u64> {
            let desc = ZeEventDesc {
                stype: STYPE_EVENT_DESC,
                p_next: std::ptr::null(),
                index,
                signal,
                wait,
            };
            let mut ev: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.event_create)(pool as *mut c_void, &desc, &mut ev) },
                "zeEventCreate",
            )?;
            Ok(ev as u64)
        }

        /// Signal an event from the host.
        pub fn event_host_signal(&self, ev: u64) -> Result<()> {
            check(unsafe { (self.f.event_host_signal)(ev as *mut c_void) }, "zeEventHostSignal")
        }

        /// Host-synchronize on an event (UINT64_MAX = block until signaled).
        pub fn event_host_sync(&self, ev: u64) -> Result<()> {
            check(
                unsafe { (self.f.event_host_sync)(ev as *mut c_void, u64::MAX) },
                "zeEventHostSynchronize",
            )
        }

        /// Reset an event to the unsignaled state.
        pub fn event_host_reset(&self, ev: u64) -> Result<()> {
            check(unsafe { (self.f.event_host_reset)(ev as *mut c_void) }, "zeEventHostReset")
        }

        pub fn append_barrier(&self) -> Result<()> {
            if self.bar_dedup && self.last_barrier.replace(true) {
                return Ok(());
            }
            self.last_barrier.set(true);
            if !self.cmd_ino.is_null() && self.ino_active.load(Ordering::Relaxed) {
                return Ok(());
            }
            self.barriers.fetch_add(1, Ordering::Relaxed);
            check(
                unsafe { (self.f.append_barrier)(self.cur_cmd(), std::ptr::null_mut(), 0, std::ptr::null_mut()) },
                "zeCommandListAppendBarrier",
            )
        }

        pub fn sync_inner(&self) -> Result<()> {
            check(unsafe { (self.f.host_sync)(self.cur_cmd(), u64::MAX) }, "zeCommandListHostSynchronize")
        }

        /// Append a device global-timestamp write into `slot` (host-pinned device-addressable u64).
        pub fn append_timestamp(&self, slot: u64) -> Result<()> {
            self.last_barrier.set(false);
            check(
                unsafe {
                    (self.f.append_timestamp)(
                        self.cur_cmd(),
                        slot as *mut u64,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendWriteGlobalTimestamp",
            )
        }

        /// (total kernel launches, total barriers appended) on the immediate command list.
        pub fn launch_counters(&self) -> (u64, u64) {
            (self.launches.load(Ordering::Relaxed), self.barriers.load(Ordering::Relaxed))
        }

        /// Drain the per-kernel launch counters (sorted descending); empty when
        /// HAOMANA_LAUNCH_PROF is not set.
        pub fn launch_prof_take(&self) -> Vec<(String, u64)> {
            let mut m = self.launch_counts.lock().unwrap();
            let mut v: Vec<(String, u64)> = m.drain().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            v
        }

        /// Raw Level Zero handles (context, device, immediate compute command list)
        /// for native kernel DLLs that attach a SYCL queue to this command stream.
        pub fn native_handles(&self) -> (u64, u64, u64) {
            (self.ctx as u64, self.device as u64, self.cur_cmd() as u64)
        }

        /// Append a kernel launch with an explicit workgroup size (x dimension only;
        /// y/z stay 1). The size is cached per kernel and only re-set when it changes.
        pub fn launch_wg(&self, name: &str, args: &[KernelArg], groups: [u32; 3], local_x: u32) -> Result<()> {
            let need_set = {
                let mut gs = self.group_sizes.lock().unwrap();
                let cur = gs.entry(name.to_string()).or_insert(64);
                if *cur != local_x {
                    *cur = local_x;
                    true
                } else {
                    false
                }
            };
            if need_set {
                let kernel = *self
                    .kernels
                    .get(name)
                    .or_else(|| self.xmx_kernels.get(name))
                    .ok_or_else(|| KernelError::Backend(format!("unknown kernel {name}")))?;
                check(
                    unsafe { (self.f.kernel_set_group_size)(kernel, local_x, 1, 1) },
                    "zeKernelSetGroupSize",
                )?;
            }
            self.launch(name, args, groups)
        }

        /// Append a kernel launch (asynchronous; call `sync_inner` before reusing buffers).
        pub fn launch(&self, name: &str, args: &[KernelArg], groups: [u32; 3]) -> Result<()> {
            self.launches.fetch_add(1, Ordering::Relaxed);
            if self.launch_prof {
                *self.launch_counts.lock().unwrap().entry(name.to_string()).or_insert(0) += 1;
            }
            let kernel = *self
                .kernels
                .get(name)
                .or_else(|| self.xmx_kernels.get(name))
                .ok_or_else(|| KernelError::Backend(format!("unknown kernel {name}")))?;
            for (i, &arg) in args.iter().enumerate() {
                let r = unsafe {
                    match arg {
                        KernelArg::Ptr(v) => {
                            (self.f.kernel_set_arg)(kernel, i as u32, 8, &v as *const u64 as *const c_void)
                        }
                        KernelArg::U32(v) => {
                            (self.f.kernel_set_arg)(kernel, i as u32, 4, &v as *const u32 as *const c_void)
                        }
                        KernelArg::I32(v) => {
                            (self.f.kernel_set_arg)(kernel, i as u32, 4, &v as *const i32 as *const c_void)
                        }
                        KernelArg::F32(v) => {
                            (self.f.kernel_set_arg)(kernel, i as u32, 4, &v as *const f32 as *const c_void)
                        }
                        KernelArg::U64(v) => {
                            (self.f.kernel_set_arg)(kernel, i as u32, 8, &v as *const u64 as *const c_void)
                        }
                    }
                };
                if r != ZE_SUCCESS {
                    return Err(KernelError::Backend(format!("{name}: set arg {i} failed: 0x{r:08x}")));
                }
            }
            self.last_barrier.set(false);
            let gc = ZeGroupCount { x: groups[0], y: groups[1], z: groups[2] };
            check(
                unsafe {
                    (self.f.append_launch)(
                        self.cur_cmd(),
                        kernel,
                        &gc,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendLaunchKernel",
            )
        }

        pub fn copy_h2d_async(&self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<()> {
            self.last_barrier.set(false);
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.cur_cmd(),
                        dst_device as *mut c_void,
                        src_host as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(h2d)",
            )
        }

        pub fn copy_d2h_async(&self, dst_host: *mut u8, src_device: u64, bytes: usize) -> Result<()> {
            self.last_barrier.set(false);
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.cur_cmd(),
                        dst_host as *mut c_void,
                        src_device as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(d2h)",
            )
        }

        /// Device-to-device copy on the immediate command list (state snapshots).
        pub fn copy_d2d_async(&self, dst_device: u64, src_device: u64, bytes: usize) -> Result<()> {
            self.last_barrier.set(false);
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.cur_cmd(),
                        dst_device as *mut c_void,
                        src_device as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(d2d)",
            )
        }

        /// H2D copy on the dedicated copy-engine queue (falls back to the
        /// compute queue when the device has no copy-only queue group). The
        /// caller must `copyq_sync()` before the destination is consumed.
        pub fn copy_h2d_async_copyq(&self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<()> {
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.copy_cmd,
                        dst_device as *mut c_void,
                        src_host as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(h2d copyq)",
            )
        }

        pub fn copy_d2h_async_copyq(&self, dst_host: *mut u8, src_device: u64, bytes: usize) -> Result<()> {
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.copy_cmd,
                        dst_host as *mut c_void,
                        src_device as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(d2h copyq)",
            )
        }

        /// Wait for all copies appended to the copy-engine queue.
        pub fn copyq_sync(&self) -> Result<()> {
            if self.copy_cmd == self.cmd {
                return Ok(());
            }
            check(unsafe { (self.f.host_sync)(self.copy_cmd, u64::MAX) }, "zeCommandListHostSynchronize(copyq)")
        }

        pub fn has_copy_queue(&self) -> bool {
            self.copy_cmd != self.cmd
        }

        pub fn launch_gemv_async(&self, y: u64, x: u64, w: u64, n: u32, k: u32) -> Result<()> {
            self.launch(
                "haomana_gemv_bf16",
                &[
                    KernelArg::Ptr(y),
                    KernelArg::Ptr(x),
                    KernelArg::Ptr(w),
                    KernelArg::U32(n),
                    KernelArg::U32(k),
                ],
                [n, 1, 1],
            )
        }
    }

    impl Drop for L0Backend {
        fn drop(&mut self) {
            unsafe {
                if let Ok(slot) = self.ts_slot.lock() {
                    if *slot != 0 {
                        (self.f.mem_free)(self.ctx, *slot as *mut c_void);
                    }
                }
                if let Ok(mut lists) = self.reg_lists.lock() {
                    for cl in lists.drain(..) {
                        if !cl.is_null() {
                            (self.f.cmdlist_destroy)(cl);
                        }
                    }
                }
                if !self.reg_queue.is_null() {
                    (self.f.queue_destroy)(self.reg_queue);
                }
                for k in self.kernels.values() {
                    (self.f.kernel_destroy)(*k);
                }
                if !self.module.is_null() {
                    (self.f.module_destroy)(self.module);
                }
                if !self.copy_cmd.is_null() && self.copy_cmd != self.cmd {
                    (self.f.cmdlist_destroy)(self.copy_cmd);
                }
                if !self.cmd_ino.is_null() {
                    (self.f.cmdlist_destroy)(self.cmd_ino);
                }
                if !self.cmd.is_null() {
                    (self.f.cmdlist_destroy)(self.cmd);
                }
                if !self.ctx.is_null() {
                    (self.f.context_destroy)(self.ctx);
                }
                let _ = self.driver;
                let _ = self.device;
                if !self.lib.is_null() {
                    FreeLibrary(self.lib);
                }
            }
        }
    }

    impl KernelBackend for L0Backend {
        fn name(&self) -> &'static str {
            "l0"
        }

        fn device_info(&self) -> Result<DeviceInfo> {
            Ok(self.info.clone())
        }

        fn alloc_device(&self, bytes: usize) -> Result<u64> {
            let desc = ZeDeviceMemAllocDesc {
                stype: STYPE_DEVICE_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags: 0,
                ordinal: 0,
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_device)(self.ctx, &desc, bytes.max(1), 64, self.device, &mut p) },
                "zeMemAllocDevice",
            )?;
            Ok(p as u64)
        }

        fn alloc_host_pinned(&self, bytes: usize) -> Result<u64> {
            let desc = ZeHostMemAllocDesc {
                stype: STYPE_HOST_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags: 1, // ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_host)(self.ctx, &desc, bytes.max(1), 64, &mut p) },
                "zeMemAllocHost",
            )?;
            Ok(p as u64)
        }

        fn free(&self, ptr: u64) -> Result<()> {
            check(unsafe { (self.f.mem_free)(self.ctx, ptr as *mut c_void) }, "zeMemFree")
        }

        fn copy_h2d(&self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<()> {
            self.copy_h2d_async(dst_device, src_host, bytes)?;
            self.sync_inner()
        }

        fn copy_d2h(&self, dst_host: *mut u8, src_device: u64, bytes: usize) -> Result<()> {
            self.copy_d2h_async(dst_host, src_device, bytes)?;
            self.sync_inner()
        }

        fn gemv_bf16(&self, y: u64, x: u64, w: u64, n: u32, k: u32) -> Result<()> {
            self.launch_gemv_async(y, x, w, n, k)?;
            self.sync_inner()
        }

        fn synchronize(&self) -> Result<()> {
            self.sync_inner()
        }

        fn timestamp(&self) -> Result<u64> {
            let slot = *self.ts_slot.lock().unwrap();
            self.append_timestamp(slot)?;
            self.sync_inner()?;
            Ok(unsafe { *(slot as *const u64) })
        }
    }
}

#[cfg(windows)]
pub use imp::{L0Backend, ZeDeviceProperties};

#[cfg(not(windows))]
pub struct L0Backend;

#[cfg(not(windows))]
impl L0Backend {
    pub fn new() -> Result<Self> {
        Err(KernelError::Backend("Level Zero backend is Windows-only for now".into()))
    }
    pub fn launch(&self, _name: &str, _args: &[KernelArg], _groups: [u32; 3]) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copy_h2d_async(&self, _dst: u64, _src: *const u8, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copy_d2h_async(&self, _dst: *mut u8, _src: u64, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copy_d2d_async(&self, _dst: u64, _src: u64, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copy_h2d_async_copyq(&self, _dst: u64, _src: *const u8, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copy_d2h_async_copyq(&self, _dst: *mut u8, _src: u64, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn copyq_sync(&self) -> Result<()> {
        Ok(())
    }
    pub fn has_copy_queue(&self) -> bool {
        false
    }
    pub fn sync_inner(&self) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn launch_wg(&self, _name: &str, _args: &[KernelArg], _groups: [u32; 3], _local_x: u32) -> Result<()> {
        Err(KernelError::Unsupported("Level Zero"))
    }
    pub fn launch_counters(&self) -> (u64, u64) {
        (0, 0)
    }
    pub fn launch_prof_take(&self) -> Vec<(String, u64)> {
        Vec::new()
    }
    pub fn native_handles(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }
}
