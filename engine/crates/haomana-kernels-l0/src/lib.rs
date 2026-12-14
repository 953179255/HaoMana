//! Plan A backend: Rust host + Level Zero (`ze_loader.dll`) + AOT kernels.
//!
//! T1 (A0 POC) fills this in: dynamically resolve the ~15 Level Zero C
//! functions from `ze_loader.dll`, load an offline-compiled kernel module
//! (`ZE_MODULE_FORMAT_IL_SPIRV` or `ZE_MODULE_FORMAT_NATIVE`), allocate USM
//! device + pinned host memory (`zeMemAllocHost`), launch kernels, copy
//! results back, and read device timestamps.
//!
//! Nothing in this crate has touched the GPU yet; it stays a compile-safe stub
//! until the first GPU window is confirmed.

use haomana_kernels::{DeviceInfo, KernelBackend, KernelError, Result};

#[derive(Default)]
pub struct L0Backend {
    _private: (),
}

impl L0Backend {
    pub fn new() -> Self {
        Self::default()
    }
}

impl KernelBackend for L0Backend {
    fn name(&self) -> &'static str {
        "l0"
    }

    fn device_info(&self) -> Result<DeviceInfo> {
        Err(KernelError::Unsupported("T1: Level Zero backend not implemented yet"))
    }

    fn alloc_device(&self, _bytes: usize) -> Result<u64> {
        Err(KernelError::Unsupported("T1: zeMemAllocDevice"))
    }

    fn alloc_host_pinned(&self, _bytes: usize) -> Result<u64> {
        Err(KernelError::Unsupported("T1: zeMemAllocHost"))
    }

    fn free(&self, _ptr: u64) -> Result<()> {
        Err(KernelError::Unsupported("T1: zeMemFree"))
    }

    fn copy_h2d(&self, _dst_device: u64, _src_host: *const u8, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("T1: H2D copy"))
    }

    fn copy_d2h(&self, _dst_host: *mut u8, _src_device: u64, _bytes: usize) -> Result<()> {
        Err(KernelError::Unsupported("T1: D2H copy"))
    }

    fn gemv_bf16(&self, _y: u64, _x: u64, _w: u64, _n: u32, _k: u32) -> Result<()> {
        Err(KernelError::Unsupported("T1: gemv_bf16 kernel"))
    }

    fn synchronize(&self) -> Result<()> {
        Err(KernelError::Unsupported("T1: synchronize"))
    }
}
