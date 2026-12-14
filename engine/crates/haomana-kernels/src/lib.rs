//! Backend-agnostic compute boundary for HaoMana.
//!
//! The engine talks to the device only through [`KernelBackend`]. Plan A is
//! implemented in `haomana-kernels-l0` (Level Zero + AOT SPIR-V / native
//! binaries); a Vulkan backend (plan B) would be a drop-in sibling crate.
//!
//! Handles are plain `u64` device/unified addresses (Level Zero USM pointer
//! values, or any backend's equivalent) so the trait stays object-safe and
//! passes straight through the FFI boundary.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vram_bytes: u64,
}

#[derive(Debug)]
pub enum KernelError {
    Unsupported(&'static str),
    Backend(String),
    InvalidArgument(String),
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelError::Unsupported(what) => write!(f, "unsupported by this backend: {what}"),
            KernelError::Backend(msg) => write!(f, "backend error: {msg}"),
            KernelError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for KernelError {}

pub type Result<T> = std::result::Result<T, KernelError>;

/// Operator-level device interface (see plan §3 `KernelBackend`).
///
/// Shape conventions for the first kernels (T1 / T4):
/// - `gemv_bf16`: y[N] = W[N, K] (bf16 row-major) · x[K] (bf16), bf16 accumulate.
/// - `gemm_bf16`: C[M, N] = A[M, K] · B[K, N], all bf16.
/// Later ops (grouped MoE GEMM, QSA SDPA, DeltaNet step, quantized GEMV) are
/// added as their kernels land and pass numeric checks.
pub trait KernelBackend: Send + Sync {
    /// Short backend name, e.g. "l0".
    fn name(&self) -> &'static str;

    fn device_info(&self) -> Result<DeviceInfo>;

    /// Allocate device-local memory (USM device on L0), 64-byte aligned.
    fn alloc_device(&self, bytes: usize) -> Result<u64>;
    /// Allocate pinned host memory (L0: `zeMemAllocHost`), 64-byte aligned.
    fn alloc_host_pinned(&self, bytes: usize) -> Result<u64>;
    /// Free a pointer returned by `alloc_device` or `alloc_host_pinned`.
    fn free(&self, ptr: u64) -> Result<()>;

    fn copy_h2d(&self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<()>;
    fn copy_d2h(&self, dst_host: *mut u8, src_device: u64, bytes: usize) -> Result<()>;

    fn gemv_bf16(&self, y: u64, x: u64, w: u64, n: u32, k: u32) -> Result<()>;

    /// Wait for all previously submitted work on this backend.
    fn synchronize(&self) -> Result<()>;

    /// Device-side timestamp in device clock ticks (for timing kernels).
    fn timestamp(&self) -> Result<u64> {
        Err(KernelError::Unsupported("device timestamp"))
    }
}

/// CPU reference math used to check every kernel numerically (bf16-rounded
/// inputs, f32 accumulation). Kept here so tests for any backend share it.
pub mod reference {
    /// Round an f32 to bfloat16 precision (round-to-nearest-even) and back.
    pub fn f32_to_bf16_f32(v: f32) -> f32 {
        let bits = v.to_bits();
        let exp = (bits >> 23) & 0xff;
        if exp == 0xff {
            // inf / nan: keep as-is with low bits dropped
            return f32::from_bits(bits & 0xffff_0000);
        }
        let rounding = 0x7fff + ((bits >> 16) & 1);
        f32::from_bits((bits.wrapping_add(rounding)) & 0xffff_0000)
    }

    /// y[i] = sum_k w[i * k_len + k] * x[k], with bf16-rounded inputs and f32 accumulation.
    pub fn gemv_bf16(y: &mut [f32], x: &[f32], w: &[f32], k_len: usize) {
        assert_eq!(x.len(), k_len);
        assert_eq!(w.len(), y.len() * k_len);
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &w[i * k_len..(i + 1) * k_len];
            let mut acc = 0.0f32;
            for k in 0..k_len {
                acc += f32_to_bf16_f32(row[k]) * f32_to_bf16_f32(x[k]);
            }
            *yi = acc;
        }
    }

    /// RMSNorm: y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i].
    pub fn rmsnorm(y: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        assert_eq!(x.len(), y.len());
        assert_eq!(weight.len(), x.len());
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..x.len() {
            y[i] = x[i] * inv * weight[i];
        }
    }

    /// SwiGLU: out[i] = silu(gate[i]) * up[i].
    pub fn swiglu(out: &mut [f32], gate: &[f32], up: &[f32]) {
        assert_eq!(out.len(), gate.len());
        assert_eq!(out.len(), up.len());
        for i in 0..out.len() {
            let g = gate[i];
            out[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::reference::*;

    #[test]
    fn bf16_rounding_matches_truncation_with_even_rounding() {
        assert_eq!(f32_to_bf16_f32(1.0), 1.0);
        assert_eq!(f32_to_bf16_f32(-2.5), -2.5);
        // 1.00390625 = 1 + 2^-8: exactly halfway between two bf16 values -> ties to even (1.0)
        assert_eq!(f32_to_bf16_f32(1.003_906_25), 1.0);
        assert_eq!(f32_to_bf16_f32(1.011_718_75), 1.015_625);
    }

    #[test]
    fn gemv_small() {
        let x = [1.0f32, 2.0, -1.0];
        let w = [1.0f32, 0.0, 0.0, /* row 1 */ 0.5, 0.5, 0.0];
        let mut y = [0.0f32; 2];
        gemv_bf16(&mut y, &x, &w, 3);
        assert_eq!(y, [1.0, 1.5]);
    }

    #[test]
    fn rmsnorm_identity_weights() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut y = [0.0f32; 2];
        rmsnorm(&mut y, &x, &w, 0.0);
        let inv = 1.0 / (12.5f32).sqrt();
        assert!((y[0] - 3.0 * inv).abs() < 1e-6);
        assert!((y[1] - 4.0 * inv).abs() < 1e-6);
    }

    #[test]
    fn swiglu_basic() {
        let gate = [0.0f32, 1.0];
        let up = [5.0f32, 2.0];
        let mut out = [0.0f32; 2];
        swiglu(&mut out, &gate, &up);
        assert_eq!(out[0], 0.0);
        let expect = (1.0 / (1.0 + (-1.0f32).exp())) * 2.0;
        assert!((out[1] - expect).abs() < 1e-6);
    }
}
