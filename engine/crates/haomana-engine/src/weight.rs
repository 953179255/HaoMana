//! Read-only view of one GGUF weight matrix plus CPU GEMV helpers.
//!
//! GGUF stores tensors row-major with `ne0` fastest: for a matrix the logical
//! shape is `[out, in]` in memory order `[ne0 = in, ne1 = out, ...]`. Every
//! higher dimension (expert index) is a contiguous run of `ne1` rows.

use haomana_gguf::dequant;
use haomana_gguf::Gguf;
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub struct Weight<'a> {
    data: &'a [u8],
    pub ty: u32,
    pub ne0: usize,
    pub nrows: usize,
    pub row_bytes: usize,
}

impl<'a> Weight<'a> {
    pub fn new(g: &'a Gguf, name: &str) -> Result<Self, String> {
        let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let ne0 = *t.dims.first().ok_or_else(|| format!("{name}: no dims"))? as usize;
        let nrows: usize = t.dims.iter().skip(1).product::<u64>().max(1) as usize;
        Self::from_tensor(g, t, ne0, nrows)
    }

    pub fn from_tensor(g: &'a Gguf, t: &haomana_gguf::TensorInfo, ne0: usize, nrows: usize) -> Result<Self, String> {
        let row_bytes = dequant::row_byte_size(t.ggml_type, ne0)
            .ok_or_else(|| format!("{}: unsupported type {} for ne0={ne0}", t.name, t.ggml_type))?;
        let data = g.tensor_bytes(t);
        let need = row_bytes.checked_mul(nrows).ok_or_else(|| format!("{}: size overflow", t.name))?;
        if data.len() < need {
            return Err(format!(
                "{}: mapped bytes {} < needed {need} (type {})",
                t.name,
                data.len(),
                t.ggml_type
            ));
        }
        Ok(Weight { data: &data[..need], ty: t.ggml_type, ne0, nrows, row_bytes })
    }

    /// Sub-view of `count` consecutive rows starting at `start`.
    pub fn rows(&self, start: usize, count: usize) -> Weight<'a> {
        assert!(start + count <= self.nrows);
        Weight {
            data: &self.data[start * self.row_bytes..(start + count) * self.row_bytes],
            ty: self.ty,
            ne0: self.ne0,
            nrows: count,
            row_bytes: self.row_bytes,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Contiguous byte slice covering rows `[start_row, start_row + count)`.
    pub fn rows_bytes(&self, start_row: usize, count: usize) -> &'a [u8] {
        assert!(start_row + count <= self.nrows);
        &self.data[start_row * self.row_bytes..(start_row + count) * self.row_bytes]
    }

    #[inline]
    pub fn row_slice(&self, row: usize) -> &'a [u8] {
        &self.data[row * self.row_bytes..(row + 1) * self.row_bytes]
    }

    /// Dequantise one whole row into `out` (`out.len() == ne0`).
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        dequant::dequantize_row(self.ty, self.row_slice(row), out)
    }

    /// Dequantise the whole tensor (small tensors only).
    pub fn dequant_all(&self) -> Result<Vec<f32>, String> {
        let mut out = vec![0f32; self.ne0 * self.nrows];
        for r in 0..self.nrows {
            self.dequant_row(r, &mut out[r * self.ne0..(r + 1) * self.ne0])?;
        }
        Ok(out)
    }

    /// y[row] = dot(W_row, x) in f32, parallel over output rows.
    pub fn gemv(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        assert_eq!(x.len(), self.ne0, "gemv: x width mismatch");
        assert_eq!(out.len(), self.nrows, "gemv: output length mismatch");
        let ne0 = self.ne0;
        out.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; ne0],
            |buf, (r, y)| {
                self.dequant_row(r, buf).expect("row dequant");
                *y = dot(x, buf);
            },
        );
        Ok(())
    }

    pub fn gemv_vec(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0f32; self.nrows];
        self.gemv(x, &mut out)?;
        Ok(out)
    }

    /// Like `gemv`, but every weight element is first rounded to bf16 (the
    /// engine's bf16 storage for tensors the GGUF keeps as F32, e.g. routers).
    pub fn gemv_bf16_weights(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let ne0 = self.ne0;
        let mut out = vec![0f32; self.nrows];
        out.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; ne0],
            |buf, (r, y)| {
                self.dequant_row(r, buf).expect("row dequant");
                for v in buf.iter_mut() {
                    *v = round_bf16(*v);
                }
                *y = dot(x, buf);
            },
        );
        Ok(out)
    }
}

#[inline]
pub fn round_bf16(v: f32) -> f32 {
    haomana_kernels::reference::f32_to_bf16_f32(v)
}

pub fn round_bf16_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = round_bf16(*v);
    }
}

/// f32 dot product with 8 independent accumulators (autovectorises cleanly).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0f32; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += a[i + j] * b[i + j];
        }
        i += 8;
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
