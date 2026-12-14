// T1 POC kernel: y[N] = W[N, K] (bf16 row-major) * x[K] (bf16), f32 accumulate, bf16 output.
// Simple/workgroup-per-row implementation for the Level Zero pipeline check;
// ESIMD kernels (DPAS GEMM, quantized GEMV) come in T4.

static inline float bf16_to_f32(ushort v) {
    uint bits = ((uint)v) << 16;
    return as_float(bits);
}

static inline ushort f32_to_bf16(float f) {
    uint b = as_uint(f);
    uint r = 0x7FFFu + ((b >> 16) & 1u);
    return (ushort)((b + r) >> 16);
}

#define HM_WG 64

__kernel void haomana_gemv_bf16(__global ushort *y,
                                __global const ushort *x,
                                __global const ushort *w,
                                uint N, uint K) {
    uint row = get_group_id(0);
    if (row >= N) return;
    uint lid = get_local_id(0);
    __local float partial[HM_WG];
    __global const ushort *wr = w + (size_t)row * (size_t)K;
    float acc = 0.0f;
    for (uint k = lid; k < K; k += HM_WG) {
        acc += bf16_to_f32(wr[k]) * bf16_to_f32(x[k]);
    }
    partial[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) partial[lid] += partial[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        y[row] = f32_to_bf16(partial[0]);
    }
}
