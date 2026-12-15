// HaoMana AOT kernel set for Level Zero (offline-compiled by ocloc for bmg_g21).
//
// All GEMV kernels share one signature:
//   y(float[N]) = W * x(float[K])
// - W is stored in the GGUF quantisation format (row-major, row width K).
// - One workgroup of 64 work-items computes one output row; each work-item
//   owns 32-element chunks strided across the row, then a local reduction sums
//   the 64 partial results. K is always a multiple of 32.
//
// Supported weight types: BF16 (30), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_XS (23).

#define HM_WG 64

static inline float fp16_to_f32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp = (h >> 10) & 0x1fu;
    uint man = h & 0x3ffu;
    if (exp == 0x1fu) return as_float(sign | 0x7f800000u | (man << 13));
    if (exp == 0u) {
        float mag = (float)man * as_float(0x33800000u); // 2^-24
        return sign ? -mag : mag;
    }
    return as_float(sign | ((exp + 112u) << 23) | (man << 13));
}

static inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

static inline uint load_u16(__global const uchar *p) {
    return (uint)p[0] | ((uint)p[1] << 8);
}

static inline float wg_reduce(__local float *buf, uint lid, float v) {
    buf[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) buf[lid] += buf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return buf[0];
}

// ---------------------------------------------------------------- T1 POC kernel
// y[N] = W[N, K] (bf16 row-major) * x[K] (bf16), f32 accumulate, bf16 output.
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
    if (lid == 0) y[row] = (ushort)((as_uint(partial[0]) + 0x7fffu + ((as_uint(partial[0]) >> 16) & 1u)) >> 16);
}

// ---------------------------------------------------------------- BF16 weights, f32 x/y
__kernel void hm_gemv_bf16(__global float *y,
                           __global const float *x,
                           __global const ushort *w,
                           uint N, uint K) {
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const ushort *wr = w + (ulong)row * (ulong)K;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        __global const ushort *wp = wr + (ulong)c * 32u;
        __global const float *xp = x + (ulong)c * 32u;
        float s = 0.0f;
        for (int t = 0; t < 32; t++) s += bf16_to_f32(wp[t]) * xp[t];
        acc += s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}

// ---------------------------------------------------------------- Q8_0 (32 elems, 34 bytes)
__kernel void hm_gemv_q8_0(__global float *y,
                           __global const float *x,
                           __global const uchar *w,
                           uint N, uint K) {
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const uchar *wr = w + (ulong)row * (ulong)nchunks * 34u;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        __global const uchar *b = wr + (ulong)c * 34u;
        float d = fp16_to_f32((ushort)load_u16(b));
        __global const char *qs = (__global const char *)(b + 2);
        __global const float *xp = x + (ulong)c * 32u;
        float s = 0.0f;
        for (int t = 0; t < 32; t++) s += (float)qs[t] * xp[t];
        acc += d * s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}

// ---------------------------------------------------------------- Q4_K (256 elems, 144 bytes)
__kernel void hm_gemv_q4_k(__global float *y,
                           __global const float *x,
                           __global const uchar *w,
                           uint N, uint K) {
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 144u;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        uint blk = c >> 3;
        uint k = c & 7u;
        uint sb = k >> 1;
        uint hi = k & 1u;
        __global const uchar *b = wr + (ulong)blk * 144u;
        float d = fp16_to_f32((ushort)load_u16(b));
        float dmin = fp16_to_f32((ushort)load_u16(b + 2));
        __global const uchar *sc = b + 4;
        uint j = 2u * sb + hi;
        uint s_val, m_val;
        if (j < 4u) {
            s_val = sc[j] & 63u;
            m_val = sc[j + 4] & 63u;
        } else {
            s_val = (uint)(sc[j + 4] & 15u) | ((uint)(sc[j - 4] >> 6) << 4);
            m_val = (uint)(sc[j + 4] >> 4) | ((uint)(sc[j] >> 6) << 4);
        }
        float dl = d * (float)s_val;
        float ml = dmin * (float)m_val;
        __global const uchar *qs = b + 16 + 32u * sb;
        __global const float *xp = x + (ulong)c * 32u;
        float s = 0.0f;
        for (int t = 0; t < 32; t++) {
            uint byte = qs[t];
            uint q = hi ? (byte >> 4) : (byte & 15u);
            s += (dl * (float)q - ml) * xp[t];
        }
        acc += s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}

// ---------------------------------------------------------------- Q5_K (256 elems, 176 bytes)
__kernel void hm_gemv_q5_k(__global float *y,
                           __global const float *x,
                           __global const uchar *w,
                           uint N, uint K) {
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 176u;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        uint blk = c >> 3;
        uint k = c & 7u;
        uint sb = k >> 1;
        uint hi = k & 1u;
        __global const uchar *b = wr + (ulong)blk * 176u;
        float d = fp16_to_f32((ushort)load_u16(b));
        float dmin = fp16_to_f32((ushort)load_u16(b + 2));
        __global const uchar *sc = b + 4;
        __global const uchar *qh = b + 16;
        uint j = 2u * sb + hi;
        uint s_val, m_val;
        if (j < 4u) {
            s_val = sc[j] & 63u;
            m_val = sc[j + 4] & 63u;
        } else {
            s_val = (uint)(sc[j + 4] & 15u) | ((uint)(sc[j - 4] >> 6) << 4);
            m_val = (uint)(sc[j + 4] >> 4) | ((uint)(sc[j] >> 6) << 4);
        }
        float dl = d * (float)s_val;
        float ml = dmin * (float)m_val;
        __global const uchar *qs = b + 48 + 32u * sb;
        __global const float *xp = x + (ulong)c * 32u;
        uint bit = 2u * sb + hi;
        float s = 0.0f;
        for (int t = 0; t < 32; t++) {
            uint byte = qs[t];
            uint q = hi ? (byte >> 4) : (byte & 15u);
            q |= ((qh[t] >> bit) & 1u) << 4;
            s += (dl * (float)q - ml) * xp[t];
        }
        acc += s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}

// ---------------------------------------------------------------- Q6_K (256 elems, 210 bytes)
__kernel void hm_gemv_q6_k(__global float *y,
                           __global const float *x,
                           __global const uchar *w,
                           uint N, uint K) {
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 210u;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        uint blk = c >> 3;
        uint k = c & 7u;
        uint n2 = k >> 2;
        uint sub = k & 3u;
        __global const uchar *b = wr + (ulong)blk * 210u;
        __global const uchar *ql = b;
        __global const uchar *qh = b + 128;
        __global const char *sc = (__global const char *)(b + 192);
        float d = fp16_to_f32((ushort)load_u16(b + 208));
        __global const float *xp = x + (ulong)c * 32u;
        float s = 0.0f;
        for (int t = 0; t < 32; t++) {
            uint h = qh[32u * n2 + t];
            uint a = ql[64u * n2 + t];
            uint c2 = ql[64u * n2 + 32u + t];
            int q;
            if (sub == 0u)
                q = (int)((a & 15u) | (((h >> 0) & 3u) << 4)) - 32;
            else if (sub == 1u)
                q = (int)((c2 & 15u) | (((h >> 2) & 3u) << 4)) - 32;
            else if (sub == 2u)
                q = (int)((a >> 4) | (((h >> 4) & 3u) << 4)) - 32;
            else
                q = (int)((c2 >> 4) | (((h >> 6) & 3u) << 4)) - 32;
            int si = 8 * (int)n2 + (t >> 4) + 2 * (int)sub;
            s += (float)sc[si] * (float)q * xp[t];
        }
        acc += d * s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}

// ---------------------------------------------------------------- IQ4_XS (256 elems, 136 bytes)
__kernel void hm_gemv_iq4_xs(__global float *y,
                             __global const float *x,
                             __global const uchar *w,
                             uint N, uint K) {
    // KVALUES_IQ4NL lookup table
    __constant int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                             1, 13, 25, 38, 53, 69, 89, 113};
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint nchunks = K >> 5;
    __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 136u;
    float acc = 0.0f;
    for (uint c = lid; c < nchunks; c += HM_WG) {
        uint blk = c >> 3;
        uint k = c & 7u;
        __global const uchar *b = wr + (ulong)blk * 136u;
        float d = fp16_to_f32((ushort)load_u16(b));
        uint sh = load_u16(b + 2);
        __global const uchar *sl = b + 4;
        __global const uchar *qs = b + 8 + 16u * k;
        uint ls = ((uint)(sl[k >> 1] >> (4u * (k & 1u))) & 15u) |
                  (((sh >> (2u * k)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
        __global const float *xp = x + (ulong)c * 32u;
        float s = 0.0f;
        for (int t = 0; t < 16; t++) {
            uint qb = qs[t];
            s += (float)kv[qb & 15u] * xp[t] + (float)kv[qb >> 4] * xp[t + 16];
        }
        acc += dl * s;
    }
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) y[row] = total;
}
