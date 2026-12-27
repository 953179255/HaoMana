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

// ================================================================ state kernels
// Elementwise / reduction / recurrence kernels that keep activations and
// recurrent state resident on the device, so a token needs only ~1 host sync
// per MoE layer (router logits) instead of one per GEMV batch.

static inline float round_bf16_f32(float v) {
    uint b = as_uint(v);
    if (((b >> 23) & 0xffu) == 0xffu) return as_float(b & 0xffff0000u);
    uint r = 0x7fffu + ((b >> 16) & 1u);
    return as_float((b + r) & 0xffff0000u);
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

static inline float softplus_f(float x) {
    return x > 20.0f ? x : log1p(exp(x));
}

// ---------------------------------------------------------------- zero / bf16
__kernel void hm_zero(__global float *p, uint n) {
    uint i = get_global_id(0);
    if (i < n) p[i] = 0.0f;
}

__kernel void hm_bf16_round(__global float *p, uint n) {
    uint i = get_global_id(0);
    if (i < n) p[i] = round_bf16_f32(p[i]);
}

// ---------------------------------------------------------------- hyper-connection read
// Per-stream RMSNorm of r[hc, n]: xn = r * inv * gamma (f32), xq = bf16(xn).
__kernel void hm_gr_norm(__global float *xn, __global float *xq,
                         __global const float *r, __global const float *gamma,
                         uint n, uint hc, float eps) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __global const float *row = r + (ulong)c * n;
    __global const float *g = gamma + (ulong)c * n;
    double ss = 0.0;
    for (uint d = lid; d < n; d += HM_WG) {
        double v = (double)row[d];
        ss += v * v;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)n + (double)eps));
    __global float *xnc = xn + (ulong)c * n;
    __global float *xqc = xq + (ulong)c * n;
    for (uint d = lid; d < n; d += HM_WG) {
        float v = row[d] * inv * g[d];
        xnc[d] = v;
        xqc[d] = round_bf16_f32(v);
    }
}

// lo[i] = bf16(silu(y[i] / div))  (in-place with y == lo allowed)
__kernel void hm_gr_lo(__global float *lo, __global const float *y, uint count, float div) {
    uint i = get_global_id(0);
    if (i < count) lo[i] = round_bf16_f32(silu_f(y[i] / div));
}

// inject[i] = bf16(y[i])
__kernel void hm_gr_inject(__global float *inject, __global const float *y, uint count) {
    uint i = get_global_id(0);
    if (i < count) inject[i] = round_bf16_f32(y[i]);
}

// mixed[d] = bf16(mean_c xn[c, d] * sigmoid(gate[c, d]))
__kernel void hm_gr_mix(__global float *mixed, __global const float *xn,
                        __global const float *gate, uint n, uint hc) {
    uint d = get_global_id(0);
    if (d >= n) return;
    float acc = 0.0f;
    for (uint c = 0; c < hc; c++)
        acc += xn[(ulong)c * n + d] * sigmoid_f(gate[(ulong)c * n + d]);
    mixed[d] = round_bf16_f32(acc / (float)hc);
}

// r[c, d] = bf16(r[c, d] + block_out[d] * 2*sigmoid(inject[c] / hc))
__kernel void hm_gr_write(__global float *r, __global const float *block_out,
                          __global const float *inject, uint n, uint hc) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    float w = 2.0f * sigmoid_f(inject[c] / (float)hc);
    __global float *row = r + (ulong)c * n;
    for (uint d = lid; d < n; d += HM_WG) {
        row[d] = round_bf16_f32(row[d] + block_out[d] * w);
    }
}

// ---------------------------------------------------------------- GDN
// Depthwise causal conv (kernel dc) with state ring, then SiLU.
__kernel void hm_gdn_conv(__global float *h, __global const float *qkv,
                          __global float *conv_state, __global const float *conv_w,
                          uint conv_c, uint dc) {
    uint c = get_global_id(0);
    if (c >= conv_c) return;
    float acc = 0.0f;
    for (uint i = 0; i + 1 < dc; i++)
        acc += conv_state[(ulong)i * conv_c + c] * conv_w[(ulong)c * dc + i];
    acc += qkv[c] * conv_w[(ulong)c * dc + (dc - 1)];
    for (uint i = 0; i + 2 < dc; i++)
        conv_state[(ulong)i * conv_c + c] = conv_state[(ulong)(i + 1) * conv_c + c];
    conv_state[(ulong)(dc - 2) * conv_c + c] = qkv[c];
    h[c] = silu_f(acc);
}

// Per-head L2 norm of q and k (first 2*hk*s_dim of h); q also scaled by 1/sqrt(s_dim).
__kernel void hm_gdn_l2(__global float *q, __global float *k, __global const float *h,
                        float eps, uint s_dim, uint hk, float q_scale) {
    uint head = get_group_id(0);
    if (head >= hk) return;
    uint lid = get_local_id(0);
    __local double lbq[HM_WG];
    __local double lbk[HM_WG];
    __global const float *qr = h + (ulong)head * s_dim;
    __global const float *kr = h + (ulong)hk * s_dim + (ulong)head * s_dim;
    double ssq = 0.0, ssk = 0.0;
    for (uint i = lid; i < s_dim; i += HM_WG) {
        double vq = (double)qr[i];
        double vk = (double)kr[i];
        ssq += vq * vq;
        ssk += vk * vk;
    }
    lbq[lid] = ssq;
    lbk[lid] = ssk;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) {
            lbq[lid] += lbq[lid + s];
            lbk[lid] += lbk[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float invq = (float)(1.0 / sqrt(lbq[0] + (double)eps));
    float invk = (float)(1.0 / sqrt(lbk[0] + (double)eps));
    __global float *qo = q + (ulong)head * s_dim;
    __global float *ko = k + (ulong)head * s_dim;
    for (uint i = lid; i < s_dim; i += HM_WG) {
        qo[i] = qr[i] * invq * q_scale;
        ko[i] = kr[i] * invk;
    }
}

// dec[i] = exp(ssm_a[i] * softplus(alpha[i] + dt[i])); beta[i] = sigmoid(beta_raw[i]).
__kernel void hm_gdn_gate(__global float *dec, __global float *beta,
                          __global const float *alpha, __global const float *beta_raw,
                          __global const float *ssm_a, __global const float *dt, uint hv) {
    uint i = get_global_id(0);
    if (i >= hv) return;
    float g = ssm_a[i] * softplus_f(alpha[i] + dt[i]);
    dec[i] = exp(g);
    beta[i] = sigmoid_f(beta_raw[i]);
}

// One GDN delta-rule step per v-head. State layout [head][i][j], i,j < s_dim.
__kernel void hm_gdn_step(__global float *y, __global float *state,
                          __global const float *q, __global const float *k,
                          __global const float *v,
                          __global const float *dec, __global const float *beta,
                          __global const float *z, __global const float *ssm_norm,
                          float eps, uint s_dim, uint hk, uint hv) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint lid = get_local_id(0);
    uint kh = head % hk;
    __global const float *kr = k + (ulong)kh * s_dim;
    __global const float *qr = q + (ulong)kh * s_dim;
    __global const float *vr = v + (ulong)head * s_dim;
    __global float *col = state + (ulong)head * s_dim * s_dim;
    float dhead = dec[head];
    float bhead = beta[head];
    __local float o_loc[256];
    __local double red[HM_WG];
    double ssq = 0.0;
    for (uint j = lid; j < s_dim; j += HM_WG) {
        // decay the column (materialised, matching the reference float rounding)
        for (uint i = 0; i < s_dim; i++)
            col[(ulong)i * s_dim + j] *= dhead;
        float sk = 0.0f;
        for (uint i = 0; i < s_dim; i++)
            sk += col[(ulong)i * s_dim + j] * kr[i];
        float d = (vr[j] - sk) * bhead;
        float o = 0.0f;
        for (uint i = 0; i < s_dim; i++) {
            float sv = col[(ulong)i * s_dim + j] + kr[i] * d;
            col[(ulong)i * s_dim + j] = sv;
            o += sv * qr[i];
        }
        o_loc[j] = o;
        ssq += (double)o * (double)o;
    }
    red[lid] = ssq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(red[0] / (double)s_dim + (double)eps));
    __global float *yo = y + (ulong)head * s_dim;
    for (uint j = lid; j < s_dim; j += HM_WG) {
        float zz = sigmoid_f(z[(ulong)head * s_dim + j]);
        yo[j] = round_bf16_f32(o_loc[j] * inv * ssm_norm[j] * zz);
    }
}

// ---------------------------------------------------------------- MoE
// dst[i] = bf16(silu(gate[i]) * up[i])
__kernel void hm_silu_mul_bf16(__global float *dst, __global const float *gate,
                               __global const float *up, uint count) {
    uint i = get_global_id(0);
    if (i < count) dst[i] = round_bf16_f32(silu_f(gate[i]) * up[i]);
}

// Routed expert activation: gu = [topk gates][topk ups], acts = [topk].
__kernel void hm_act_routed(__global float *acts, __global const float *gu,
                            uint ff, uint topk) {
    uint i = get_group_id(0);
    if (i >= topk) return;
    uint lid = get_local_id(0);
    for (uint j = lid; j < ff; j += HM_WG) {
        float g = gu[(ulong)i * ff + j];
        float u = gu[(ulong)(topk + i) * ff + j];
        acts[(ulong)i * ff + j] = round_bf16_f32(silu_f(g) * u);
    }
}

// Shared expert gate: out[0] = sigmoid(dot(x, gil)), gil pre-rounded to bf16.
__kernel void hm_dot_gate(__global float *out, __global const float *x,
                          __global const float *gil, uint n) {
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    float acc = 0.0f;
    for (uint i = lid; i < n; i += HM_WG) acc += x[i] * gil[i];
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) out[0] = sigmoid_f(total);
}

// y[j] = bf16(g_gate*shared_down[j] + sum_i w[i]*routed_down[i][j])
__kernel void hm_moe_combine(__global float *y, __global const float *downs,
                             __global const float *weights, __global const float *ggate,
                             uint n, uint topk) {
    uint j = get_global_id(0);
    if (j >= n) return;
    float v = downs[(ulong)topk * n + j] * ggate[0];
    for (uint i = 0; i < topk; i++)
        v += weights[i] * downs[(ulong)i * n + j];
    y[j] = round_bf16_f32(v);
}

// ---------------------------------------------------------------- PLE
// Grouped RMSNorm of the PLE key projection and of the residual r, bf16-rounded.
__kernel void hm_ple_prep(__global float *key_n, __global float *query_n,
                          __global const float *key, __global const float *r,
                          __global const float *norm_key, __global const float *norm_query,
                          uint n, uint hc, float eps) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    __local double b1[HM_WG];
    __local double b2[HM_WG];
    double s1 = 0.0, s2 = 0.0;
    for (uint d = lid; d < n; d += HM_WG) {
        double vk = (double)key[(ulong)c * n + d];
        double vq = (double)r[(ulong)c * n + d];
        s1 += vk * vk;
        s2 += vq * vq;
    }
    b1[lid] = s1;
    b2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) {
            b1[lid] += b1[lid + s];
            b2[lid] += b2[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv1 = (float)(1.0 / sqrt(b1[0] / (double)n + (double)eps));
    float inv2 = (float)(1.0 / sqrt(b2[0] / (double)n + (double)eps));
    for (uint d = lid; d < n; d += HM_WG) {
        key_n[(ulong)c * n + d] =
            round_bf16_f32(key[(ulong)c * n + d] * inv1 * norm_key[(ulong)c * n + d]);
        query_n[(ulong)c * n + d] =
            round_bf16_f32(r[(ulong)c * n + d] * inv2 * norm_query[(ulong)c * n + d]);
    }
}

// Per-stream gate-value: raw = dot(key_n, query_n) / sqrt(n); gated = bf16(value_r * gate).
__kernel void hm_ple_gate(__global float *gated, __global const float *key_n,
                          __global const float *query_n, __global const float *value,
                          uint n, uint hc, float inv_sqrt) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    __local float gate_s[1];
    float acc = 0.0f;
    for (uint d = lid; d < n; d += HM_WG)
        acc += key_n[(ulong)c * n + d] * query_n[(ulong)c * n + d];
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) {
        float raw = total * inv_sqrt;
        float sign = raw >= 0.0f ? 1.0f : -1.0f;
        float g = sign * sqrt(fmax(fabs(raw), 1e-6f));
        gate_s[0] = sigmoid_f(g);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float gate = gate_s[0];
    for (uint d = lid; d < n; d += HM_WG) {
        float vr = round_bf16_f32(value[d]);
        gated[(ulong)c * n + d] = round_bf16_f32(vr * gate);
    }
}

// Grouped RMSNorm of the gated values with norm_conv, bf16-rounded.
__kernel void hm_ple_norm(__global float *normalized, __global const float *gated,
                          __global const float *norm_conv, uint n, uint hc, float eps) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    __local double b[HM_WG];
    double s = 0.0;
    for (uint d = lid; d < n; d += HM_WG) {
        double v = (double)gated[(ulong)c * n + d];
        s += v * v;
    }
    b[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = HM_WG / 2; st > 0; st >>= 1) {
        if (lid < st) b[lid] += b[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(b[0] / (double)n + (double)eps));
    for (uint d = lid; d < n; d += HM_WG)
        normalized[(ulong)c * n + d] =
            round_bf16_f32(gated[(ulong)c * n + d] * inv * norm_conv[(ulong)c * n + d]);
}

// Dilated conv over the ring (3 taps) + SiLU + gated residual into r; ring <- normalized.
__kernel void hm_ple_commit(__global float *r, __global float *ring,
                            __global const float *gated, __global const float *normalized,
                            __global const float *conv_w, uint head, uint state_len,
                            uint hc_dim, uint kconv, uint dilation) {
    uint i = get_global_id(0);
    if (i >= hc_dim) return;
    uint r0 = head;
    uint r1 = (head + dilation) % state_len;
    uint r2 = (head + 2u * dilation) % state_len;
    float w0 = conv_w[(ulong)i * kconv];
    float w1 = conv_w[(ulong)i * kconv + 1];
    float w2 = conv_w[(ulong)i * kconv + 2];
    float w3 = conv_w[(ulong)i * kconv + 3];
    float conv_val = ring[(ulong)r0 * hc_dim + i] * w0
                   + ring[(ulong)r1 * hc_dim + i] * w1
                   + ring[(ulong)r2 * hc_dim + i] * w2
                   + normalized[i] * w3;
    float elem = round_bf16_f32(gated[i] + silu_f(conv_val));
    r[i] = round_bf16_f32(r[i] + elem);
    ring[(ulong)head * hc_dim + i] = normalized[i];
}



// Multi-token PLE stages for a prefill chunk: grid = (stream, token), every
// work-group runs the per-token kernel's arithmetic on token slot b's rows.
__kernel void hm_ple_prep_mt(__global float *key_n, __global float *query_n,
                             __global const float *key, __global const float *r,
                             __global const float *norm_key, __global const float *norm_query,
                             uint n, uint hc, float eps, uint stride) {
    uint c = get_group_id(0);
    uint b = get_group_id(1);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    ulong base = (ulong)b * stride + (ulong)c * n;
    __local double b1[HM_WG];
    __local double b2[HM_WG];
    double s1 = 0.0, s2 = 0.0;
    for (uint d = lid; d < n; d += HM_WG) {
        double vk = (double)key[base + d];
        double vq = (double)r[base + d];
        s1 += vk * vk;
        s2 += vq * vq;
    }
    b1[lid] = s1;
    b2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) {
            b1[lid] += b1[lid + s];
            b2[lid] += b2[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv1 = (float)(1.0 / sqrt(b1[0] / (double)n + (double)eps));
    float inv2 = (float)(1.0 / sqrt(b2[0] / (double)n + (double)eps));
    ulong nb = (ulong)b * stride + (ulong)c * n;
    for (uint d = lid; d < n; d += HM_WG) {
        key_n[nb + d] = round_bf16_f32(key[base + d] * inv1 * norm_key[(ulong)c * n + d]);
        query_n[nb + d] = round_bf16_f32(r[base + d] * inv2 * norm_query[(ulong)c * n + d]);
    }
}

__kernel void hm_ple_gate_mt(__global float *gated, __global const float *key_n,
                             __global const float *query_n, __global const float *value,
                             uint n, uint hc, float inv_sqrt, uint stride) {
    uint c = get_group_id(0);
    uint b = get_group_id(1);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    ulong kb = (ulong)b * stride + (ulong)c * n;
    ulong vb = (ulong)b * stride;
    __local float buf[HM_WG];
    __local float gate_s[1];
    float acc = 0.0f;
    for (uint d = lid; d < n; d += HM_WG)
        acc += key_n[kb + d] * query_n[kb + d];
    float total = wg_reduce(buf, lid, acc);
    if (lid == 0) {
        float raw = total * inv_sqrt;
        float sign = raw >= 0.0f ? 1.0f : -1.0f;
        float g = sign * sqrt(fmax(fabs(raw), 1e-6f));
        gate_s[0] = sigmoid_f(g);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float gate = gate_s[0];
    for (uint d = lid; d < n; d += HM_WG) {
        float vr = round_bf16_f32(value[vb + d]);
        gated[kb + d] = round_bf16_f32(vr * gate);
    }
}

__kernel void hm_ple_norm_mt(__global float *normalized, __global const float *gated,
                             __global const float *norm_conv, uint n, uint hc, float eps,
                             uint stride) {
    uint c = get_group_id(0);
    uint b = get_group_id(1);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    ulong base = (ulong)b * stride + (ulong)c * n;
    __local double bb[HM_WG];
    double s = 0.0;
    for (uint d = lid; d < n; d += HM_WG) {
        double v = (double)gated[base + d];
        s += v * v;
    }
    bb[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = HM_WG / 2; st > 0; st >>= 1) {
        if (lid < st) bb[lid] += bb[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(bb[0] / (double)n + (double)eps));
    for (uint d = lid; d < n; d += HM_WG)
        normalized[base + d] =
            round_bf16_f32(gated[base + d] * inv * norm_conv[(ulong)c * n + d]);
}

// Dilated conv + SiLU + gated residual into r for every token of the chunk
// (grid = (hc_dim, token)). A tap at chunk-relative offset o reads that
// token's `normalized` slot when o >= 0 and otherwise the ring slot the
// per-token kernel would read (the ring is only rewritten after this launch,
// by hm_ple_ring_write).
__kernel void hm_ple_commit_mt(__global float *r, __global const float *ring,
                               __global const float *gated, __global const float *normalized,
                               __global const float *conv_w, uint head0, uint state_len,
                               uint hc_dim, uint kconv, uint dilation, uint m, uint stride) {
    uint i = get_global_id(0);
    uint b = get_group_id(1);
    if (i >= hc_dim || b >= m) return;
    uint head = (head0 + b) % state_len;
    uint r1 = (head + dilation) % state_len;
    uint r2 = (head + 2u * dilation) % state_len;
    float w0 = conv_w[(ulong)i * kconv];
    float w1 = conv_w[(ulong)i * kconv + 1];
    float w2 = conv_w[(ulong)i * kconv + 2];
    float w3 = conv_w[(ulong)i * kconv + 3];
    int o0 = (int)b - (int)state_len;
    int o1 = o0 + (int)dilation;
    int o2 = o0 + 2 * (int)dilation;
    float v0 = (o0 >= 0) ? normalized[(ulong)o0 * stride + i] : ring[(ulong)head * hc_dim + i];
    float v1 = (o1 >= 0) ? normalized[(ulong)o1 * stride + i] : ring[(ulong)r1 * hc_dim + i];
    float v2 = (o2 >= 0) ? normalized[(ulong)o2 * stride + i] : ring[(ulong)r2 * hc_dim + i];
    ulong base = (ulong)b * stride;
    float conv_val = v0 * w0 + v1 * w1 + v2 * w2 + normalized[base + i] * w3;
    float elem = round_bf16_f32(gated[base + i] + silu_f(conv_val));
    r[base + i] = round_bf16_f32(r[base + i] + elem);
}

// Ring <- normalized for the last state_len tokens of the chunk (the only
// ones a later token's conv can still read).
__kernel void hm_ple_ring_write(__global float *ring, __global const float *normalized,
                                uint head0, uint state_len, uint hc_dim, uint m, uint stride) {
    uint i = get_global_id(0);
    if (i >= hc_dim) return;
    uint first = (m > state_len) ? (m - state_len) : 0u;
    for (uint b = first; b < m; b++) {
        uint head = (head0 + b) % state_len;
        ring[(ulong)head * hc_dim + i] = normalized[(ulong)b * stride + i];
    }
}

// ---------------------------------------------------------------- QSA / indexer
// Per-head weighted RMSNorm (f64 sum of squares) followed by NEOX partial RoPE
// on the first n_rot dims. `src_stride` lets the Q projection read the first
// half of each [q | gate] 2*hd block while writing the normed copy densely.
__kernel void hm_qsa_norm_rope(__global float *dst, __global const float *src,
                               __global const float *gamma,
                               __global const double *inv_freq,
                               uint heads, uint dim, uint src_stride,
                               uint n_rot, uint pos, float eps) {
    uint h = get_group_id(0);
    if (h >= heads) return;
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __local float rowbuf[256];
    __global const float *row = src + (ulong)h * src_stride;
    __global float *out = dst + (ulong)h * dim;
    double ss = 0.0;
    for (uint d = lid; d < dim; d += HM_WG) {
        double v = (double)row[d];
        ss += v * v;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)dim + (double)eps));
    for (uint d = lid; d < dim; d += HM_WG)
        rowbuf[d] = row[d] * inv * gamma[d];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint hrot = n_rot >> 1;
    for (uint i = lid; i < hrot; i += HM_WG) {
        double ang = (double)pos * inv_freq[i];
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        float a = rowbuf[i];
        float b = rowbuf[i + hrot];
        out[i] = a * c - b * s;
        out[i + hrot] = a * s + b * c;
    }
    for (uint d = n_rot + lid; d < dim; d += HM_WG)
        out[d] = rowbuf[d];
}

// Pool one completed indexer block: mean of rblock raw keys -> weighted RMSNorm
// -> NEOX RoPE at block_pos, stored into pooled[block].
__kernel void hm_qsa_pool_block(__global ushort *pooled, __global const ushort *raw_cache,
                                __global const float *gamma, __global const double *inv_freq,
                                uint block, uint block_pos, uint rblock,
                                uint dim, uint n_rot, float eps) {
    uint lid = get_local_id(0);
    __local float row[256];
    __local double lb[HM_WG];
    __global const ushort *base = raw_cache + (ulong)block * rblock * dim;
    double ss = 0.0;
    for (uint d = lid; d < dim; d += HM_WG) {
        float m = 0.0f;
        for (uint i = 0; i < rblock; i++) m += bf16_to_f32(base[i * dim + d]);
        m /= (float)rblock;
        row[d] = m;
        double v = (double)m;
        ss += v * v;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)dim + (double)eps));
    for (uint d = lid; d < dim; d += HM_WG)
        row[d] = row[d] * inv * gamma[d];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint hrot = n_rot >> 1;
    for (uint i = lid; i < hrot; i += HM_WG) {
        double ang = (double)block_pos * inv_freq[i];
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        float a = row[i];
        float b = row[i + hrot];
        row[i] = a * c - b * s;
        row[i + hrot] = a * s + b * c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global ushort *out = pooled + (ulong)block * dim;
    for (uint d = lid; d < dim; d += HM_WG) out[d] = (ushort)(as_uint(round_bf16_f32(row[d])) >> 16);
}

// Indexer block score: sum over indexer heads of max(dot(q_head, key), 0).
// Workgroup b in [0, n_bid] scores pooled[b] (or the dead key at b == n_bid).
__kernel void hm_qsa_idx_score(__global float *scores,
                               __global const float *q_idx,
                               __global const ushort *pooled,
                               __global const float *dead,
                               uint idim, uint ikh, uint n_bid) {
    uint b = get_group_id(0);
    if (b > n_bid) return;
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    uint is_pooled = b < n_bid;
    __global const ushort *key = pooled + (ulong)b * idim;
    __global const float *dkey = dead;
    float total = 0.0f;
    for (uint h = 0; h < ikh; h++) {
        __global const float *qr = q_idx + (ulong)h * idim;
        float acc = 0.0f;
        for (uint d = lid; d < idim; d += HM_WG)
            acc += qr[d] * (is_pooled ? bf16_to_f32(key[d]) : dkey[d]);
        float dsum = wg_reduce(buf, lid, acc);
        if (dsum > 0.0f) total += dsum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) scores[b] = total;
}

// Attention over selected KV cells for every query head (GQA q / (nh/nkv)):
// qn carries normed+roped queries, q_full supplies the per-head output gate.
// use_ids == 0: cells are contiguous 0..n_sel-1; use_ids == 1: gather ids[t].
__kernel void hm_qsa_attn(__global float *attn, __global float *logits_buf,
                          __global const float *qn, __global const float *q_full,
                          __global const float *k_cache, __global const float *v_cache,
                          __global const uint *ids, uint use_ids,
                          uint n_kv, uint n_sel, uint nkv, uint hd, uint group,
                          uint lstride, float scale) {
    uint h = get_group_id(0);
    uint lid = get_local_id(0);
    uint kv = h / group;
    __global const float *qh = qn + (ulong)h * hd;
    ulong ctx_stride = (ulong)nkv * hd;
    __global const float *kbase = k_cache + (ulong)kv * hd;
    __global const float *vbase = v_cache + (ulong)kv * hd;
    __global float *lg = logits_buf + (ulong)h * lstride;
    __local float buf[HM_WG];
    float mx = -3.402823466e+38f;
    for (uint t = lid; t < n_sel; t += HM_WG) {
        uint id = use_ids ? ids[t] : t;
        __global const float *kr = kbase + (ulong)id * ctx_stride;
        float s = 0.0f;
        for (uint d = 0; d < hd; d++) s += qh[d] * kr[d];
        s *= scale;
        lg[t] = s;
        if (s > mx) mx = s;
    }
    buf[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s && buf[lid + s] > buf[lid]) buf[lid] = buf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = buf[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float part = 0.0f;
    for (uint t = lid; t < n_sel; t += HM_WG) {
        float e = exp(lg[t] - mxv);
        lg[t] = e;
        part += e;
    }
    float total = wg_reduce(buf, lid, part);
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float inv = 1.0f / total;
    __global float *out = attn + (ulong)h * hd;
    __global const float *gate = q_full + (ulong)h * 2 * hd + hd;
    for (uint d = lid; d < hd; d += HM_WG) {
        float acc = 0.0f;
        for (uint t = 0; t < n_sel; t++) {
            uint id = use_ids ? ids[t] : t;
            __global const float *vr = vbase + (ulong)id * ctx_stride;
            acc += (lg[t] * inv) * vr[d];
        }
        out[d] = round_bf16_f32(acc * sigmoid_f(gate[d]));
    }
}

// ================================================================ GEMV v2
// Coalesced vector loads + activation tile cached in local memory.
// Mapping: one warp (32 lanes) computes one output row; a 256-thread
// workgroup processes up to HM_V2_RB row batches (8 rows each) while keeping
// the x tile resident in local memory across them. Row batches are strided by
// gridDim*8 so small-N launches keep enough workgroups for occupancy.
// Unaligned block formats (Q8_0, Q6_K) are staged per row into local memory
// with 16B-coalesced loads first. Units per lane:
//   BF16: E=8 (16B)   Q8_0: E=32 (34B block)   Q4_K/Q5_K: E=64 (1/4 block)
//   Q6_K: E=64 (quarter of a block)             IQ4_XS: E=32 (1/8 block)
// Signature: y[N] = W[N,K] * x[K]; `flags` bit0 rounds the output to bf16.

#define HM_V2_TEAM 32
#define HM_V2_WG 256
#define HM_V2_TILE 2048
#define HM_V2_TEAMS (HM_V2_WG / HM_V2_TEAM)
#define HM_V2_RB 4
#define HM_V2_STAGE 2176

static inline float load_u16_l(__local const uchar *p) {
    return 0.0f + ((uint)p[0] | ((uint)p[1] << 8));
}

// Warp reduction. The compiler may pick SIMD16 or SIMD8x4 subgroups for a
// kernel, so sub_group_reduce_add alone is not a full-warp sum: the per-subgroup
// leader sums are combined through local memory (warp-private scratch). Both
// barriers are unconditional so every work-item reaches them in lock-step.
static inline float hm_warp_sum(__local float *red, uint lane, uint team, float acc) {
    float v = sub_group_reduce_add(acc);
    uint sgs = get_sub_group_size();
    __local float *r = red + team * HM_V2_TEAM;
    r[lane] = (get_sub_group_local_id() == 0u) ? v : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = 0.0f;
    for (uint k = 0; k < HM_V2_TEAM; k += sgs) t += r[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

static inline void hm_v2_reduce(__local float *red, uint lane, uint team,
                                __global float *y, uint row, uint N, float acc, uint flags) {
    float v = hm_warp_sum(red, lane, team, acc);
    if (lane == 0 && row < N) {
        if (flags & 1u) v = round_bf16_f32(v);
        y[row] = v;
    }
}

// ------------------------------------------------ QSA attention (block parallel)
// 256-thread workgroup per query head. Phase 1 gives one warp per key cell and
// coalesces the head-dimension dot over lanes (the old 64-thread kernel looped
// d serially inside each thread with uncoalesced key rows); phases 2-3 do the
// softmax reduction over all 256 threads; phase 4 computes the weighted V sum
// with all 256 threads covering d contiguously (coalesced V rows).
#define HM_QSA_ATTN_WG 256

__kernel void hm_qsa_attn_v2(__global float *attn, __global float *logits_buf,
                             __global const float *qn, __global const float *q_full,
                             __global const float *k_cache, __global const float *v_cache,
                             __global const uint *ids, uint use_ids,
                             uint n_kv, uint n_sel, uint nkv, uint hd, uint group,
                             uint lstride, float scale) {
    uint h = get_group_id(0);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint kv = h / group;
    __global const float *qh = qn + (ulong)h * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global float *lg = logits_buf + (ulong)h * (ulong)lstride;
    __local float lb[HM_QSA_ATTN_WG];

    // Phase 1: score every selected key; one warp per key, coalesced over d.
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float acc = 0.0f;
        if (t < n_sel) {
            uint id = use_ids ? ids[t] : t;
            __global const float *kr = kbase + (ulong)id * ctx_stride;
            if ((hd & 127u) == 0u) {
                for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                    float4 qv = *(__global const float4 *)(qh + d0);
                    float4 kvv = *(__global const float4 *)(kr + d0);
                    acc += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                }
            } else {
                for (uint d = lane; d < hd; d += 32u) acc += qh[d] * kr[d];
            }
        }
        // hm_warp_sum contains workgroup barriers: every warp enters every iter.
        float s = hm_warp_sum(lb, lane, warp, acc);
        if (lane == 0u && t < n_sel) lg[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // Phase 2: max over logits.
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lg[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    // Every work-item must read the max before work-item 0 reuses lb[0]
    // for its phase-3 partial (a slow reader would take that sum as the max).
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 3: exp + sum.
    float part = 0.0f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
        float e = exp(lg[t] - mxv);
        lg[t] = e;
        part += e;
    }
    lb[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / lb[0];
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // Phase 4: gated weighted sum of V rows (d contiguous across threads).
    __global float *out = attn + (ulong)h * (ulong)hd;
    __global const float *gate = q_full + (ulong)h * 2u * (ulong)hd + hd;
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        float acc = 0.0f;
        for (uint t = 0; t < n_sel; t++) {
            uint id = use_ids ? ids[t] : t;
            __global const float *vr = vbase + (ulong)id * ctx_stride;
            acc += (lg[t] * inv) * vr[d];
        }
        out[d] = round_bf16_f32(acc * sigmoid_f(gate[d]));
    }
}

// Batched all-cells QSA attention for prefill chunks: one 256-thread workgroup
// per (head, token) with grid = [nh, m]. Online block softmax over 256-key
// blocks keeps the score buffer in local memory (no per-token global logits
// buffer), so all tokens of the chunk run in parallel and the per-token
// launches disappear.
__kernel void hm_qsa_attn_v2_mt(__global float *attn, __global const float *qn,
                                __global const float *q_full,
                                __global const float *k_cache, __global const float *v_cache,
                                uint pos0, uint nkv, uint hd, uint group,
                                float scale, uint stride) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint kv = h / group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __local float sc[256];
    __local float red[HM_QSA_ATTN_WG];
    // Per-warp f32 V accumulators for the vectorised path (8 warps x 256 dims).
    __local float ovred[(HM_QSA_ATTN_WG / 32) * 256];
    // Fast path (hd = 128/256): q is loaded once into registers instead of once
    // per key, V rows are streamed as float4 with one accumulator set per warp
    // over a key slice (old path: 256-key serial FMA chain per dim). The warp
    // partials are combined through local memory once after all key blocks.
    int fast = ((hd & 127u) == 0u) && (hd <= 256u);
    float4 qv0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    if (fast) {
        qv0 = *(__global const float4 *)(qh + (lane << 2));
        if (hd > 128u) qv1 = *(__global const float4 *)(qh + (lane << 2) + 128u);
    }
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    float o_run = 0.0f;
    float4 va0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 va1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint base = 0; base < n_kv; base += 256u) {
        uint nb = min(256u, n_kv - base);
        uint niter = (nb + nwarps - 1u) / nwarps;
        for (uint it = 0; it < niter; it++) {
            uint t = it * nwarps + warp;
            float a = 0.0f;
            if (t < nb) {
                __global const float *kr = kbase + (ulong)(base + t) * ctx_stride;
                if (fast) {
                    float4 kvv = *(__global const float4 *)(kr + (lane << 2));
                    a += qv0.x * kvv.x + qv0.y * kvv.y + qv0.z * kvv.z + qv0.w * kvv.w;
                    if (hd > 128u) {
                        kvv = *(__global const float4 *)(kr + (lane << 2) + 128u);
                        a += qv1.x * kvv.x + qv1.y * kvv.y + qv1.z * kvv.z + qv1.w * kvv.w;
                    }
                } else if ((hd & 127u) == 0u) {
                    for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                        float4 qv = *(__global const float4 *)(qh + d0);
                        float4 kvv = *(__global const float4 *)(kr + d0);
                        a += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                    }
                } else {
                    for (uint d = lane; d < hd; d += 32u) a += qh[d] * kr[d];
                }
            }
            float s = hm_warp_sum(red, lane, warp, a);
            if (lane == 0u && t < nb) sc[t] = s * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float vmax = -3.402823466e+38f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) vmax = max(vmax, sc[t]);
        red[tid] = vmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] = max(red[tid], red[tid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float nm = max(m_run, red[0]);
        float rescale = (m_run > -1e30f) ? exp(m_run - nm) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        float psum = 0.0f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) {
            float e = exp(sc[t] - nm);
            sc[t] = e;
            psum += e;
        }
        red[tid] = psum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        l_run = l_run * rescale + red[0];
        m_run = nm;
        if (fast) {
            va0.x *= rescale; va0.y *= rescale; va0.z *= rescale; va0.w *= rescale;
            va1.x *= rescale; va1.y *= rescale; va1.z *= rescale; va1.w *= rescale;
            for (uint t = warp; t < nb; t += nwarps) {
                float w = sc[t];
                __global const float *vr = vbase + (ulong)(base + t) * ctx_stride;
                float4 v0 = *(__global const float4 *)(vr + (lane << 2));
                va0.x += w * v0.x; va0.y += w * v0.y; va0.z += w * v0.z; va0.w += w * v0.w;
                if (hd > 128u) {
                    float4 v1 = *(__global const float4 *)(vr + (lane << 2) + 128u);
                    va1.x += w * v1.x; va1.y += w * v1.y; va1.z += w * v1.z; va1.w += w * v1.w;
                }
            }
        } else {
            o_run *= rescale;
            if (tid < hd) {
                for (uint t = 0; t < nb; t++) {
                    __global const float *vr = vbase + (ulong)(base + t) * ctx_stride;
                    o_run += sc[t] * vr[tid];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (fast) {
        uint d0 = lane << 2;
        *(__local float4 *)(ovred + warp * 256u + d0) = va0;
        if (hd > 128u) *(__local float4 *)(ovred + warp * 256u + d0 + 128u) = va1;
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc = 0.0f;
            for (uint w = 0; w < nwarps; w++) acc += ovred[w * 256u + d];
            attn_b[(ulong)h * (ulong)hd + d] = round_bf16_f32((acc / l_run) * sigmoid_f(gate[d]));
        }
    } else if (tid < hd) {
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        attn_b[(ulong)h * (ulong)hd + tid] = round_bf16_f32((o_run / l_run) * sigmoid_f(gate[tid]));
    }
}

// Batched selected-cell QSA attention for chunks that reach past the indexer
// top-k width: one 256-thread workgroup per (head, token), grid = [nh, m].
// Same two-pass arithmetic as the per-token hm_qsa_attn_v2 with use_ids == 1
// (the score row lives in local memory), so every token's output is
// bit-identical to the per-token path. ids[b * id_stride + t] lists the
// attended cells of token b in ascending order, n_sel = min(n_kv, id_stride).
#define HM_QSA_MAXSEL 2176

__kernel void hm_qsa_attn_v2_sel_mt(__global float *attn, __global const uint *ids,
                                    __global const float *qn, __global const float *q_full,
                                    __global const float *k_cache, __global const float *v_cache,
                                    uint pos0, uint nkv, uint hd, uint group,
                                    uint id_stride, float scale, uint stride) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint kv = h / group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lb[HM_QSA_ATTN_WG];
    __local float lgl[HM_QSA_MAXSEL];

    // Phase 1: score every selected key; one warp per key, coalesced over d.
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float acc = 0.0f;
        if (t < n_sel) {
            uint id = idb[t];
            __global const float *kr = kbase + (ulong)id * ctx_stride;
            if ((hd & 127u) == 0u) {
                for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                    float4 qv = *(__global const float4 *)(qh + d0);
                    float4 kvv = *(__global const float4 *)(kr + d0);
                    acc += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                }
            } else {
                for (uint d = lane; d < hd; d += 32u) acc += qh[d] * kr[d];
            }
        }
        // hm_warp_sum contains workgroup barriers: every warp enters every iter.
        float s = hm_warp_sum(lb, lane, warp, acc);
        if (lane == 0u && t < n_sel) lgl[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2: max over logits.
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lgl[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    // Every work-item must read the max before work-item 0 reuses lb[0]
    // for its phase-3 partial (a slow reader would take that sum as the max).
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 3: exp + sum.
    float part = 0.0f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
        float e = exp(lgl[t] - mxv);
        lgl[t] = e;
        part += e;
    }
    lb[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: gated weighted sum of V rows (d contiguous across threads).
    __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        float acc = 0.0f;
        for (uint t = 0; t < n_sel; t++) {
            uint id = idb[t];
            __global const float *vr = vbase + (ulong)id * ctx_stride;
            acc += (lgl[t] * inv) * vr[d];
        }
        attn_b[(ulong)h * (ulong)hd + d] = round_bf16_f32(acc * sigmoid_f(gate[d]));
    }
}

// Split-cell decode attention (flash-decoding style): grid [nh, nsplits],
// 256 threads per work-group. A single work-group per head (hm_qsa_attn_v2)
// gives the GPU 16 work-groups and synchronises the whole group twice per
// scored cell, so on a cold KV cache the loads are serialised behind the
// barriers and the kernel runs ~10x slower than its bandwidth bound. Here the
// selected cells are split across `nsplits` work-groups; each scores its slice
// with one warp per cell (a 32-wide sub-group reduce, no work-group barrier),
// computes the slice softmax (max, sum) and the weighted V partial, and
// hm_qsa_attn_dec_merge combines the slices with an online softmax and applies
// the output gate. The arithmetic is the same as hm_qsa_attn_v2 up to the
// summation order of the merge (rounding only).
#define HM_QSA_DEC_MAXNS 288

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void hm_qsa_attn_dec(__global float *part, __global const uint *ids,
                              __global const float *qn, __global const float *k_cache,
                              __global const float *v_cache,
                              uint pos0, uint nkv, uint hd, uint group,
                              uint id_stride, uint nsplits, float scale, uint pstride,
                              uint use_ids) {
    uint h = get_group_id(0);
    uint sp = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint t0 = (uint)(((ulong)n_sel * (ulong)sp) / (ulong)nsplits);
    uint t1 = (uint)(((ulong)n_sel * (ulong)(sp + 1u)) / (ulong)nsplits);
    uint ns = t1 - t0;
    uint kv = h / group;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *qh = qn + (ulong)h * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global float *pp = part + (ulong)(h * nsplits + sp) * (ulong)pstride;
    __local float lgl[HM_QSA_DEC_MAXNS];
    __local float lb[256];
    if (ns == 0u) {
        if (tid == 0u) {
            pp[hd] = -3.402823466e+38f;
            pp[hd + 1u] = 0.0f;
        }
        return;
    }
    // Phase 1: one warp per cell, 32-wide sub-group reduce (no barriers).
    for (uint t = warp; t < ns; t += nwarps) {
        uint id = use_ids ? ids[t0 + t] : (t0 + t);
        __global const float *kr = kbase + (ulong)id * ctx_stride;
        float acc = 0.0f;
        if ((hd & 127u) == 0u) {
            for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                float4 qv = *(__global const float4 *)(qh + d0);
                float4 kvv = *(__global const float4 *)(kr + d0);
                acc += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
        } else {
            for (uint d = lane; d < hd; d += 32u) acc += qh[d] * kr[d];
        }
        float s = sub_group_reduce_add(acc);
        if (lane == 0u) lgl[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2: max over the slice.
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < ns; t += 256u) mx = max(mx, lgl[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 3: exp + sum.
    float prt = 0.0f;
    for (uint t = tid; t < ns; t += 256u) {
        float e = exp(lgl[t] - mxv);
        lgl[t] = e;
        prt += e;
    }
    lb[tid] = prt;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) {
        pp[hd] = mxv;
        pp[hd + 1u] = lb[0];
    }

    // Phase 4: weighted V sum over the slice (d contiguous across threads).
    for (uint d = tid; d < hd; d += 256u) {
        float acc = 0.0f;
        for (uint t = 0; t < ns; t++) {
            uint id = use_ids ? ids[t0 + t] : (t0 + t);
            acc += lgl[t] * vbase[(ulong)id * ctx_stride + d];
        }
        pp[d] = acc;
    }
}

// Grouped split-cell decode attention: one work-group per (kv head, cell
// split) handles all 8 query heads of that kv head, so each K row is read
// once for 8 heads in phase 1 and each V row once in phase 4 (the per-head
// kernel reads both 8x). Softmax uses the same 256-leaf reduction tree as
// hm_qsa_attn_dec so the partials are bitwise identical to the per-head
// kernel. Partial layout matches hm_qsa_attn_dec: [head][split][hd+4].
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void hm_qsa_attn_dec_grp8(__global float *part, __global const uint *ids,
                                   __global const float *qn, __global const float *k_cache,
                                   __global const float *v_cache,
                                   uint pos0, uint nkv, uint hd, uint group,
                                   uint id_stride, uint nsplits, float scale, uint pstride,
                                   uint use_ids) {
    uint kv = get_group_id(0);
    uint sp = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint t0 = (uint)(((ulong)n_sel * (ulong)sp) / (ulong)nsplits);
    uint t1 = (uint)(((ulong)n_sel * (ulong)(sp + 1u)) / (ulong)nsplits);
    uint ns = t1 - t0;
    uint h0 = kv * group;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *qh = qn + (ulong)h0 * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __local float lgl[8][HM_QSA_DEC_MAXNS];
    __local float lred[8][32];
    __local float lmx[8];
    if (ns == 0u) {
        if (tid < 8u) {
            __global float *pp = part + (ulong)((h0 + tid) * nsplits + sp) * (ulong)pstride;
            pp[hd] = -3.402823466e+38f;
            pp[hd + 1u] = 0.0f;
        }
        return;
    }
    // Phase 1: one warp per cell; K row loaded once for all 8 heads.
    for (uint t = warp; t < ns; t += nwarps) {
        uint id = use_ids ? ids[t0 + t] : (t0 + t);
        __global const float *kr = kbase + (ulong)id * ctx_stride;
        float p[8];
        for (uint h = 0; h < 8u; h++) p[h] = 0.0f;
        for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
            float4 kvv = *(__global const float4 *)(kr + d0);
            for (uint h = 0; h < 8u; h++) {
                float4 qv = *(__global const float4 *)(qh + (ulong)h * (ulong)hd + d0);
                p[h] += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
            }
        }
        for (uint h = 0; h < 8u; h++) {
            float sg = sub_group_reduce_add(p[h]);
            if (lane == 0u) lgl[h][t] = sg * scale;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Phase 2/3: one warp per head. Max: warp max. Sum: same 256-leaf tree
    // as hm_qsa_attn_dec (leaf t = sum_{k} exp(lgl[t+256k] - mx) accumulated in
    // k order; then s=128,64,32 inside the lane's 8 leaves, s=16..1 across
    // lanes).
    if (warp < 8u) {
        uint h = warp;
        float mx = -3.402823466e+38f;
        for (uint t = lane; t < ns; t += 32u) mx = max(mx, lgl[h][t]);
        lred[h][lane] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1) {
            if (lane < s) lred[h][lane] = max(lred[h][lane], lred[h][lane + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mxv = lred[h][0];
        if (lane == 0u) lmx[h] = mxv;
        barrier(CLK_LOCAL_MEM_FENCE);
        float e[8];
        float prt = 0.0f;
        for (uint j = 0; j < 8u; j++) {
            uint t = lane + 32u * j;
            float v = 0.0f;
            for (uint tt = t; tt < ns; tt += 256u) {
                float ex = exp(lgl[h][tt] - mxv);
                lgl[h][tt] = ex;
                v += ex;
            }
            e[j] = v;
            prt += v;
        }
        // Exactly the 256-thread tree: s=128 -> (0+4),(1+5),(2+6),(3+7);
        // s=64 -> ((0+4)+(2+6)), ((1+5)+(3+7)); s=32 -> their sum.
        float a = (e[0] + e[4]) + (e[2] + e[6]);
        float b = (e[1] + e[5]) + (e[3] + e[7]);
        barrier(CLK_LOCAL_MEM_FENCE);
        lred[h][lane] = a + b;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1) {
            if (lane < s) lred[h][lane] += lred[h][lane + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        (void)prt;
    } else {
        // Keep non-participating warps at the same barrier count (14).
        for (uint ib = 0; ib < 14u; ib++) barrier(CLK_LOCAL_MEM_FENCE);
    }
    // Phase 4: weighted V sums; each V row load serves all 8 heads.
    for (uint d = tid; d < hd; d += 256u) {
        float acc[8];
        for (uint h = 0; h < 8u; h++) acc[h] = 0.0f;
        for (uint t = 0; t < ns; t++) {
            uint id = use_ids ? ids[t0 + t] : (t0 + t);
            float v = vbase[(ulong)id * ctx_stride + d];
            for (uint h = 0; h < 8u; h++) acc[h] += lgl[h][t] * v;
        }
        for (uint h = 0; h < 8u; h++) {
            __global float *pp = part + (ulong)((h0 + h) * nsplits + sp) * (ulong)pstride;
            pp[d] = acc[h];
        }
    }
    if (tid < 8u) {
        __global float *pp = part + (ulong)((h0 + tid) * nsplits + sp) * (ulong)pstride;
        pp[hd] = lmx[tid];
        pp[hd + 1u] = lred[tid][0];
    }
}

__kernel void hm_qsa_attn_dec_merge(__global float *attn, __global const float *part,
                                    __global const float *q_full,
                                    uint hd, uint nsplits, uint pstride) {
    uint h = get_group_id(0);
    uint tid = get_local_id(0);
    float m = -3.402823466e+38f;
    for (uint sp = 0; sp < nsplits; sp++)
        m = max(m, part[(ulong)(h * nsplits + sp) * pstride + hd]);
    float l = 0.0f;
    for (uint sp = 0; sp < nsplits; sp++) {
        ulong base = (ulong)(h * nsplits + sp) * pstride;
        l += part[base + hd + 1u] * exp(part[base + hd] - m);
    }
    float inv = 1.0f / l;
    __global const float *gate = q_full + (ulong)h * 2u * (ulong)hd + hd;
    for (uint d = tid; d < hd; d += get_local_size(0)) {
        float acc = 0.0f;
        for (uint sp = 0; sp < nsplits; sp++) {
            ulong base = (ulong)(h * nsplits + sp) * pstride;
            acc += (exp(part[base + hd] - m) * inv) * part[base + d];
        }
        attn[(ulong)h * (ulong)hd + d] = round_bf16_f32(acc * sigmoid_f(gate[d]));
    }
}

// Grouped variant of hm_qsa_attn_v2_sel_mt: one 256-thread work-group per
// (token, kv head, block of HM_QSA_HG consecutive query heads). The query
// heads of a kv head attend the same selected cells, so the K row of a cell is
// read once for HM_QSA_HG heads in phase 1 and its V row once in phase 4
// instead of once per query head (the ungrouped kernel is bound by that
// traffic: ~1 KB of K and V per cell per head). Every head's arithmetic is the
// ungrouped kernel's, operation for operation, so the outputs are
// bit-identical; only the per-cell subgroup reduction publishes all heads'
// leader partials between one pair of barriers.
#define HM_QSA_HG 4

__kernel void hm_qsa_attn_v2_sel_grp(__global float *attn, __global const uint *ids,
                                      __global const float *qn, __global const float *q_full,
                                      __global const float *k_cache, __global const float *v_cache,
                                      uint pos0, uint nkv, uint hd, uint group,
                                      uint id_stride, float scale, uint stride) {
    uint hb = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint kv = hb / (group / HM_QSA_HG);
    uint h0 = kv * group + (hb % (group / HM_QSA_HG)) * HM_QSA_HG;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h0 * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lb[HM_QSA_ATTN_WG];
    __local float lgl[HM_QSA_HG][HM_QSA_MAXSEL];
    __local float lps[HM_QSA_ATTN_WG / 32u][HM_QSA_HG][HM_V2_TEAM];

    // Phase 1: score every selected key for all heads; one warp per key,
    // coalesced over d (hd a multiple of 128).
    uint sgs = get_sub_group_size();
    uint sl = get_sub_group_local_id();
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float p[HM_QSA_HG];
        for (uint h = 0; h < HM_QSA_HG; h++) p[h] = 0.0f;
        if (t < n_sel) {
            uint id = idb[t];
            __global const float *kr = kbase + (ulong)id * ctx_stride;
            for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                float4 kvv = *(__global const float4 *)(kr + d0);
                for (uint h = 0; h < HM_QSA_HG; h++) {
                    float4 qv = *(__global const float4 *)(qh + (ulong)h * (ulong)hd + d0);
                    p[h] += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                }
            }
        }
        for (uint h = 0; h < HM_QSA_HG; h++) {
            float v = sub_group_reduce_add(p[h]);
            lps[warp][h][lane] = (sl == 0u) ? v : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < HM_QSA_HG && t < n_sel) {
            float tt = 0.0f;
            for (uint k = 0; k < HM_V2_TEAM; k += sgs) tt += lps[warp][lane][k];
            lgl[lane][t] = tt * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv[HM_QSA_HG];
    for (uint h = 0; h < HM_QSA_HG; h++) {
        barrier(CLK_LOCAL_MEM_FENCE);
        __local float *lg = lgl[h];

        // Phase 2: max over logits.
        float mx = -3.402823466e+38f;
        for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lg[t]);
        lb[tid] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mxv = lb[0];
        // Every work-item must read the max before work-item 0 reuses lb[0]
        // for its phase-3 partial (a slow reader would take that sum as the max).
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 3: exp + sum.
        float part = 0.0f;
        for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
            float e = exp(lg[t] - mxv);
            lg[t] = e;
            part += e;
        }
        lb[tid] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) lb[tid] += lb[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        inv[h] = 1.0f / lb[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: gated weighted sum of V rows (d contiguous across threads); one
    // V row read serves every head of the block.
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        float acc[HM_QSA_HG];
        for (uint h = 0; h < HM_QSA_HG; h++) acc[h] = 0.0f;
        for (uint t = 0; t < n_sel; t++) {
            uint id = idb[t];
            __global const float *vr = vbase + (ulong)id * ctx_stride;
            float v = vr[d];
            for (uint h = 0; h < HM_QSA_HG; h++) acc[h] += (lgl[h][t] * inv[h]) * v;
        }
        for (uint h = 0; h < HM_QSA_HG; h++) {
            __global const float *gate = qfull_b + (ulong)(h0 + h) * 2u * (ulong)hd + hd;
            attn_b[(ulong)(h0 + h) * (ulong)hd + d] = round_bf16_f32(acc[h] * sigmoid_f(gate[d]));
        }
    }
}


// All query heads of one kv head per work-group (grid = [nkv, m]): the K and
// V row of a selected cell is read exactly once per token and kv head, half
// of hm_qsa_attn_v2_sel_grp's traffic. Scores of 8 heads x 2051 cells do not
// fit the 64 KiB local memory, so the cells are covered in passes of
// HM_QSA_HALF with an online softmax merge across passes (one pass, and
// therefore bit-identical output, while n_sel <= HM_QSA_HALF).
#define HM_QSA_HG8 8
#define HM_QSA_HALF 1088
#define HM_QSA_PF 8

__kernel void hm_qsa_attn_v2_sel_grp8(__global float *attn, __global const uint *ids,
                                       __global const float *qn, __global const float *q_full,
                                       __global const float *k_cache, __global const float *v_cache,
                                       uint pos0, uint nkv, uint hd, uint group,
                                       uint id_stride, float scale, uint stride) {
    uint kv = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint h0 = kv * group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h0 * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lb[HM_QSA_ATTN_WG];
    __local float lgl[HM_QSA_HG8][HM_QSA_HALF];
    __local float lps[HM_QSA_ATTN_WG / 32u][HM_QSA_HG8][HM_V2_TEAM];

    // Running (max, sum, weighted sum) of the online softmax per head.
    float mm[HM_QSA_HG8], lm[HM_QSA_HG8], am[HM_QSA_HG8];
    for (uint h = 0; h < HM_QSA_HG8; h++) {
        mm[h] = -3.402823466e+38f;
        lm[h] = 0.0f;
        am[h] = 0.0f;
    }
    uint sgs = get_sub_group_size();
    uint sl = get_sub_group_local_id();
    uint npass = (n_sel + HM_QSA_HALF - 1u) / HM_QSA_HALF;
    for (uint pass = 0; pass < npass; pass++) {
        uint t0 = pass * HM_QSA_HALF;
        uint t1 = min(n_sel, t0 + HM_QSA_HALF);
        uint ns = t1 - t0;
        if (pass > 0u) barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 1: score the pass's cells for all heads; one warp per cell.
        uint niter = (ns + nwarps - 1u) / nwarps;
        for (uint it = 0; it < niter; it++) {
            uint t = t0 + it * nwarps + warp;
            float p[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) p[h] = 0.0f;
            if (t < t1) {
                uint id = idb[t];
                __global const float *kr = kbase + (ulong)id * ctx_stride;
                for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                    float4 kvv = *(__global const float4 *)(kr + d0);
                    for (uint h = 0; h < HM_QSA_HG8; h++) {
                        float4 qv = *(__global const float4 *)(qh + (ulong)h * (ulong)hd + d0);
                        p[h] += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                    }
                }
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                float v = sub_group_reduce_add(p[h]);
                lps[warp][h][lane] = (sl == 0u) ? v : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < HM_QSA_HG8 && t < t1) {
                float tt = 0.0f;
                for (uint k = 0; k < HM_V2_TEAM; k += sgs) tt += lps[warp][lane][k];
                lgl[lane][t - t0] = tt * scale;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float mh[HM_QSA_HG8], lh[HM_QSA_HG8], invh[HM_QSA_HG8];
        for (uint h = 0; h < HM_QSA_HG8; h++) {
            barrier(CLK_LOCAL_MEM_FENCE);
            __local float *lg = lgl[h];

            // Phase 2: max over the pass's logits.
            float mx = -3.402823466e+38f;
            for (uint t = tid; t < ns; t += HM_QSA_ATTN_WG) mx = max(mx, lg[t]);
            lb[tid] = mx;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
                if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float mxv = lb[0];
            // Every work-item must read the max before work-item 0 reuses lb[0]
            // for its phase-3 partial (a slow reader would take that sum as the max).
            barrier(CLK_LOCAL_MEM_FENCE);

            // Phase 3: exp + sum.
            float part = 0.0f;
            for (uint t = tid; t < ns; t += HM_QSA_ATTN_WG) {
                float e = exp(lg[t] - mxv);
                lg[t] = e;
                part += e;
            }
            lb[tid] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
                if (tid < s) lb[tid] += lb[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            mh[h] = mxv;
            lh[h] = lb[0];
            invh[h] = 1.0f / lb[0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 4: weighted sum of V rows over the pass (d contiguous across
        // threads; one V row read serves all heads), then the online merge.
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] = 0.0f;
            // Software-pipelined: the V values of HM_QSA_PF cells are in
            // flight before any of them is accumulated.
            for (uint t = 0; t < ns; t += HM_QSA_PF) {
                uint te = min(ns, t + HM_QSA_PF);
                float vv[HM_QSA_PF];
                for (uint c = 0; c < HM_QSA_PF; c++) {
                    if (t + c < te) {
                        uint id = idb[t0 + t + c];
                        vv[c] = vbase[(ulong)id * ctx_stride + d];
                    }
                }
                for (uint c = 0; c < HM_QSA_PF; c++) {
                    if (t + c >= te) break;
                    float v = vv[c];
                    for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] += (lgl[h][t + c] * invh[h]) * v;
                }
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                if (pass == 0u) {
                    mm[h] = mh[h];
                    lm[h] = lh[h];
                    am[h] = acc[h];
                } else {
                    float mn = max(mm[h], mh[h]);
                    float c0 = lm[h] * exp(mm[h] - mn);
                    float c1 = lh[h] * exp(mh[h] - mn);
                    am[h] = (c0 * am[h] + c1 * acc[h]) / (c0 + c1);
                    mm[h] = mn;
                    lm[h] = c0 + c1;
                }
            }
        }
    }
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        for (uint h = 0; h < HM_QSA_HG8; h++) {
            __global const float *gate = qfull_b + (ulong)(h0 + h) * 2u * (ulong)hd + hd;
            attn_b[(ulong)(h0 + h) * (ulong)hd + d] = round_bf16_f32(am[h] * sigmoid_f(gate[d]));
        }
    }
}


// Barrier-sparse variant of hm_qsa_attn_v2_sel_grp8 (same cell passes and
// online merge). The work-group is bound by its barriers - 256 work-items
// sync twice per scored cell and ~20 times per head reduction - so phase 1
// gives one cell to one sub-group (its reduce is sub-group-local, no
// work-group barrier until the phase ends) and phases 2-3 reduce all 8 heads
// at once with a 32-work-item team per head. The maxima are the per-head
// kernel's; the score and sum reductions group the same terms in a different
// (sub-group sized) order, so results differ only by rounding.
__kernel void hm_qsa_attn_v2_sel_grp8b(__global float *attn, __global const uint *ids,
                                       __global const float *qn, __global const float *q_full,
                                       __global const float *k_cache, __global const float *v_cache,
                                       uint pos0, uint nkv, uint hd, uint group,
                                       uint id_stride, float scale, uint stride) {
    uint kv = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint h0 = kv * group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h0 * (ulong)hd;
    ulong ctx_stride = (ulong)nkv * (ulong)hd;
    __global const float *kbase = k_cache + (ulong)kv * (ulong)hd;
    __global const float *vbase = v_cache + (ulong)kv * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lgl[HM_QSA_HG8][HM_QSA_HALF];
    __local float lb2[HM_QSA_HG8][32];
    __local float lms[HM_QSA_HG8];
    __local float lls[HM_QSA_HG8];

    uint sgs = get_sub_group_size();
    uint sl = get_sub_group_local_id();
    uint team = get_sub_group_id();
    uint nteams = get_num_sub_groups();
    float mm[HM_QSA_HG8], lm[HM_QSA_HG8], am[HM_QSA_HG8];
    for (uint h = 0; h < HM_QSA_HG8; h++) {
        mm[h] = -3.402823466e+38f;
        lm[h] = 0.0f;
        am[h] = 0.0f;
    }
    uint npass = (n_sel + HM_QSA_HALF - 1u) / HM_QSA_HALF;
    for (uint pass = 0; pass < npass; pass++) {
        uint t0 = pass * HM_QSA_HALF;
        uint t1 = min(n_sel, t0 + HM_QSA_HALF);
        uint ns = t1 - t0;
        if (pass > 0u) barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 1: one sub-group per cell, coalesced over d within the
        // sub-group (hd a multiple of 4 * sgs).
        uint niter = (ns + nteams - 1u) / nteams;
        for (uint it = 0; it < niter; it++) {
            uint t = t0 + it * nteams + team;
            if (t >= t1) break;
            uint id = idb[t];
            __global const float *kr = kbase + (ulong)id * ctx_stride;
            float p[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) p[h] = 0.0f;
            for (uint d0 = sl << 2; d0 < hd; d0 += sgs << 2) {
                float4 kvv = *(__global const float4 *)(kr + d0);
                for (uint h = 0; h < HM_QSA_HG8; h++) {
                    float4 qv = *(__global const float4 *)(qh + (ulong)h * (ulong)hd + d0);
                    p[h] += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                }
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                float v = sub_group_reduce_add(p[h]);
                if (sl == 0u) lgl[h][t - t0] = v * scale;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phases 2-3: all heads at once, a 32-work-item team per head.
        uint hh = tid >> 5;
        uint jj = tid & 31u;
        float mx = -3.402823466e+38f;
        for (uint t = jj; t < ns; t += 32u) mx = max(mx, lgl[hh][t]);
        lb2[hh][jj] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (jj < s) lb2[hh][jj] = max(lb2[hh][jj], lb2[hh][jj + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mxv = lb2[hh][0];
        // Read the max everywhere before team slot 0 is reused for the sum.
        barrier(CLK_LOCAL_MEM_FENCE);
        float part = 0.0f;
        for (uint t = jj; t < ns; t += 32u) {
            float e = exp(lgl[hh][t] - mxv);
            lgl[hh][t] = e;
            part += e;
        }
        lb2[hh][jj] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (jj < s) lb2[hh][jj] += lb2[hh][jj + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mh = mxv;
        float lh = lb2[hh][0];
        // Phase 4 is per head again: every work-item needs every head's max
        // and sum.
        if (jj == 0u) {
            lms[hh] = mh;
            lls[hh] = lh;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float invh[HM_QSA_HG8];
        for (uint h = 0; h < HM_QSA_HG8; h++) invh[h] = 1.0f / lls[h];
        for (uint t = tid; t < ns; t += HM_QSA_ATTN_WG) {
            for (uint h = 0; h < HM_QSA_HG8; h++) lgl[h][t] *= invh[h];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 4: weighted sum of V rows over the pass (d contiguous across
        // work-items; one V row read serves all heads), then the online merge.
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] = 0.0f;
            // Software-pipelined: the V values of HM_QSA_PF cells are in
            // flight before any of them is accumulated.
            for (uint t = 0; t < ns; t += HM_QSA_PF) {
                uint te = min(ns, t + HM_QSA_PF);
                float vv[HM_QSA_PF];
                for (uint c = 0; c < HM_QSA_PF; c++) {
                    if (t + c < te) {
                        uint id = idb[t0 + t + c];
                        vv[c] = vbase[(ulong)id * ctx_stride + d];
                    }
                }
                for (uint c = 0; c < HM_QSA_PF; c++) {
                    if (t + c >= te) break;
                    float v = vv[c];
                    for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] += lgl[h][t + c] * v;
                }
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                if (pass == 0u) {
                    mm[h] = lms[h];
                    lm[h] = lls[h];
                    am[h] = acc[h];
                } else {
                    float mn = max(mm[h], lms[h]);
                    float c0 = lm[h] * exp(mm[h] - mn);
                    float c1 = lls[h] * exp(lms[h] - mn);
                    am[h] = (c0 * am[h] + c1 * acc[h]) / (c0 + c1);
                    mm[h] = mn;
                    lm[h] = c0 + c1;
                }
            }
        }
    }
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        for (uint h = 0; h < HM_QSA_HG8; h++) {
            __global const float *gate = qfull_b + (ulong)(h0 + h) * 2u * (ulong)hd + hd;
            attn_b[(ulong)(h0 + h) * (ulong)hd + d] = round_bf16_f32(am[h] * sigmoid_f(gate[d]));
        }
    }
}

// Pack f32 K/V cache rows [pos0, pos0 + m) into the bf16 copies used by the
// sparse attention kernel. grid = [m, nkv], 256 threads per (token, kv head).
__kernel void hm_qsa_kv16_pack(__global ushort *k16, __global ushort *v16,
                               __global const float *k_cache, __global const float *v_cache,
                               uint pos0, uint nkv, uint hd, uint m) {
    uint b = get_group_id(0);
    uint kv = get_group_id(1);
    if (b >= m) return;
    uint tid = get_local_id(0);
    ulong off = ((ulong)(pos0 + b) * nkv + kv) * hd;
    for (uint d = tid; d < hd; d += 256u) {
        k16[off + d] = (ushort)(as_uint(round_bf16_f32(k_cache[off + d])) >> 16);
        v16[off + d] = (ushort)(as_uint(round_bf16_f32(v_cache[off + d])) >> 16);
    }
}

// Batched indexer block scores for a prefill chunk: thread = (token b, a
// strip of HM_QSA_IS_BPT consecutive block slots), grid = [ceil(nb /
// (64 * HM_QSA_IS_BPT)), m]. Each block's per-lane partials and the 64-lane
// reduction tree of hm_qsa_idx_score are evaluated in-thread in the same
// operation order (same statement forms), so the scores are bit-identical.
// Slot j == n_bid(b) scores the dead key, as in the per-token kernel.
#define HM_QSA_IS_BPT 4

__kernel void hm_qsa_idx_score_mt(__global float *scores,
                                  __global const float *q_idx,
                                  __global const ushort *pooled,
                                  __global const float *dead,
                                  uint idim, uint ikh, uint pos0, uint rblock,
                                  uint score_stride, uint q_stride) {
    uint b = get_group_id(1);
    uint j0 = (get_group_id(0) * HM_WG + get_local_id(0)) * HM_QSA_IS_BPT;
    uint n_bid = (pos0 + b + 1u) / rblock;
    __global const float *qb = q_idx + (ulong)b * q_stride;
    __global float *out = scores + (ulong)b * score_stride;
    for (uint jj = 0; jj < HM_QSA_IS_BPT; jj++) {
        uint j = j0 + jj;
        if (j > n_bid) break;
        uint is_pooled = j < n_bid;
        __global const ushort *key = pooled + (ulong)j * idim;
        __global const float *dkey = dead;
        float total = 0.0f;
        for (uint h = 0; h < ikh; h++) {
            __global const float *qr = qb + (ulong)h * idim;
            float t[HM_WG / 2];
            #pragma unroll
            for (uint l4 = 0; l4 < 32u; l4 += 4u) {
                // lane l partial over dims (l, l + 64); lane l + 32 over (l + 32, l + 96).
                // 4 lanes per iteration share float4/ushort4 loads; arithmetic
                // order per lane is unchanged.
                float4 qa = *(__global const float4 *)(qr + l4);
                float4 qb4 = *(__global const float4 *)(qr + l4 + 32u);
                float4 qc = *(__global const float4 *)(qr + l4 + 64u);
                float4 qd = *(__global const float4 *)(qr + l4 + 96u);
                float4 ka, kb, kc, kd;
                if (is_pooled) {
                    ushort4 ha = *(__global const ushort4 *)(key + l4);
                    ushort4 hb = *(__global const ushort4 *)(key + l4 + 32u);
                    ushort4 hc = *(__global const ushort4 *)(key + l4 + 64u);
                    ushort4 hd = *(__global const ushort4 *)(key + l4 + 96u);
                    ka = (float4)(bf16_to_f32(ha.x), bf16_to_f32(ha.y), bf16_to_f32(ha.z), bf16_to_f32(ha.w));
                    kb = (float4)(bf16_to_f32(hb.x), bf16_to_f32(hb.y), bf16_to_f32(hb.z), bf16_to_f32(hb.w));
                    kc = (float4)(bf16_to_f32(hc.x), bf16_to_f32(hc.y), bf16_to_f32(hc.z), bf16_to_f32(hc.w));
                    kd = (float4)(bf16_to_f32(hd.x), bf16_to_f32(hd.y), bf16_to_f32(hd.z), bf16_to_f32(hd.w));
                } else {
                    ka = *(__global const float4 *)(dkey + l4);
                    kb = *(__global const float4 *)(dkey + l4 + 32u);
                    kc = *(__global const float4 *)(dkey + l4 + 64u);
                    kd = *(__global const float4 *)(dkey + l4 + 96u);
                }
                float pl, ph;
                pl = 0.0f; ph = 0.0f; pl += qa.x * ka.x; pl += qc.x * kc.x; ph += qb4.x * kb.x; ph += qd.x * kd.x; t[l4 + 0u] = pl + ph;
                pl = 0.0f; ph = 0.0f; pl += qa.y * ka.y; pl += qc.y * kc.y; ph += qb4.y * kb.y; ph += qd.y * kd.y; t[l4 + 1u] = pl + ph;
                pl = 0.0f; ph = 0.0f; pl += qa.z * ka.z; pl += qc.z * kc.z; ph += qb4.z * kb.z; ph += qd.z * kd.z; t[l4 + 2u] = pl + ph;
                pl = 0.0f; ph = 0.0f; pl += qa.w * ka.w; pl += qc.w * kc.w; ph += qb4.w * kb.w; ph += qd.w * kd.w; t[l4 + 3u] = pl + ph;
            }
            // Fixed-order reduction tree, fully unrolled so `t` stays in
            // registers instead of spilling to private memory.
            #pragma unroll
            for (uint l = 0; l < 16u; l++) t[l] = t[l] + t[l + 16u];
            #pragma unroll
            for (uint l = 0; l < 8u; l++) t[l] = t[l] + t[l + 8u];
            #pragma unroll
            for (uint l = 0; l < 4u; l++) t[l] = t[l] + t[l + 4u];
            #pragma unroll
            for (uint l = 0; l < 2u; l++) t[l] = t[l] + t[l + 2u];
            t[0] = t[0] + t[1];
            if (t[0] > 0.0f) total += t[0];
        }
        out[j] = total;
    }
}

static inline void hm_v2_load_x(__local float *xs, __global const float *x, uint k0, uint tile, uint lid) {
    uint n4 = tile >> 2;
    for (uint i = lid; i < n4; i += HM_V2_WG) {
        float4 v = *(__global const float4 *)(x + k0 + (i << 2));
        xs[(i << 2) + 0] = v.x;
        xs[(i << 2) + 1] = v.y;
        xs[(i << 2) + 2] = v.z;
        xs[(i << 2) + 3] = v.w;
    }
}

static inline float hm_s8(uint w, uint shift) {
    int v = (int)((w >> shift) & 0xffu);
    return (float)(v >= 128 ? v - 256 : v);
}

static inline float hm_dot_s8_16(uint4 qw, __local const float *xp) {
    float s = 0.0f;
    s += hm_s8(qw.x, 0) * xp[0] + hm_s8(qw.x, 8) * xp[1] + hm_s8(qw.x, 16) * xp[2] + hm_s8(qw.x, 24) * xp[3];
    s += hm_s8(qw.y, 0) * xp[4] + hm_s8(qw.y, 8) * xp[5] + hm_s8(qw.y, 16) * xp[6] + hm_s8(qw.y, 24) * xp[7];
    s += hm_s8(qw.z, 0) * xp[8] + hm_s8(qw.z, 8) * xp[9] + hm_s8(qw.z, 16) * xp[10] + hm_s8(qw.z, 24) * xp[11];
    s += hm_s8(qw.w, 0) * xp[12] + hm_s8(qw.w, 8) * xp[13] + hm_s8(qw.w, 16) * xp[14] + hm_s8(qw.w, 24) * xp[15];
    return s;
}

// Q8_0 block dot on a staged block in local memory. The 34-byte block stride
// means the int8 payload starts at a 2-byte (not 4/16-byte) aligned address,
// so vector loads are not allowed; scalar byte loads are used instead (the
// constant trip count is fully unrolled by the compiler).
static inline float hm_q8_block_dot(__local const uchar *p, __local const float *xp) {
    float d = fp16_to_f32((ushort)load_u16_l(p));
    __local const uchar *q = p + 2;
    float s = 0.0f;
    for (int i = 0; i < 32; i++) s += (float)((char)q[i]) * xp[i];
    return d * s;
}

static inline void hm_q4k_sm(uint j, __global const uchar *sc, uint *sv, uint *mv) {
    if (j < 4u) {
        *sv = (uint)(sc[j] & 63u);
        *mv = (uint)(sc[j + 4] & 63u);
    } else {
        *sv = (uint)(sc[j + 4] & 15u) | ((uint)(sc[j - 4] >> 6) << 4);
        *mv = (uint)(sc[j + 4] >> 4) | ((uint)(sc[j] >> 6) << 4);
    }
}

static inline float hm_q4k_lo4(uint w, __local const float *xp, float dl, float ml) {
    return (dl * (float)(w & 15u) - ml) * xp[0]
         + (dl * (float)((w >> 8) & 15u) - ml) * xp[1]
         + (dl * (float)((w >> 16) & 15u) - ml) * xp[2]
         + (dl * (float)((w >> 24) & 15u) - ml) * xp[3];
}
static inline float hm_q4k_hi4(uint w, __local const float *xp, float dl, float ml) {
    return (dl * (float)((w >> 4) & 15u) - ml) * xp[0]
         + (dl * (float)((w >> 12) & 15u) - ml) * xp[1]
         + (dl * (float)((w >> 20) & 15u) - ml) * xp[2]
         + (dl * (float)((w >> 28) & 15u) - ml) * xp[3];
}

static inline float hm_q5k_lo4(uint w, uint hw, uint bit, __local const float *xp, float dl, float ml) {
    uint q0 = (w & 15u) | (((hw >> (bit + 0)) & 1u) << 4);
    uint q1 = ((w >> 8) & 15u) | (((hw >> (bit + 8)) & 1u) << 4);
    uint q2 = ((w >> 16) & 15u) | (((hw >> (bit + 16)) & 1u) << 4);
    uint q3 = ((w >> 24) & 15u) | (((hw >> (bit + 24)) & 1u) << 4);
    return (dl * (float)q0 - ml) * xp[0]
         + (dl * (float)q1 - ml) * xp[1]
         + (dl * (float)q2 - ml) * xp[2]
         + (dl * (float)q3 - ml) * xp[3];
}
static inline float hm_q5k_hi4(uint w, uint hw, uint bit, __local const float *xp, float dl, float ml) {
    uint q0 = ((w >> 4) & 15u) | (((hw >> (bit + 0)) & 1u) << 4);
    uint q1 = ((w >> 12) & 15u) | (((hw >> (bit + 8)) & 1u) << 4);
    uint q2 = ((w >> 20) & 15u) | (((hw >> (bit + 16)) & 1u) << 4);
    uint q3 = ((w >> 28) & 15u) | (((hw >> (bit + 24)) & 1u) << 4);
    return (dl * (float)q0 - ml) * xp[0]
         + (dl * (float)q1 - ml) * xp[1]
         + (dl * (float)q2 - ml) * xp[2]
         + (dl * (float)q3 - ml) * xp[3];
}

__constant float hm_kv4f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

static inline float hm_iq4_word(uint w, __local const float *kv, __local const float *xlo, __local const float *xhi) {
    float s = 0.0f;
    s += kv[w & 15u] * xlo[0] + kv[(w >> 4) & 15u] * xhi[0];
    s += kv[(w >> 8) & 15u] * xlo[1] + kv[(w >> 12) & 15u] * xhi[1];
    s += kv[(w >> 16) & 15u] * xlo[2] + kv[(w >> 20) & 15u] * xhi[2];
    s += kv[(w >> 24) & 15u] * xlo[3] + kv[(w >> 28) & 15u] * xhi[3];
    return s;
}

#define HM_Q6K_STEP(aw, cw, hw, sh, i) do { \
    uint ab = ((aw) >> (sh)) & 0xffu; \
    uint cb = ((cw) >> (sh)) & 0xffu; \
    uint hb = ((hw) >> (sh)) & 0xffu; \
    int q0 = (int)((ab & 15u) | (((hb >> 0) & 3u) << 4)) - 32; \
    int q1 = (int)((cb & 15u) | (((hb >> 2) & 3u) << 4)) - 32; \
    int q2 = (int)((ab >> 4) | (((hb >> 4) & 3u) << 4)) - 32; \
    int q3 = (int)((cb >> 4) | (((hb >> 6) & 3u) << 4)) - 32; \
    s += sc0 * (float)q0 * xb[(i)] + sc1 * (float)q1 * xb[32 + (i)] \
       + sc2 * (float)q2 * xb[64 + (i)] + sc3 * (float)q3 * xb[96 + (i)]; \
} while (0)

// ---------------------------------------------------------------- BF16 v2
__kernel void hm_gemv_bf16_v2(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break; // whole workgroup has no rows in this batch
            uint row = r0 + team;
            if (row < N) {
                __global const uint4 *wr = (__global const uint4 *)(w + (ulong)row * (ulong)K * 2u);
                uint u_per_tile = tile >> 3;
                uint u0 = k0 >> 3;
                float a = 0.0f;
                for (uint ut = lane; ut < u_per_tile; ut += HM_V2_TEAM) {
                    uint4 v = wr[u0 + ut];
                    __local const float *xp = xs + (ut << 3);
                    a += bf16_to_f32((ushort)(v.x & 0xffffu)) * xp[0];
                    a += bf16_to_f32((ushort)(v.x >> 16)) * xp[1];
                    a += bf16_to_f32((ushort)(v.y & 0xffffu)) * xp[2];
                    a += bf16_to_f32((ushort)(v.y >> 16)) * xp[3];
                    a += bf16_to_f32((ushort)(v.z & 0xffffu)) * xp[4];
                    a += bf16_to_f32((ushort)(v.z >> 16)) * xp[5];
                    a += bf16_to_f32((ushort)(v.w & 0xffffu)) * xp[6];
                    a += bf16_to_f32((ushort)(v.w >> 16)) * xp[7];
                }
                acc[r] += a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ---------------------------------------------------------------- Q8_0 v2
// 34-byte blocks are staged into local memory with aligned 16B loads first.
__kernel void hm_gemv_q8_0_v2(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    uint rb = (K >> 5) * 34u;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nb = tile >> 5;
        uint seg = nb * 34u;
        uint n16 = seg >> 4;
        uint rem = seg & 15u;
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break;
            uint row = r0 + team;
            uint srow = (row < N) ? row : 0u;
            __global const uchar *src = w + (ulong)srow * (ulong)rb + (ulong)(k0 >> 5) * 34u;
            for (uint c = lane; c < n16; c += HM_V2_TEAM) {
                uint4 v = *(__global const uint4 *)(src + (c << 4));
                *(__local uint4 *)(dst + (c << 4)) = v;
            }
            if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < N) {
                float a = 0.0f;
                for (uint bt = lane; bt < nb; bt += HM_V2_TEAM) {
                    a += hm_q8_block_dot(dst + bt * 34u, xs + (bt << 5));
                }
                acc[r] += a;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ---------------------------------------------------------------- Q4_K v2
__kernel void hm_gemv_q4_k_v2(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break;
            uint row = r0 + team;
            if (row < N) {
                __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 144u;
                uint nu = tile >> 6;
                uint u0 = k0 >> 6;
                float a = 0.0f;
                for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
                    uint u = u0 + ut;
                    uint g = u & 3u;
                    __global const uchar *blk = wr + (ulong)(u >> 2) * 144u;
                    float d = fp16_to_f32((ushort)load_u16(blk));
                    float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
                    __global const uchar *sc = blk + 4;
                    uint sv0, mv0, sv1, mv1;
                    hm_q4k_sm(2u * g, sc, &sv0, &mv0);
                    hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
                    float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
                    float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
                    __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
                    uint4 qa = qp[0];
                    uint4 qb = qp[1];
                    __local const float *xb = xs + (ut << 6);
                    float s = 0.0f;
                    s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
                       + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
                    s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
                       + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
                    s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
                       + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
                    s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
                       + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
                    a += s;
                }
                acc[r] += a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ---------------------------------------------------------------- Q5_K v2
__kernel void hm_gemv_q5_k_v2(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break;
            uint row = r0 + team;
            if (row < N) {
                __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 176u;
                uint nu = tile >> 6;
                uint u0 = k0 >> 6;
                float a = 0.0f;
                for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
                    uint u = u0 + ut;
                    uint g = u & 3u;
                    __global const uchar *blk = wr + (ulong)(u >> 2) * 176u;
                    float d = fp16_to_f32((ushort)load_u16(blk));
                    float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
                    __global const uchar *sc = blk + 4;
                    uint sv0, mv0, sv1, mv1;
                    hm_q4k_sm(2u * g, sc, &sv0, &mv0);
                    hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
                    float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
                    float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
                    __global const uint4 *qhp = (__global const uint4 *)(blk + 16u);
                    __global const uint4 *qp = (__global const uint4 *)(blk + 48u + 32u * g);
                    uint bit0 = 2u * g;
                    uint bit1 = bit0 + 1u;
                    uint4 qa = qp[0];
                    uint4 qb = qp[1];
                    uint4 ha = qhp[0];
                    uint4 hb = qhp[1];
                    __local const float *xb = xs + (ut << 6);
                    float s = 0.0f;
                    s += hm_q5k_lo4(qa.x, ha.x, bit0, xb + 0, dl0, ml0) + hm_q5k_lo4(qa.y, ha.y, bit0, xb + 4, dl0, ml0)
                       + hm_q5k_lo4(qa.z, ha.z, bit0, xb + 8, dl0, ml0) + hm_q5k_lo4(qa.w, ha.w, bit0, xb + 12, dl0, ml0);
                    s += hm_q5k_hi4(qa.x, ha.x, bit1, xb + 32, dl1, ml1) + hm_q5k_hi4(qa.y, ha.y, bit1, xb + 36, dl1, ml1)
                       + hm_q5k_hi4(qa.z, ha.z, bit1, xb + 40, dl1, ml1) + hm_q5k_hi4(qa.w, ha.w, bit1, xb + 44, dl1, ml1);
                    s += hm_q5k_lo4(qb.x, hb.x, bit0, xb + 16, dl0, ml0) + hm_q5k_lo4(qb.y, hb.y, bit0, xb + 20, dl0, ml0)
                       + hm_q5k_lo4(qb.z, hb.z, bit0, xb + 24, dl0, ml0) + hm_q5k_lo4(qb.w, hb.w, bit0, xb + 28, dl0, ml0);
                    s += hm_q5k_hi4(qb.x, hb.x, bit1, xb + 48, dl1, ml1) + hm_q5k_hi4(qb.y, hb.y, bit1, xb + 52, dl1, ml1)
                       + hm_q5k_hi4(qb.z, hb.z, bit1, xb + 56, dl1, ml1) + hm_q5k_hi4(qb.w, hb.w, bit1, xb + 60, dl1, ml1);
                    a += s;
                }
                acc[r] += a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ---------------------------------------------------------------- Q6_K lane-8
// Q6_K row dot over the tile [k0, k0+tile). Each lane owns 8 *consecutive*
// elements inside one 128-element half of a 256-element super-block
// (lane l: half = l>>4, 8-element group l&15), so the lane's 8 ql bytes and
// 8 qh bytes are contiguous 64-bit words (assembled from aligned 32-bit loads
// because the 210-byte block stride only guarantees 2-byte alignment) and its
// 8 activations are contiguous in xs. K is a multiple of 256.
static inline ulong hm_load_u64_g(__global const uchar *p) {
    uint mis = (uint)((ulong)p & 3u);
    if (mis == 0u) {
        uint a = *(const __global uint *)p;
        uint b = *(const __global uint *)(p + 4);
        return (ulong)a | ((ulong)b << 32);
    } else if (mis == 2u) {
        uint a = *(const __global uint *)(p - 2);
        uint b = *(const __global uint *)(p + 2);
        uint c = *(const __global uint *)(p + 6);
        uint w0 = (a >> 16) | (b << 16);
        uint w1 = (b >> 16) | (c << 16);
        return (ulong)w0 | ((ulong)w1 << 32);
    }
    ulong v = 0;
    for (uint i = 0; i < 8u; i++) v |= (ulong)p[i] << (8u * i);
    return v;
}

static inline float hm_row_q6_k_lane8(__global const uchar *wrow, uint k0, uint tile,
                                      __local const float *xs, uint lane) {
    uint nb = tile >> 8;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 210u;
    uint hf = lane >> 4;
    uint l16 = lane & 15u;
    uint quad = l16 >> 2;
    uint o8 = l16 & 3u;
    uint ql_off = 64u * hf + 32u * (quad & 1u) + 8u * o8;
    uint qh_off = 128u + 32u * hf + 8u * o8;
    uint qsh = 2u * quad;
    uint nib = 4u * (quad >> 1);
    uint sc_off = 8u * hf + (l16 >> 1);
    uint xbase = (hf << 7) + (l16 << 3);
    float a = 0.0f;
    for (uint bt = 0; bt < nb; bt++) {
        __global const uchar *blk = src + (ulong)bt * 210u;
        float d = fp16_to_f32((ushort)load_u16(blk + 208u));
        float sc = (float)(int)(signed char)blk[192u + sc_off];
        ulong ql64 = hm_load_u64_g(blk + ql_off);
        ulong qh64 = hm_load_u64_g(blk + qh_off);
        __local const float *xb = xs + (bt << 8) + xbase;
        float s = 0.0f;
        for (uint j = 0; j < 8u; j++) {
            uint qlv = (uint)(ql64 >> (8u * j + nib)) & 15u;
            uint qhv = (uint)(qh64 >> (8u * j + qsh)) & 3u;
            int q = (int)(qlv | (qhv << 4)) - 32;
            s += (float)q * xb[j];
        }
        a += d * sc * s;
    }
    return a;
}

/// Multi-token Q6_K lane-8 row dot: decodes the weight block once and dots it
/// with up to 4 activation rows (`xs` stride `xs_stride`), writing `out[m]`.
/// Per-token arithmetic order is identical to calling hm_row_q6_k_lane8 per m.
static inline void hm_row_q6_k_lane8_m(__global const uchar *wrow, uint k0, uint tile,
                                       __local const float *xs, uint xs_stride,
                                       uint lane, uint M, float *out) {
    uint nb = tile >> 8;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 210u;
    uint hf = lane >> 4;
    uint l16 = lane & 15u;
    uint quad = l16 >> 2;
    uint o8 = l16 & 3u;
    uint ql_off = 64u * hf + 32u * (quad & 1u) + 8u * o8;
    uint qh_off = 128u + 32u * hf + 8u * o8;
    uint qsh = 2u * quad;
    uint nib = 4u * (quad >> 1);
    uint sc_off = 8u * hf + (l16 >> 1);
    uint xbase = (hf << 7) + (l16 << 3);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint bt = 0; bt < nb; bt++) {
        __global const uchar *blk = src + (ulong)bt * 210u;
        float d = fp16_to_f32((ushort)load_u16(blk + 208u));
        float sc = (float)(int)(signed char)blk[192u + sc_off];
        ulong ql64 = hm_load_u64_g(blk + ql_off);
        ulong qh64 = hm_load_u64_g(blk + qh_off);
        float qv[8];
        for (uint j = 0; j < 8u; j++) {
            uint qlv = (uint)(ql64 >> (8u * j + nib)) & 15u;
            uint qhv = (uint)(qh64 >> (8u * j + qsh)) & 3u;
            qv[j] = (float)((int)(qlv | (qhv << 4)) - 32);
        }
        __local const float *xb = xs + (bt << 8) + xbase;
        float s = 0.0f;
        for (uint j = 0; j < 8u; j++) s += qv[j] * xb[j];
        a0 += d * sc * s;
        if (M > 1u) {
            xb += xs_stride;
            float s1 = 0.0f;
            for (uint j = 0; j < 8u; j++) s1 += qv[j] * xb[j];
            a1 += d * sc * s1;
        }
        if (M > 2u) {
            xb += xs_stride;
            float s2 = 0.0f;
            for (uint j = 0; j < 8u; j++) s2 += qv[j] * xb[j];
            a2 += d * sc * s2;
        }
        if (M > 3u) {
            xb += xs_stride;
            float s3 = 0.0f;
            for (uint j = 0; j < 8u; j++) s3 += qv[j] * xb[j];
            a3 += d * sc * s3;
        }
    }
    out[0] = a0;
    if (M > 1u) out[1] = a1;
    if (M > 2u) out[2] = a2;
    if (M > 3u) out[3] = a3;
}

// Two-row Q6_K lane-8 row dots reading the activation rows directly from
// global memory (x is tiny and stays hot in L1/L2 across all work-groups, so
// no local activation tile/barrier is needed and occupancy stays high). Each
// loaded x slice is reused by both weight rows, halving activation load
// traffic. Per-row/per-token arithmetic order matches hm_row_q6_k_lane8_m.
static inline void hm_row2_q6_k_gx_add(__global const uchar *wA, __global const uchar *wB,
                                       uint validA, uint validB,
                                       uint k0, uint tile,
                                       __global const float *x, uint x_stride,
                                       uint lane, uint M, float *tA, float *tB) {
    uint nb = tile >> 8;
    __global const uchar *srcA = wA + (ulong)(k0 >> 8) * 210u;
    __global const uchar *srcB = wB + (ulong)(k0 >> 8) * 210u;
    uint hf = lane >> 4;
    uint l16 = lane & 15u;
    uint quad = l16 >> 2;
    uint o8 = l16 & 3u;
    uint ql_off = 64u * hf + 32u * (quad & 1u) + 8u * o8;
    uint qh_off = 128u + 32u * hf + 8u * o8;
    uint qsh = 2u * quad;
    uint nib = 4u * (quad >> 1);
    uint sc_off = 8u * hf + (l16 >> 1);
    uint xbase = (hf << 7) + (l16 << 3);
    for (uint bt = 0; bt < nb; bt++) {
        __global const uchar *bA = srcA + (ulong)bt * 210u;
        __global const uchar *bB = srcB + (ulong)bt * 210u;
        float dA = 0.0f, scA = 0.0f, dB = 0.0f, scB = 0.0f;
        float qvA[8];
        float qvB[8];
        if (validA) {
            dA = fp16_to_f32((ushort)load_u16(bA + 208u));
            scA = (float)(int)(signed char)bA[192u + sc_off];
            ulong ql = hm_load_u64_g(bA + ql_off);
            ulong qh = hm_load_u64_g(bA + qh_off);
            for (uint j = 0; j < 8u; j++) {
                uint qlv = (uint)(ql >> (8u * j + nib)) & 15u;
                uint qhv = (uint)(qh >> (8u * j + qsh)) & 3u;
                qvA[j] = (float)((int)(qlv | (qhv << 4)) - 32);
            }
        } else {
            for (uint j = 0; j < 8u; j++) qvA[j] = 0.0f;
        }
        if (validB) {
            dB = fp16_to_f32((ushort)load_u16(bB + 208u));
            scB = (float)(int)(signed char)bB[192u + sc_off];
            ulong ql = hm_load_u64_g(bB + ql_off);
            ulong qh = hm_load_u64_g(bB + qh_off);
            for (uint j = 0; j < 8u; j++) {
                uint qlv = (uint)(ql >> (8u * j + nib)) & 15u;
                uint qhv = (uint)(qh >> (8u * j + qsh)) & 3u;
                qvB[j] = (float)((int)(qlv | (qhv << 4)) - 32);
            }
        } else {
            for (uint j = 0; j < 8u; j++) qvB[j] = 0.0f;
        }
        uint xoff = k0 + (bt << 8) + xbase;
        for (int m = 0; m < (int)M; m++) {
            __global const float *xb = x + (ulong)m * x_stride + xoff;
            float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
            float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
            if (validA) {
                float s = 0.0f;
                s += qvA[0] * x0;
                s += qvA[1] * x1;
                s += qvA[2] * x2;
                s += qvA[3] * x3;
                s += qvA[4] * x4;
                s += qvA[5] * x5;
                s += qvA[6] * x6;
                s += qvA[7] * x7;
                tA[m] += dA * scA * s;
            }
            if (validB) {
                float s = 0.0f;
                s += qvB[0] * x0;
                s += qvB[1] * x1;
                s += qvB[2] * x2;
                s += qvB[3] * x3;
                s += qvB[4] * x4;
                s += qvB[5] * x5;
                s += qvB[6] * x6;
                s += qvB[7] * x7;
                tB[m] += dB * scB * s;
            }
        }
    }
}

// ---------------------------------------------------------------- Q6_K v2
__kernel void hm_gemv_q6_k_v2(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    uint rb = (K >> 8) * 210u;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break;
            uint row = r0 + team;
            if (row < N) {
                __global const uchar *wrow = w + (ulong)row * (ulong)rb;
                acc[r] += hm_row_q6_k_lane8(wrow, k0, tile, xs, lane);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ---------------------------------------------------------------- IQ4_XS v2
__kernel void hm_gemv_iq4_xs_v2(__global float *y, __global const float *x,
                                __global const uchar *w, uint N, uint K, uint flags) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local float kv[16];
    if (lid < 16u) kv[lid] = hm_kv4f[lid];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) break;
            uint row = r0 + team;
            if (row < N) {
                __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 136u;
                uint nu = tile >> 5;
                uint u0 = k0 >> 5;
                float a = 0.0f;
                for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
                    uint u = u0 + ut;
                    uint g = u & 7u;
                    __global const uchar *blk = wr + (ulong)(u >> 3) * 136u;
                    uint2 hdr = *(__global const uint2 *)blk;
                    uint d16 = hdr.x & 0xffffu;
                    uint sh = hdr.x >> 16;
                    uint sl = hdr.y;
                    float d = fp16_to_f32((ushort)d16);
                    uint slb = (sl >> (8u * (g >> 1))) & 0xffu;
                    uint ls = ((slb >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
                    float dl = d * (float)((int)ls - 32);
                    __global const uint2 *qp = (__global const uint2 *)(blk + 8u + 16u * g);
                    uint2 qa = qp[0];
                    uint2 qb = qp[1];
                    __local const float *xb = xs + (ut << 5);
                    float s = hm_iq4_word(qa.x, kv, xb + 0, xb + 16) + hm_iq4_word(qa.y, kv, xb + 4, xb + 20)
                            + hm_iq4_word(qb.x, kv, xb + 8, xb + 24) + hm_iq4_word(qb.y, kv, xb + 12, xb + 28);
                    a += dl * s;
                }
                acc[r] += a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce(red, lane, team, y, r0 + team, N, acc[r], flags);
    }
}

// ================================================================ P1.2 batch / fused kernels
// Per-row tile helpers shared by the batch GEMV and the MoE routed kernels.
// `wrow` points at the start of one quantised row; returns this lane's
// partial dot product over the tile [k0, k0+tile). Staged helpers contain
// workgroup barriers and must be called uniformly by all threads of the WG.

static inline float hm_row_bf16_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                     __local const float *xs, uint lane) {
    __global const uint4 *wr = (__global const uint4 *)wrow;
    uint u_per_tile = tile >> 3;
    uint u0 = k0 >> 3;
    float a = 0.0f;
    for (uint ut = lane; ut < u_per_tile; ut += HM_V2_TEAM) {
        uint4 v = wr[u0 + ut];
        __local const float *xp = xs + (ut << 3);
        a += bf16_to_f32((ushort)(v.x & 0xffffu)) * xp[0];
        a += bf16_to_f32((ushort)(v.x >> 16)) * xp[1];
        a += bf16_to_f32((ushort)(v.y & 0xffffu)) * xp[2];
        a += bf16_to_f32((ushort)(v.y >> 16)) * xp[3];
        a += bf16_to_f32((ushort)(v.z & 0xffffu)) * xp[4];
        a += bf16_to_f32((ushort)(v.z >> 16)) * xp[5];
        a += bf16_to_f32((ushort)(v.w & 0xffffu)) * xp[6];
        a += bf16_to_f32((ushort)(v.w >> 16)) * xp[7];
    }
    return a;
}

static inline float hm_row_q8_0_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                     __local const float *xs, __local uchar *dst, uint lane) {
    uint nb = tile >> 5;
    uint seg = nb * 34u;
    uint n16 = seg >> 4;
    uint rem = seg & 15u;
    __global const uchar *src = wrow + (ulong)(k0 >> 5) * 34u;
    for (uint c = lane; c < n16; c += HM_V2_TEAM) {
        uint4 v = *(__global const uint4 *)(src + (c << 4));
        *(__local uint4 *)(dst + (c << 4)) = v;
    }
    if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
    barrier(CLK_LOCAL_MEM_FENCE);
    float a = 0.0f;
    for (uint bt = lane; bt < nb; bt += HM_V2_TEAM) {
        a += hm_q8_block_dot(dst + bt * 34u, xs + (bt << 5));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return a;
}

static inline float hm_row_q4_k_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                     __local const float *xs, uint lane) {
    uint nu = tile >> 6;
    uint u0 = k0 >> 6;
    float a = 0.0f;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint u = u0 + ut;
        uint g = u & 3u;
        __global const uchar *blk = wrow + (ulong)(u >> 2) * 144u;
        float d = fp16_to_f32((ushort)load_u16(blk));
        float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
        __global const uchar *sc = blk + 4;
        uint sv0, mv0, sv1, mv1;
        hm_q4k_sm(2u * g, sc, &sv0, &mv0);
        hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
        float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
        float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
        __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
        uint4 qa = qp[0];
        uint4 qb = qp[1];
        __local const float *xb = xs + (ut << 6);
        float s = 0.0f;
        s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
           + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
        s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
           + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
        s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
           + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
        s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
           + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
        a += s;
    }
    return a;
}

static inline float hm_row_q5_k_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                     __local const float *xs, uint lane) {
    uint nu = tile >> 6;
    uint u0 = k0 >> 6;
    float a = 0.0f;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint u = u0 + ut;
        uint g = u & 3u;
        __global const uchar *blk = wrow + (ulong)(u >> 2) * 176u;
        float d = fp16_to_f32((ushort)load_u16(blk));
        float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
        __global const uchar *sc = blk + 4;
        uint sv0, mv0, sv1, mv1;
        hm_q4k_sm(2u * g, sc, &sv0, &mv0);
        hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
        float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
        float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
        __global const uint4 *qhp = (__global const uint4 *)(blk + 16u);
        __global const uint4 *qp = (__global const uint4 *)(blk + 48u + 32u * g);
        uint bit0 = 2u * g;
        uint bit1 = bit0 + 1u;
        uint4 qa = qp[0];
        uint4 qb = qp[1];
        uint4 ha = qhp[0];
        uint4 hb = qhp[1];
        __local const float *xb = xs + (ut << 6);
        float s = 0.0f;
        s += hm_q5k_lo4(qa.x, ha.x, bit0, xb + 0, dl0, ml0) + hm_q5k_lo4(qa.y, ha.y, bit0, xb + 4, dl0, ml0)
           + hm_q5k_lo4(qa.z, ha.z, bit0, xb + 8, dl0, ml0) + hm_q5k_lo4(qa.w, ha.w, bit0, xb + 12, dl0, ml0);
        s += hm_q5k_hi4(qa.x, ha.x, bit1, xb + 32, dl1, ml1) + hm_q5k_hi4(qa.y, ha.y, bit1, xb + 36, dl1, ml1)
           + hm_q5k_hi4(qa.z, ha.z, bit1, xb + 40, dl1, ml1) + hm_q5k_hi4(qa.w, ha.w, bit1, xb + 44, dl1, ml1);
        s += hm_q5k_lo4(qb.x, hb.x, bit0, xb + 16, dl0, ml0) + hm_q5k_lo4(qb.y, hb.y, bit0, xb + 20, dl0, ml0)
           + hm_q5k_lo4(qb.z, hb.z, bit0, xb + 24, dl0, ml0) + hm_q5k_lo4(qb.w, hb.w, bit0, xb + 28, dl0, ml0);
        s += hm_q5k_hi4(qb.x, hb.x, bit1, xb + 48, dl1, ml1) + hm_q5k_hi4(qb.y, hb.y, bit1, xb + 52, dl1, ml1)
           + hm_q5k_hi4(qb.z, hb.z, bit1, xb + 56, dl1, ml1) + hm_q5k_hi4(qb.w, hb.w, bit1, xb + 60, dl1, ml1);
        a += s;
    }
    return a;
}

static inline float hm_row_q6_k_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                     __local const float *xs, __local uchar *dst, uint lane) {
    uint rb = (K >> 8) * 210u;
    int aligned = (rb & 15u) == 0u;
    uint nb = tile >> 8;
    uint seg = nb * 210u;
    uint n16 = seg >> 4;
    uint rem = seg & 15u;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 210u;
    if (aligned) {
        for (uint c = lane; c < n16; c += HM_V2_TEAM) {
            uint4 v = *(__global const uint4 *)(src + (c << 4));
            *(__local uint4 *)(dst + (c << 4)) = v;
        }
        if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
    } else {
        for (uint c = lane; c < seg; c += HM_V2_TEAM) dst[c] = src[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float a = 0.0f;
    uint nu = tile >> 6;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint t = ut & 3u;
        uint n = t >> 1;
        uint hf = t & 1u;
        uint bt = ut >> 2;
        __local const uchar *blk = dst + bt * 210u;
        float d = fp16_to_f32((ushort)load_u16_l(blk + 208));
        uchar16 qla = vload16(0, blk + 64u * n + 16u * hf);
        uchar16 qlc = vload16(0, blk + 64u * n + 32u + 16u * hf);
        uchar16 qh = vload16(0, blk + 128u + 32u * n + 16u * hf);
        uint4 la = as_uint4(qla);
        uint4 lc = as_uint4(qlc);
        uint4 hh = as_uint4(qh);
        __local const char *sc = (__local const char *)(blk + 192u);
        uint s0 = 8u * n + hf;
        float sc0 = (float)sc[s0];
        float sc1 = (float)sc[s0 + 2];
        float sc2 = (float)sc[s0 + 4];
        float sc3 = (float)sc[s0 + 6];
        __local const float *xb = xs + bt * 256u + 128u * n + 16u * hf;
        float s = 0.0f;
        HM_Q6K_STEP(la.x, lc.x, hh.x, 0, 0);
        HM_Q6K_STEP(la.x, lc.x, hh.x, 8, 1);
        HM_Q6K_STEP(la.x, lc.x, hh.x, 16, 2);
        HM_Q6K_STEP(la.x, lc.x, hh.x, 24, 3);
        HM_Q6K_STEP(la.y, lc.y, hh.y, 0, 4);
        HM_Q6K_STEP(la.y, lc.y, hh.y, 8, 5);
        HM_Q6K_STEP(la.y, lc.y, hh.y, 16, 6);
        HM_Q6K_STEP(la.y, lc.y, hh.y, 24, 7);
        HM_Q6K_STEP(la.z, lc.z, hh.z, 0, 8);
        HM_Q6K_STEP(la.z, lc.z, hh.z, 8, 9);
        HM_Q6K_STEP(la.z, lc.z, hh.z, 16, 10);
        HM_Q6K_STEP(la.z, lc.z, hh.z, 24, 11);
        HM_Q6K_STEP(la.w, lc.w, hh.w, 0, 12);
        HM_Q6K_STEP(la.w, lc.w, hh.w, 8, 13);
        HM_Q6K_STEP(la.w, lc.w, hh.w, 16, 14);
        HM_Q6K_STEP(la.w, lc.w, hh.w, 24, 15);
        a += d * s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return a;
}

static inline float hm_row_iq4_xs_tile(__global const uchar *wrow, uint K, uint k0, uint tile,
                                       __local const float *xs, __local const float *kv, uint lane) {
    uint nu = tile >> 5;
    uint u0 = k0 >> 5;
    float a = 0.0f;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint u = u0 + ut;
        uint g = u & 7u;
        __global const uchar *blk = wrow + (ulong)(u >> 3) * 136u;
        uint2 hdr = *(__global const uint2 *)blk;
        uint d16 = hdr.x & 0xffffu;
        uint sh = hdr.x >> 16;
        uint sl = hdr.y;
        float d = fp16_to_f32((ushort)d16);
        uint slb = (sl >> (8u * (g >> 1))) & 0xffu;
        uint ls = ((slb >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
        __global const uint2 *qp = (__global const uint2 *)(blk + 8u + 16u * g);
        uint2 qa = qp[0];
        uint2 qb = qp[1];
        __local const float *xb = xs + (ut << 5);
        float s = hm_iq4_word(qa.x, kv, xb + 0, xb + 16) + hm_iq4_word(qa.y, kv, xb + 4, xb + 20)
                + hm_iq4_word(qb.x, kv, xb + 8, xb + 24) + hm_iq4_word(qb.y, kv, xb + 12, xb + 28);
        a += dl * s;
    }
    return a;
}


// IQ4_XS row tile staged into local memory (aligned 16B loads; row length is a
// multiple of 16 for K >= 256). Contains workgroup barriers.
static inline float hm_row_iq4_xs_tile_staged(__global const uchar *wrow, uint K, uint k0, uint tile,
                                              __local const float *xs, __local const float *kv,
                                              __local uchar *dst, uint lane) {
    uint nb = tile >> 8;
    uint seg = nb * 136u;
    uint n16 = seg >> 4;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 136u;
    for (uint c = lane; c < n16; c += HM_V2_TEAM) {
        uint4 v = *(__global const uint4 *)(src + (c << 4));
        *(__local uint4 *)(dst + (c << 4)) = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float a = 0.0f;
    uint nu = tile >> 5;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint g = ut & 7u;
        uint bt = ut >> 3;
        __local const uchar *blk = dst + bt * 136u;
        uint2 hdr = *(__local const uint2 *)blk;
        uint d16 = hdr.x & 0xffffu;
        uint sh = hdr.x >> 16;
        uint sl = hdr.y;
        float d = fp16_to_f32((ushort)d16);
        uint slb = (sl >> (8u * (g >> 1))) & 0xffu;
        uint ls = ((slb >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
        __local const uint2 *qp = (__local const uint2 *)(blk + 8u + 16u * g);
        uint2 qa = qp[0];
        uint2 qb = qp[1];
        __local const float *xb = xs + (ut << 5);
        float s = hm_iq4_word(qa.x, kv, xb + 0, xb + 16) + hm_iq4_word(qa.y, kv, xb + 4, xb + 20)
                + hm_iq4_word(qb.x, kv, xb + 8, xb + 24) + hm_iq4_word(qb.y, kv, xb + 12, xb + 28);
        a += dl * s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return a;
}


static inline float hm_iq4_word_c(uint w, __local const float *xlo, __local const float *xhi) {
    float s = 0.0f;
    s += hm_kv4f[w & 15u] * xlo[0] + hm_kv4f[(w >> 4) & 15u] * xhi[0];
    s += hm_kv4f[(w >> 8) & 15u] * xlo[1] + hm_kv4f[(w >> 12) & 15u] * xhi[1];
    s += hm_kv4f[(w >> 16) & 15u] * xlo[2] + hm_kv4f[(w >> 20) & 15u] * xhi[2];
    s += hm_kv4f[(w >> 24) & 15u] * xlo[3] + hm_kv4f[(w >> 28) & 15u] * xhi[3];
    return s;
}

static inline float hm_row_iq4_xs_tile_g(__global const uchar *wrow, uint K, uint k0, uint tile,
                                         __local const float *xs, uint lane) {
    uint nu = tile >> 5;
    uint u0 = k0 >> 5;
    float a = 0.0f;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint u = u0 + ut;
        uint g = u & 7u;
        __global const uchar *blk = wrow + (ulong)(u >> 3) * 136u;
        uint2 hdr = *(__global const uint2 *)blk;
        uint d16 = hdr.x & 0xffffu;
        uint sh = hdr.x >> 16;
        uint sl = hdr.y;
        float d = fp16_to_f32((ushort)d16);
        uint slb = (sl >> (8u * (g >> 1))) & 0xffu;
        uint ls = ((slb >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
        __global const uint2 *qp = (__global const uint2 *)(blk + 8u + 16u * g);
        uint2 qa = qp[0];
        uint2 qb = qp[1];
        __local const float *xb = xs + (ut << 5);
        float s = hm_iq4_word_c(qa.x, xb + 0, xb + 16) + hm_iq4_word_c(qa.y, xb + 4, xb + 20)
                + hm_iq4_word_c(qb.x, xb + 8, xb + 24) + hm_iq4_word_c(qb.y, xb + 12, xb + 28);
        a += dl * s;
    }
    return a;
}

static inline void hm_v2_reduce_ext(__local float *red, uint lane, uint team,
                                    __global float *y, uint row, uint N, float acc,
                                    uint flags, float aux) {
    float v = hm_warp_sum(red, lane, team, acc);
    if (lane == 0 && row < N) {
        if (flags & 2u) v = round_bf16_f32(silu_f(v * aux));
        if (flags & 1u) v = round_bf16_f32(v);
        y[row] = v;
    }
}

typedef struct {
    ulong y;
    ulong x;
    ulong w;
    uint k;
    uint n;
    uint row_bytes;
    uint ty;
    uint row_start;
    uint flags;
    uint aux;
    uint y_pos_stride;
    uint pad;
} HmBatchDesc;

// Generic batch GEMV: descriptor per matrix (grid.y = descriptor index, all
// rows of one workgroup come from one descriptor so the type branch is
// workgroup-uniform). y = y_base + y_pos_stride * pos (for KV cache writes).
__kernel void hm_gemv_batch(__global const HmBatchDesc *descs, uint ndesc, uint pos,
                            __global float *y0, __global float *y1, __global float *y2, __global float *y3,
                            __global float *y4, __global float *y5, __global float *y6, __global float *y7) {
    uint di = get_group_id(1);
    if (di >= ndesc) return;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    HmBatchDesc d = descs[di];
    uint K = d.k;
    uint N = d.n;
    uint ty = d.ty;
    uint flags = d.flags;
    float aux = as_float(d.aux);
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (gid * HM_V2_TEAMS >= N) return;
    // y pointers arrive as kernel arguments (not derived from the descriptor
    // struct): pointers loaded from global structs and used as write targets
    // fault on some USM device allocations with this driver/compiler.
    __global uchar *yraw = (di == 0u) ? (__global uchar *)y0 : (di == 1u) ? (__global uchar *)y1 :
                           (di == 2u) ? (__global uchar *)y2 : (di == 3u) ? (__global uchar *)y3 :
                           (di == 4u) ? (__global uchar *)y4 : (di == 5u) ? (__global uchar *)y5 :
                           (di == 6u) ? (__global uchar *)y6 : (__global uchar *)y7;
    __global float *ybase = (__global float *)(yraw + (ulong)d.y_pos_stride * (ulong)pos);
    __global const float *x = (__global const float *)(d.x);
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, K - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= N) continue; // whole workgroup has no rows in this batch
            uint row = r0 + team;
            uint srow = (row < N) ? row : 0u;
            __global const uchar *wrow = (__global const uchar *)(d.w + (ulong)srow * (ulong)d.row_bytes);
            if (ty == 8u) {
                // staged helper contains workgroup barriers: every warp must enter
                float a = hm_row_q8_0_tile(wrow, K, k0, tile, xs, dst, lane);
                if (row < N) acc[r] += a;
            } else if (row < N) {
                float a = 0.0f;
                if (ty == 30u) a = hm_row_bf16_tile(wrow, K, k0, tile, xs, lane);
                else if (ty == 14u) a = hm_row_q6_k_lane8(wrow, k0, tile, xs, lane);
                else if (ty == 12u) a = hm_row_q4_k_tile(wrow, K, k0, tile, xs, lane);
                else if (ty == 13u) a = hm_row_q5_k_tile(wrow, K, k0, tile, xs, lane);
                else if (ty == 23u) a = hm_row_iq4_xs_tile_g(wrow, K, k0, tile, xs, lane);
                acc[r] += a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
        if (r0 >= N) break;
        hm_v2_reduce_ext(red, lane, team, ybase, r0 + team, N, acc[r], flags, aux);
    }
}

// Routed expert gate/up for IQ4_XS experts: y layout [gate(topk) | up(topk)]
// (row index == output slot), bases = topk device pointers to expert records.
__kernel void hm_moe_gu_routed_v2(__global float *y, __global const float *x,
                                  __global const ulong *bases,
                                  uint k, uint ff, uint topk, uint up_off, uint row_bytes) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    uint total = topk * 2u * ff;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local float kv[16];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (lid < 16u) kv[lid] = hm_kv4f[lid];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, k - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= total) continue;
            uint grow = r0 + team;
            uint srow = (grow < total) ? grow : 0u;
            uint m = srow / ff;
            uint rr = srow - m * ff;
            ulong wbase;
            if (m < topk) wbase = bases[m] + (ulong)rr * (ulong)row_bytes;
            else wbase = bases[m - topk] + (ulong)up_off + (ulong)rr * (ulong)row_bytes;
            // staged helper has workgroup barriers: every warp must enter
            float a = hm_row_iq4_xs_tile_staged((__global const uchar *)wbase, k, k0, tile, xs, kv, dst, lane);
            if (grow < total) acc[r] += a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint grow = gid * HM_V2_TEAMS + (uint)r * stride + team;
        hm_v2_reduce_ext(red, lane, team, y, grow, total, acc[r], 0u, 0.0f);
    }
}

// Routed expert down (Q4_K) for topk experts + shared expert down (Q8_0) in
// one launch. x layout: acts[topk][ff] routed then acts[topk*ff..] shared.
// Workgroups cover 32 rows each: routed WGs map 4 rows per warp with 8 lanes
// per row (K=ff=512 -> 8 units of 64 elements, every lane busy); shared WGs
// map one row per warp (32 lanes) with Q8_0 local staging. n must be a
// multiple of 32 so both regions stay workgroup-uniform.
__kernel void hm_moe_down_routed_v2(__global float *y, __global const float *x,
                                    __global const ulong *bases, uint down_off,
                                    __global const uchar *shared_w, uint shared_row_bytes,
                                    uint ff, uint n, uint topk, uint row_bytes_down) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint base_row = gid * 32u;
    uint routed_rows = topk * n;
    uint total = routed_rows + n;
    if (base_row >= total) return;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (base_row < routed_rows) {
        // 32 rows of one expert per workgroup (n % 32 == 0)
        uint e = base_row / n;
        uint sub = lane >> 3;
        uint sl = lane & 7;
        uint row = base_row + team * 4u + sub;
        __global const float *xe = x + (ulong)e * (ulong)ff;
        __global const uchar *wrow = (__global const uchar *)(bases[e] + (ulong)down_off + (ulong)(row - e * n) * (ulong)row_bytes_down);
        float acc = 0.0f;
        for (uint k0 = 0; k0 < ff; k0 += HM_V2_TILE) {
            uint tile = min((uint)HM_V2_TILE, ff - k0);
            hm_v2_load_x(xs, xe, k0, tile, lid);
            barrier(CLK_LOCAL_MEM_FENCE);
            uint nu = tile >> 6;
            uint u0 = k0 >> 6;
            for (uint ut = sl; ut < nu; ut += 8) {
                uint u = u0 + ut;
                uint g = u & 3u;
                __global const uchar *blk = wrow + (ulong)(u >> 2) * 144u;
                float d = fp16_to_f32((ushort)load_u16(blk));
                float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
                __global const uchar *sc = blk + 4;
                uint sv0, mv0, sv1, mv1;
                hm_q4k_sm(2u * g, sc, &sv0, &mv0);
                hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
                float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
                float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
                __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
                uint4 qa = qp[0];
                uint4 qb = qp[1];
                __local const float *xb = xs + (ut << 6);
                float s = 0.0f;
                s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
                   + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
                s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
                   + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
                s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
                   + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
                s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
                   + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
                acc += s;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s2 = 4; s2 > 0; s2 >>= 1) {
            if (sl < s2) red[lid] += red[lid + s2];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (sl == 0 && row < routed_rows) y[row] = red[lid];
    } else {
        // shared expert: 4 batches of 8 rows per workgroup
        __global const float *xe = x + (ulong)topk * (ulong)ff;
        float acc[HM_V2_RB];
        for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
        for (uint k0 = 0; k0 < ff; k0 += HM_V2_TILE) {
            uint tile = min((uint)HM_V2_TILE, ff - k0);
            hm_v2_load_x(xs, xe, k0, tile, lid);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int r = 0; r < HM_V2_RB; r++) {
                uint grow = base_row + (uint)r * 8u + team;
                uint srow = (grow < total) ? grow : routed_rows;
                __global const uchar *wrow = shared_w + (ulong)(srow - routed_rows) * (ulong)shared_row_bytes;
                float a = hm_row_q8_0_tile(wrow, ff, k0, tile, xs, dst, lane);
                if (grow < total) acc[r] += a;
            }
        }
        for (int r = 0; r < HM_V2_RB; r++) {
            uint grow = base_row + (uint)r * 8u + team;
            hm_v2_reduce_ext(red, lane, team, y, grow, total, acc[r], 0u, 0.0f);
        }
    }
}

// Expert-major grouped gate/up GEMV: one grid.y slice per expert use
// (use = one token selecting one expert). Each use has its own VRAM expert base
// and its own token input pointer, so a whole prefill batch is launched once
// instead of once per token. y layout: [use][2*ff] (gate then up).
__kernel void hm_moe_gu_uses_v2(__global float *y,
                                __global const ulong *x_ptrs,
                                __global const ulong *bases,
                                uint k, uint ff, uint up_off, uint row_bytes) {
    uint uid = get_group_id(1);
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint total = 2u * ff;
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local float kv[16];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (lid < 16u) kv[lid] = hm_kv4f[lid];
    __global const float *x = (__global const float *)x_ptrs[uid];
    ulong base = bases[uid];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, k - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= total) continue;
            uint grow = r0 + team;
            uint srow = (grow < total) ? grow : 0u;
            uint m = srow / ff;
            uint rr = srow - m * ff;
            ulong wbase = (m == 0u) ? (base + (ulong)rr * (ulong)row_bytes)
                                    : (base + (ulong)up_off + (ulong)rr * (ulong)row_bytes);
            // staged helper has workgroup barriers: every warp must enter
            float a = hm_row_iq4_xs_tile_staged((__global const uchar *)wbase, k, k0, tile, xs, kv, dst, lane);
            if (grow < total) acc[r] += a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __global float *yu = y + (ulong)uid * (ulong)total;
    for (int r = 0; r < HM_V2_RB; r++) {
        uint grow = gid * HM_V2_TEAMS + (uint)r * stride + team;
        hm_v2_reduce_ext(red, lane, team, yu, grow, total, acc[r], 0u, 0.0f);
    }
}

// Expert-major grouped down (Q4_K) GEMV: grid.y slice per expert use, x_ptrs
// points at that use's [ff] activation vector, y layout [use][n].
__kernel void hm_moe_down_uses_v2(__global float *y,
                                  __global const ulong *x_ptrs,
                                  __global const ulong *bases,
                                  uint down_off, uint ff, uint n, uint row_bytes_down) {
    uint uid = get_group_id(1);
    uint gid = get_group_id(0);
    uint base_row = gid * 32u;
    if (base_row >= n) return;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint sub = lane >> 3;
    uint sl = lane & 7;
    uint row = base_row + team * 4u + sub;
    __global const float *xe = (__global const float *)x_ptrs[uid];
    __global const uchar *wrow = (__global const uchar *)(bases[uid] + (ulong)down_off
                                                          + (ulong)row * (ulong)row_bytes_down);
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc = 0.0f;
    for (uint k0 = 0; k0 < ff; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, ff - k0);
        hm_v2_load_x(xs, xe, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nu = tile >> 6;
        uint u0 = k0 >> 6;
        for (uint ut = sl; ut < nu; ut += 8) {
            uint u = u0 + ut;
            uint g = u & 3u;
            __global const uchar *blk = wrow + (ulong)(u >> 2) * 144u;
            float d = fp16_to_f32((ushort)load_u16(blk));
            float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
            __global const uchar *sc = blk + 4;
            uint sv0, mv0, sv1, mv1;
            hm_q4k_sm(2u * g, sc, &sv0, &mv0);
            hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
            float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
            float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
            __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
            uint4 qa = qp[0];
            uint4 qb = qp[1];
            __local const float *xb = xs + (ut << 6);
            float s = 0.0f;
            s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
               + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
            s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
               + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
            s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
               + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
            s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
               + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
            acc += s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s2 = 4; s2 > 0; s2 >>= 1) {
        if (sl < s2) red[lid] += red[lid + s2];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sl == 0 && row < n) y[(ulong)uid * (ulong)n + row] = red[lid];
}

// Batched prefill MoE (v3): per-use output pointers let every token keep its
// existing packed [gate(topk_cfg) | up(topk_cfg) | shared gate/up] gu layout
// while one grid.y launch covers all token/hit uses.
__kernel void hm_moe_gu_uses_v3(__global const ulong *y_gate_ptrs,
                                __global const ulong *y_up_ptrs,
                                __global const ulong *x_ptrs,
                                __global const ulong *bases,
                                uint k, uint ff, uint up_off, uint row_bytes) {
    uint uid = get_group_id(1);
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint total = 2u * ff;
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    __local float kv[16];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (lid < 16u) kv[lid] = hm_kv4f[lid];
    __global const float *x = (__global const float *)x_ptrs[uid];
    ulong base = bases[uid];
    __global float *yg = (__global float *)y_gate_ptrs[uid];
    __global float *yu = (__global float *)y_up_ptrs[uid];
    float acc[HM_V2_RB];
    for (int r = 0; r < HM_V2_RB; r++) acc[r] = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, k - k0);
        hm_v2_load_x(xs, x, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= total) continue;
            uint grow = r0 + team;
            uint srow = (grow < total) ? grow : 0u;
            uint is_up = (srow >= ff) ? 1u : 0u;
            uint rr = is_up ? (srow - ff) : srow;
            ulong wbase = base + (is_up ? (ulong)up_off : 0ul) + (ulong)rr * (ulong)row_bytes;
            float a = hm_row_iq4_xs_tile_staged((__global const uchar *)wbase, k, k0, tile, xs, kv, dst, lane);
            if (grow < total) acc[r] += a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint grow = gid * HM_V2_TEAMS + (uint)r * stride + team;
        float v = hm_warp_sum(red, lane, team, acc[r]);
        if (lane == 0 && grow < total) {
            if (grow < ff) yg[grow] = v;
            else yu[grow - ff] = v;
        }
    }
}

__kernel void hm_moe_down_uses_v3(__global const ulong *y_ptrs,
                                  __global const ulong *x_ptrs,
                                  __global const ulong *bases,
                                  uint down_off, uint ff, uint n, uint row_bytes_down) {
    uint uid = get_group_id(1);
    uint gid = get_group_id(0);
    uint base_row = gid * 32u;
    if (base_row >= n) return;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint sub = lane >> 3;
    uint sl = lane & 7;
    uint row = base_row + team * 4u + sub;
    __global const float *xe = (__global const float *)x_ptrs[uid];
    __global const uchar *wrow = (__global const uchar *)(bases[uid] + (ulong)down_off
                                                          + (ulong)row * (ulong)row_bytes_down);
    __local float xs[HM_V2_TILE];
    __local float red[HM_V2_WG];
    float acc = 0.0f;
    for (uint k0 = 0; k0 < ff; k0 += HM_V2_TILE) {
        uint tile = min((uint)HM_V2_TILE, ff - k0);
        hm_v2_load_x(xs, xe, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nu = tile >> 6;
        uint u0 = k0 >> 6;
        for (uint ut = sl; ut < nu; ut += 8) {
            uint u = u0 + ut;
            uint g = u & 3u;
            __global const uchar *blk = wrow + (ulong)(u >> 2) * 144u;
            float d = fp16_to_f32((ushort)load_u16(blk));
            float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
            __global const uchar *sc = blk + 4;
            uint sv0, mv0, sv1, mv1;
            hm_q4k_sm(2u * g, sc, &sv0, &mv0);
            hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
            float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
            float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
            __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
            uint4 qa = qp[0];
            uint4 qb = qp[1];
            __local const float *xb = xs + (ut << 6);
            float s = 0.0f;
            s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
               + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
            s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
               + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
            s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
               + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
            s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
               + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
            acc += s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s2 = 4; s2 > 0; s2 >>= 1) {
        if (sl < s2) red[lid] += red[lid + s2];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sl == 0 && row < n) {
        __global float *yd = (__global float *)y_ptrs[uid];
        yd[row] = red[lid];
    }
}

// Expert-major grouped MoE: one grid.y slice per unique-expert job, each job
// serves up to 4 tokens that selected the same expert, reading/dequantising the
// expert weights once for all M tokens.
#define HM_MOE_MAXM 8
#define HM_MOE_GU_TILE 1024
#define HM_MOE_DN_TILE 512
static inline void hm_iq4_row_staged_m(__global const uchar *wrow, uint k0, uint tile,
                                       __local const float *xs, uint xs_stride, uint M,
                                       __local const float *kv, __local uchar *dst,
                                       uint lane, float out[HM_MOE_MAXM]) {
    uint nb = tile >> 8;
    uint seg = nb * 136u;
    uint n16 = seg >> 4;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 136u;
    for (uint c = lane; c < n16; c += HM_V2_TEAM) {
        uint4 v = *(__global const uint4 *)(src + (c << 4));
        *(__local uint4 *)(dst + (c << 4)) = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float a[HM_MOE_MAXM];
    for (int m = 0; m < HM_MOE_MAXM; m++) a[m] = 0.0f;
    uint nu = tile >> 5;
    for (uint ut = lane; ut < nu; ut += HM_V2_TEAM) {
        uint g = ut & 7u;
        uint bt = ut >> 3;
        __local const uchar *blk = dst + bt * 136u;
        uint2 hdr = *(__local const uint2 *)blk;
        uint d16 = hdr.x & 0xffffu;
        uint sh = hdr.x >> 16;
        uint sl = hdr.y;
        float d = fp16_to_f32((ushort)d16);
        uint slb = (sl >> (8u * (g >> 1))) & 0xffu;
        uint ls = ((slb >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
        __local const uint2 *qp = (__local const uint2 *)(blk + 8u + 16u * g);
        uint2 qa = qp[0];
        uint2 qb = qp[1];
        for (uint m = 0; m < M; m++) {
            __local const float *xb = xs + m * xs_stride + (ut << 5);
            float s = hm_iq4_word(qa.x, kv, xb + 0, xb + 16) + hm_iq4_word(qa.y, kv, xb + 4, xb + 20)
                    + hm_iq4_word(qb.x, kv, xb + 8, xb + 24) + hm_iq4_word(qb.y, kv, xb + 12, xb + 28);
            a[m] += dl * s;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int m = 0; m < HM_MOE_MAXM; m++) out[m] = a[m];
}

__kernel void hm_moe_gu_grouped_iq4(__global const ulong *x_ptrs,
                                    __global const ulong *base_arr,
                                    __global const ulong *yg_ptrs,
                                    __global const ulong *yu_ptrs,
                                    __global const uint *job_m,
                                    uint k, uint ff, uint up_off, uint row_bytes) {
    uint jid = get_group_id(1);
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint M = job_m[jid];
    if (M > HM_MOE_MAXM) M = HM_MOE_MAXM;
    ulong base = base_arr[jid];
    uint total = 2u * ff;
    uint stride = get_num_groups(0) * HM_V2_TEAMS;
    __local float xs[HM_MOE_MAXM * HM_MOE_GU_TILE];
    __local float red[HM_V2_WG];
    __local float kv[16];
    __local uchar lw[HM_V2_TEAMS * HM_V2_STAGE];
    __local uchar *dst = lw + team * HM_V2_STAGE;
    if (lid < 16u) kv[lid] = hm_kv4f[lid];
    float acc[HM_V2_RB][HM_MOE_MAXM];
    for (int r = 0; r < HM_V2_RB; r++)
        for (int m = 0; m < HM_MOE_MAXM; m++) acc[r][m] = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += HM_MOE_GU_TILE) {
        uint tile = min((uint)HM_MOE_GU_TILE, k - k0);
        for (uint m = 0; m < M; m++) {
            __global const float *xp = (__global const float *)x_ptrs[jid * 8u + m];
            hm_v2_load_x(xs + m * HM_MOE_GU_TILE, xp, k0, tile, lid);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_V2_RB; r++) {
            uint r0 = gid * HM_V2_TEAMS + (uint)r * stride;
            if (r0 >= total) continue;
            uint grow = r0 + team;
            uint srow = (grow < total) ? grow : 0u;
            uint is_up = (srow >= ff) ? 1u : 0u;
            uint rr = is_up ? (srow - ff) : srow;
            ulong wbase = base + (is_up ? (ulong)up_off : 0ul) + (ulong)rr * (ulong)row_bytes;
            float o[HM_MOE_MAXM];
            hm_iq4_row_staged_m((__global const uchar *)wbase, k0, tile, xs, HM_MOE_GU_TILE, M, kv, dst, lane, o);
            if (grow < total) {
                for (uint m = 0; m < M; m++) acc[r][m] += o[m];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_V2_RB; r++) {
        uint grow = gid * HM_V2_TEAMS + (uint)r * stride + team;
        for (uint m = 0; m < M; m++) {
            float v = hm_warp_sum(red, lane, team, acc[r][m]);
            if (lane == 0 && grow < total) {
                if (grow < ff) ((__global float *)yg_ptrs[jid * 8u + m])[grow] = v;
                else ((__global float *)yu_ptrs[jid * 8u + m])[grow - ff] = v;
            }
        }
    }
}

__kernel void hm_moe_down_grouped_q4k(__global const ulong *x_ptrs,
                                      __global const ulong *y_ptrs,
                                      __global const ulong *base_arr,
                                      __global const uint *job_m,
                                      uint down_off, uint ff, uint n, uint row_bytes_down) {
    uint jid = get_group_id(1);
    uint gid = get_group_id(0);
    uint base_row = gid * 32u;
    if (base_row >= n) return;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint sub = lane >> 3;
    uint sl = lane & 7;
    uint M = job_m[jid];
    if (M > HM_MOE_MAXM) M = HM_MOE_MAXM;
    ulong base = base_arr[jid];
    uint row = base_row + team * 4u + sub;
    __global const uchar *wrow = (__global const uchar *)(base + (ulong)down_off
                                                          + (ulong)row * (ulong)row_bytes_down);
    __local float xs[HM_MOE_MAXM * HM_MOE_DN_TILE];
    __local float red[HM_V2_WG];
    float acc[HM_MOE_MAXM];
    for (int m = 0; m < HM_MOE_MAXM; m++) acc[m] = 0.0f;
    for (uint k0 = 0; k0 < ff; k0 += HM_MOE_DN_TILE) {
        uint tile = min((uint)HM_MOE_DN_TILE, ff - k0);
        for (uint m = 0; m < M; m++) {
            __global const float *xe = (__global const float *)x_ptrs[jid * 8u + m];
            hm_v2_load_x(xs + m * HM_MOE_DN_TILE, xe, k0, tile, lid);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nu = tile >> 6;
        uint u0 = k0 >> 6;
        for (uint ut = sl; ut < nu; ut += 8) {
            uint u = u0 + ut;
            uint g = u & 3u;
            __global const uchar *blk = wrow + (ulong)(u >> 2) * 144u;
            float d = fp16_to_f32((ushort)load_u16(blk));
            float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
            __global const uchar *sc = blk + 4;
            uint sv0, mv0, sv1, mv1;
            hm_q4k_sm(2u * g, sc, &sv0, &mv0);
            hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
            float dl0 = d * (float)sv0, ml0 = dmin * (float)mv0;
            float dl1 = d * (float)sv1, ml1 = dmin * (float)mv1;
            __global const uint4 *qp = (__global const uint4 *)(blk + 16u + 32u * g);
            uint4 qa = qp[0];
            uint4 qb = qp[1];
            for (uint m = 0; m < M; m++) {
                __local const float *xb = xs + m * HM_MOE_DN_TILE + (ut << 6);
                float s = 0.0f;
                s += hm_q4k_lo4(qa.x, xb + 0, dl0, ml0) + hm_q4k_lo4(qa.y, xb + 4, dl0, ml0)
                   + hm_q4k_lo4(qa.z, xb + 8, dl0, ml0) + hm_q4k_lo4(qa.w, xb + 12, dl0, ml0);
                s += hm_q4k_hi4(qa.x, xb + 32, dl1, ml1) + hm_q4k_hi4(qa.y, xb + 36, dl1, ml1)
                   + hm_q4k_hi4(qa.z, xb + 40, dl1, ml1) + hm_q4k_hi4(qa.w, xb + 44, dl1, ml1);
                s += hm_q4k_lo4(qb.x, xb + 16, dl0, ml0) + hm_q4k_lo4(qb.y, xb + 20, dl0, ml0)
                   + hm_q4k_lo4(qb.z, xb + 24, dl0, ml0) + hm_q4k_lo4(qb.w, xb + 28, dl0, ml0);
                s += hm_q4k_hi4(qb.x, xb + 48, dl1, ml1) + hm_q4k_hi4(qb.y, xb + 52, dl1, ml1)
                   + hm_q4k_hi4(qb.z, xb + 56, dl1, ml1) + hm_q4k_hi4(qb.w, xb + 60, dl1, ml1);
                acc[m] += s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint m = 0; m < M; m++) {
        red[lid] = acc[m];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s2 = 4; s2 > 0; s2 >>= 1) {
            if (sl < s2) red[lid] += red[lid + s2];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (sl == 0 && row < n) {
            __global float *yd = (__global float *)y_ptrs[jid * 8u + m];
            yd[row] = red[lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Batched act + shared gate for all tokens: grid = [topk_cfg+2, m, 1].
// gu layout per token: gate(h) at 0, up(h) at topk_cfg*ff, shared gate at
// sg_off=2*topk_cfg*ff; acts shared at shared_act_off=topk_cfg*ff.
__kernel void hm_moe_act_uses_mt(__global float *acts, __global const float *gu,
                                 __global const float *mixed, __global const float *gil,
                                 __global float *g_gate, __global const uint *meta,
                                 uint n, uint ff, uint topk_cfg, uint stride,
                                 uint sg_off, uint shared_act_off) {
    uint g = get_group_id(0);
    uint tok = get_group_id(1);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    ulong base = (ulong)tok * (ulong)stride;
    uint h = meta[tok] & 0xffu;
    if (g < topk_cfg) {
        if (g < h) {
            for (uint j = lid; j < ff; j += HM_WG) {
                float gg = gu[base + (ulong)g * ff + j];
                float uu = gu[base + (ulong)(topk_cfg + g) * ff + j];
                acts[base + (ulong)g * ff + j] = round_bf16_f32(silu_f(gg) * uu);
            }
        }
    } else if (g == topk_cfg) {
        for (uint j = lid; j < ff; j += HM_WG) {
            float gg = gu[base + (ulong)sg_off + j];
            float uu = gu[base + (ulong)sg_off + ff + j];
            acts[base + (ulong)shared_act_off + j] = round_bf16_f32(silu_f(gg) * uu);
        }
    } else {
        float acc = 0.0f;
        for (uint i = lid; i < n; i += HM_WG) {
            acc += mixed[base + i] * gil[i];
        }
        float total = wg_reduce(buf, lid, acc);
        if (lid == 0) g_gate[base] = sigmoid_f(total);
    }
}

// Batched combine for all tokens: grid = [ceil(n/256), m, 1].
__kernel void hm_moe_combine_uses_mt(__global float *y, __global const float *downs,
                                     __global const float *weights, __global const float *ggate,
                                     __global const float *partial_cpu,
                                     __global const uint *meta, uint n, uint topk_cfg,
                                     uint stride, uint wstride) {
    uint tok = get_group_id(1);
    uint j = get_group_id(0) * 256u + get_local_id(0);
    if (j >= n) return;
    ulong base = (ulong)tok * (ulong)stride;
    ulong wbase = (ulong)tok * (ulong)wstride;
    uint m = meta[tok];
    uint h = m & 0xffu;
    uint use_cpu = (m >> 8) & 1u;
    float v = downs[base + (ulong)topk_cfg * n + j] * ggate[base];
    for (uint i = 0; i < h; i++) {
        v += weights[wbase + i] * downs[base + (ulong)i * n + j];
    }
    if (use_cpu) v += partial_cpu[base + j];
    y[base + j] = round_bf16_f32(v);
}

// MoE elementwise ops in one launch (grid = topk + 2 workgroups of 64):
//   gid < topk : routed act   acts[g] = bf16(silu(gu[g]) * gu[topk+g])
//   gid == topk: shared act   acts[topk] = bf16(silu(gu[2topk]) * gu[2topk+1])
//   gid == topk+1: shared gate g_gate = sigmoid(dot(mixed, gil))
__kernel void hm_moe_act_all(__global float *acts, __global const float *gu,
                             __global const float *mixed, __global const float *gil,
                             __global float *g_gate, uint ff, uint topk, uint n,
                             uint sg_off, uint shared_act_off) {
    uint g = get_group_id(0);
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    if (g < topk) {
        for (uint j = lid; j < ff; j += HM_WG) {
            float gg = gu[(ulong)g * ff + j];
            float uu = gu[(ulong)(topk + g) * ff + j];
            acts[(ulong)g * ff + j] = round_bf16_f32(silu_f(gg) * uu);
        }
    } else if (g == topk) {
        uint sg = sg_off;
        for (uint j = lid; j < ff; j += HM_WG) {
            float gg = gu[(ulong)sg + j];
            float uu = gu[(ulong)sg + ff + j];
            acts[(ulong)shared_act_off + j] = round_bf16_f32(silu_f(gg) * uu);
        }
    } else {
        float acc = 0.0f;
        for (uint i = lid; i < n; i += HM_WG) acc += mixed[i] * gil[i];
        float total = wg_reduce(buf, lid, acc);
        if (lid == 0) g_gate[0] = sigmoid_f(total);
    }
}

// Hyper-connection read with the previous block's write fused in: optionally
// applies r[c,d] = bf16(r + block_out[d] * 2*sigmoid(inject[c]/hc)) first,
// then the per-stream RMSNorm -> xn (f32) / xq (bf16). One workgroup per
// stream, vectorised float4 and 256 threads per workgroup.
__kernel void hm_gr_norm_w(__global float *xn, __global float *xq, __global float *r,
                           __global const float *gamma, __global const float *block_out,
                           __global const float *inject, uint n, uint hc, float eps, uint do_write) {
    uint c = get_group_id(0);
    if (c >= hc) return;
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local double lb[256];
    __global float *row = r + (ulong)c * n;
    __global const float *g = gamma + (ulong)c * n;
    float w = do_write ? 2.0f * sigmoid_f(inject[c] / (float)hc) : 0.0f;
    uint n4 = n >> 2;
    double ss = 0.0;
    for (uint i = lid; i < n4; i += wg) {
        float4 v = *(__global const float4 *)(row + (i << 2));
        if (do_write) {
            float4 bo = *(__global const float4 *)(block_out + (i << 2));
            v.x = round_bf16_f32(v.x + bo.x * w);
            v.y = round_bf16_f32(v.y + bo.y * w);
            v.z = round_bf16_f32(v.z + bo.z * w);
            v.w = round_bf16_f32(v.w + bo.w * w);
            *(__global float4 *)(row + (i << 2)) = v;
        }
        ss += (double)v.x * (double)v.x + (double)v.y * (double)v.y
            + (double)v.z * (double)v.z + (double)v.w * (double)v.w;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = wg / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)n + (double)eps));
    __global float *xnc = xn + (ulong)c * n;
    __global float *xqc = xq + (ulong)c * n;
    for (uint i = lid; i < n4; i += wg) {
        float4 v = *(__global const float4 *)(row + (i << 2));
        float4 gg = *(__global const float4 *)(g + (i << 2));
        float4 o;
        o.x = v.x * inv * gg.x;
        o.y = v.y * inv * gg.y;
        o.z = v.z * inv * gg.z;
        o.w = v.w * inv * gg.w;
        *(__global float4 *)(xnc + (i << 2)) = o;
        o.x = round_bf16_f32(o.x);
        o.y = round_bf16_f32(o.y);
        o.z = round_bf16_f32(o.z);
        o.w = round_bf16_f32(o.w);
        *(__global float4 *)(xqc + (i << 2)) = o;
    }
}

// Multi-token variant of hm_gr_norm_w: grid = [hc, m, 1]; `stride` is the
// per-token float stride of the workspace arena, so one launch covers the whole
// prefill/verify batch instead of one launch per token.
__kernel void hm_gr_norm_w_mt(__global float *xn, __global float *xq, __global float *r,
                              __global const float *gamma, __global const float *block_out,
                              __global const float *inject, uint n, uint hc, float eps,
                              uint do_write, uint stride) {
    uint c = get_group_id(0);
    uint tok = get_group_id(1);
    if (c >= hc) return;
    ulong base = (ulong)tok * (ulong)stride;
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local double lb[256];
    __global float *row = r + base + (ulong)c * n;
    __global const float *g = gamma + (ulong)c * n;
    __global const float *bo_row = block_out + base;
    __global const float *inj = inject + base;
    float w = do_write ? 2.0f * sigmoid_f(inj[c] / (float)hc) : 0.0f;
    uint n4 = n >> 2;
    double ss = 0.0;
    for (uint i = lid; i < n4; i += wg) {
        float4 v = *(__global const float4 *)(row + (i << 2));
        if (do_write) {
            float4 bo = *(__global const float4 *)(bo_row + (i << 2));
            v.x = round_bf16_f32(v.x + bo.x * w);
            v.y = round_bf16_f32(v.y + bo.y * w);
            v.z = round_bf16_f32(v.z + bo.z * w);
            v.w = round_bf16_f32(v.w + bo.w * w);
            *(__global float4 *)(row + (i << 2)) = v;
        }
        ss += (double)v.x * (double)v.x + (double)v.y * (double)v.y
            + (double)v.z * (double)v.z + (double)v.w * (double)v.w;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = wg / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)n + (double)eps));
    __global float *xnc = xn + base + (ulong)c * n;
    __global float *xqc = xq + base + (ulong)c * n;
    for (uint i = lid; i < n4; i += wg) {
        float4 v = *(__global const float4 *)(row + (i << 2));
        float4 gg = *(__global const float4 *)(g + (i << 2));
        float4 o;
        o.x = v.x * inv * gg.x;
        o.y = v.y * inv * gg.y;
        o.z = v.z * inv * gg.z;
        o.w = v.w * inv * gg.w;
        *(__global float4 *)(xnc + (i << 2)) = o;
        o.x = round_bf16_f32(o.x);
        o.y = round_bf16_f32(o.y);
        o.z = round_bf16_f32(o.z);
        o.w = round_bf16_f32(o.w);
        *(__global float4 *)(xqc + (i << 2)) = o;
    }
}

// Fused hyper-connection up-projection + mix: gate[c, d] = up(lo)[c*n + d]
// and mixed[d] = bf16(mean_c xn[c, d] * sigmoid(gate[c, d])). One workgroup
// covers 8 consecutive d values for all hc streams (8 warps x hc rows, one
// warp per row, all 32 lanes active). Supports Q6_K (ty=14) and Q8_0 (ty=8),
// both with K = lr = 256.
static inline float hm_row_q6_k_lane8_k256(__global const uchar *wrow, __local const float *xs, uint lane) {
    return hm_row_q6_k_lane8(wrow, 0u, 256u, xs, lane);
}

// Q8_0 K=256 row: lane owns 8 consecutive elements inside one 32-element block.
// The int8 payload starts at a 2-byte aligned offset inside the 34-byte block,
// so the 8 bytes are loaded individually (no vector loads).
static inline float hm_row_q8_0_k256_lane8(__global const uchar *wrow, __local const float *xs, uint lane) {
    uint blk = lane >> 2;
    uint sub = (lane & 3u) << 3;
    __global const uchar *p = wrow + blk * 34u;
    float d = fp16_to_f32((ushort)load_u16(p));
    __global const char *q = (__global const char *)(p + 2u + sub);
    __local const float *xp = xs + (blk << 5) + sub;
    float s = 0.0f;
    for (int i = 0; i < 8; i++) s += (float)q[i] * xp[i];
    return d * s;
}

// BF16 K=256 row: lane owns 8 consecutive elements (16 bytes).
static inline float hm_row_bf16_k256_lane8(__global const uchar *wrow, __local const float *xs, uint lane) {
    uint4 v = *(__global const uint4 *)(wrow + (ulong)lane * 16u);
    __local const float *xp = xs + (lane << 3);
    float s = 0.0f;
    s += bf16_to_f32((ushort)(v.x & 0xffffu)) * xp[0];
    s += bf16_to_f32((ushort)(v.x >> 16)) * xp[1];
    s += bf16_to_f32((ushort)(v.y & 0xffffu)) * xp[2];
    s += bf16_to_f32((ushort)(v.y >> 16)) * xp[3];
    s += bf16_to_f32((ushort)(v.z & 0xffffu)) * xp[4];
    s += bf16_to_f32((ushort)(v.z >> 16)) * xp[5];
    s += bf16_to_f32((ushort)(v.w & 0xffffu)) * xp[6];
    s += bf16_to_f32((ushort)(v.w >> 16)) * xp[7];
    return s;
}

__kernel void hm_gr_up_mix(__global float *mixed, __global const float *lo,
                           __global const uchar *w_up, __global const float *xn,
                           uint n, uint lr, uint hc, uint ty, uint row_bytes) {
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint d0 = gid * HM_V2_TEAMS;
    if (d0 >= n) return;
    uint d = d0 + team;
    __local float xs[256];
    __local float red[HM_V2_WG];
    if (lid < lr) xs[lid] = lo[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = 0.0f;
    for (uint c = 0; c < hc; c++) {
        uint row = c * n + d;
        float acc = 0.0f;
        if (d < n) {
            __global const uchar *wr = w_up + (ulong)row * (ulong)row_bytes;
            if (ty == 14u) acc = hm_row_q6_k_lane8_k256(wr, xs, lane);
            else if (ty == 30u) acc = hm_row_bf16_k256_lane8(wr, xs, lane);
            else acc = hm_row_q8_0_k256_lane8(wr, xs, lane);
        }
        float gate = hm_warp_sum(red, lane, team, acc);
        if (lane == 0 && d < n) m += xn[(ulong)c * n + d] * sigmoid_f(gate);
    }
    if (lane == 0 && d < n) mixed[d] = round_bf16_f32(m / (float)hc);
}

// GDN depthwise causal conv + SiLU + state slide (grid 0..wg(conv_c)-1) and
// the per-head gate (last group, hv <= 64 items) in one launch.
__kernel void hm_gdn_conv_gate(__global float *h, __global const float *qkv,
                               __global float *conv_state, __global const float *conv_w,
                               uint conv_c, uint dc,
                               __global float *dec, __global float *beta,
                               __global const float *alpha, __global const float *beta_raw,
                               __global const float *ssm_a, __global const float *dt, uint hv) {
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint ncg = (conv_c + HM_WG - 1) / HM_WG;
    if (gid < ncg) {
        uint c = gid * HM_WG + lid;
        if (c >= conv_c) return;
        float acc = 0.0f;
        for (uint i = 0; i + 1 < dc; i++)
            acc += conv_state[(ulong)i * conv_c + c] * conv_w[(ulong)c * dc + i];
        acc += qkv[c] * conv_w[(ulong)c * dc + (dc - 1)];
        for (uint i = 0; i + 2 < dc; i++)
            conv_state[(ulong)i * conv_c + c] = conv_state[(ulong)(i + 1) * conv_c + c];
        conv_state[(ulong)(dc - 2) * conv_c + c] = qkv[c];
        h[c] = silu_f(acc);
    } else {
        uint i = lid;
        if (i < hv) {
            float g = ssm_a[i] * softplus_f(alpha[i] + dt[i]);
            dec[i] = exp(g);
            beta[i] = sigmoid_f(beta_raw[i]);
        }
    }
}

// Multi-token GDN conv + gate: one launch loops over all M tokens in order
// inside each work-group, advancing the per-channel conv state and the
// per-head decay/beta outputs; identical arithmetic to hm_gdn_conv_gate.
__kernel void hm_gdn_conv_gate_mt(__global float *h, __global const float *qkv,
                                  __global float *conv_state, __global const float *conv_w,
                                  uint conv_c, uint dc,
                                  __global float *dec, __global float *beta,
                                  __global const float *alpha, __global const float *beta_raw,
                                  __global const float *ssm_a, __global const float *dt, uint hv,
                                  uint M, uint stride) {
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint ncg = (conv_c + HM_WG - 1) / HM_WG;
    if (gid < ncg) {
        uint c = gid * HM_WG + lid;
        if (c >= conv_c) return;
        if (dc <= 9u) {
            // The state stays in registers across all tokens (it used to be
            // read/shifted/written in global memory on every token: ~6 floats
            // x 8192 channels x 4096 tokens per layer); the weights are
            // hoisted out of the token loop. Arithmetic order is unchanged.
            float wv[8];
            uint nst = (dc > 1u) ? (dc - 1u) : 0u;
            for (uint i = 0; i < nst; i++) wv[i] = conv_w[(ulong)c * dc + i];
            float wlast = conv_w[(ulong)c * dc + (dc - 1u)];
            float st[8];
            for (uint i = 0; i < nst; i++) st[i] = conv_state[(ulong)i * conv_c + c];
            for (uint tok = 0; tok < M; tok++) {
                __global const float *qkvt = qkv + (ulong)tok * stride;
                float acc = 0.0f;
                for (uint i = 0; i + 1 < dc; i++)
                    acc += st[i] * wv[i];
                float x = qkvt[c];
                acc += x * wlast;
                for (uint i = 0; i + 2 < dc; i++)
                    st[i] = st[i + 1];
                if (nst > 0u) st[nst - 1u] = x;
                h[(ulong)tok * stride + c] = silu_f(acc);
            }
            for (uint i = 0; i < nst; i++) conv_state[(ulong)i * conv_c + c] = st[i];
        } else {
            for (uint tok = 0; tok < M; tok++) {
                __global const float *qkvt = qkv + (ulong)tok * stride;
                float acc = 0.0f;
                for (uint i = 0; i + 1 < dc; i++)
                    acc += conv_state[(ulong)i * conv_c + c] * conv_w[(ulong)c * dc + i];
                acc += qkvt[c] * conv_w[(ulong)c * dc + (dc - 1)];
                for (uint i = 0; i + 2 < dc; i++)
                    conv_state[(ulong)i * conv_c + c] = conv_state[(ulong)(i + 1) * conv_c + c];
                conv_state[(ulong)(dc - 2) * conv_c + c] = qkvt[c];
                h[(ulong)tok * stride + c] = silu_f(acc);
            }
        }
    } else {
        uint i = lid;
        if (i < hv) {
            for (uint tok = 0; tok < M; tok++) {
                __global const float *at = alpha + (ulong)tok * stride;
                __global const float *brt = beta_raw + (ulong)tok * stride;
                float g = ssm_a[i] * softplus_f(at[i] + dt[i]);
                dec[(ulong)tok * stride + i] = exp(g);
                beta[(ulong)tok * stride + i] = sigmoid_f(brt[i]);
            }
        }
    }
}

// GDN delta-rule step with inline q/k per-head L2 normalisation (replaces the
// separate hm_gdn_l2 launch; s_dim <= 256).
__kernel void hm_gdn_step2(__global float *y, __global float *state,
                           __global const float *h,
                           __global const float *dec, __global const float *beta,
                           __global const float *z, __global const float *ssm_norm,
                           float eps, uint s_dim, uint hk, uint hv, float q_scale) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint lid = get_local_id(0);
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __local float qn[256];
    __local float kn[256];
    __local float o_loc[256];
    __local double red[HM_WG];
    __local double redk[HM_WG];
    __global const float *qr = h + (ulong)kh * s_dim;
    __global const float *kr = h + (ulong)qk_dim + (ulong)kh * s_dim;
    double ssq = 0.0, ssk = 0.0;
    for (uint i = lid; i < s_dim; i += HM_WG) {
        double vq = (double)qr[i];
        double vk = (double)kr[i];
        ssq += vq * vq;
        ssk += vk * vk;
    }
    red[lid] = ssq;
    redk[lid] = ssk;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) {
            red[lid] += red[lid + s];
            redk[lid] += redk[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float invq = (float)(1.0 / sqrt(red[0] + (double)eps));
    float invk = (float)(1.0 / sqrt(redk[0] + (double)eps));
    for (uint i = lid; i < s_dim; i += HM_WG) {
        qn[i] = qr[i] * invq * q_scale;
        kn[i] = kr[i] * invk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float *vr = h + 2u * (ulong)qk_dim + (ulong)head * s_dim;
    __global float *col = state + (ulong)head * s_dim * s_dim;
    float dhead = dec[head];
    float bhead = beta[head];
    double oss = 0.0;
    for (uint j = lid; j < s_dim; j += HM_WG) {
        for (uint i = 0; i < s_dim; i++)
            col[(ulong)i * s_dim + j] *= dhead;
        float sk = 0.0f;
        for (uint i = 0; i < s_dim; i++)
            sk += col[(ulong)i * s_dim + j] * kn[i];
        float d = (vr[j] - sk) * bhead;
        float o = 0.0f;
        for (uint i = 0; i < s_dim; i++) {
            float sv = col[(ulong)i * s_dim + j] + kn[i] * d;
            col[(ulong)i * s_dim + j] = sv;
            o += sv * qn[i];
        }
        o_loc[j] = o;
        oss += (double)o * (double)o;
    }
    red[lid] = oss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(red[0] / (double)s_dim + (double)eps));
    __global float *yo = y + (ulong)head * s_dim;
    for (uint j = lid; j < s_dim; j += HM_WG) {
        float zz = sigmoid_f(z[(ulong)head * s_dim + j]);
        yo[j] = round_bf16_f32(o_loc[j] * inv * ssm_norm[j] * zz);
    }
}

static inline void hm_norm_rope_job(__global float *dst, __global const float *src,
                                    __global const float *gamma, __global const double *inv_freq,
                                    uint dim, uint stride, uint n_rot, uint pos, float eps, uint lid,
                                    __local double *lb, __local float *rowbuf,
                                    __global const float *rope_tab) {
    __global const float *row = src;
    __global float *out = dst;
    double ss = 0.0;
    for (uint d = lid; d < dim; d += HM_WG) {
        double v = (double)row[d];
        ss += v * v;
    }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) lb[lid] += lb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)dim + (double)eps));
    for (uint d = lid; d < dim; d += HM_WG)
        rowbuf[d] = row[d] * inv * gamma[d];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint hrot = n_rot >> 1;
    __global const float *cs = rope_tab ? rope_tab + (ulong)pos * (ulong)(hrot * 2u) : 0;
    for (uint i = lid; i < hrot; i += HM_WG) {
        float c, s;
        if (cs) {
            c = cs[i];
            s = cs[hrot + i];
        } else {
            double ang = (double)pos * inv_freq[i];
            c = (float)cos(ang);
            s = (float)sin(ang);
        }
        float a = rowbuf[i];
        float b = rowbuf[i + hrot];
        out[i] = a * c - b * s;
        out[i + hrot] = a * s + b * c;
    }
    for (uint d = n_rot + lid; d < dim; d += HM_WG)
        out[d] = rowbuf[d];
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Merged QSA norm+RoPE for K / Q / IQ (+ dead key at pos 0) and indexer block
// pooling: grid = nkv + nh + ikh + do_dead + do_pool workgroups.
// Precomputed RoPE cos/sin table: [n_pos][2*hrot] floats, entry pos holds
// cos(ang_i) for i < hrot then sin(ang_i). Same double-precision computation
// as the inline path so results are bit-identical, done once at load instead
// of once per normed row (the table is independent of layer/token data).
__kernel void hm_qsa_rope_table(__global float *tab, __global const double *inv_freq,
                               uint n_rot, uint n_pos) {
    uint hrot = n_rot >> 1;
    uint j = get_global_id(0);
    uint pos = j / hrot;
    uint i = j - pos * hrot;
    if (pos >= n_pos) return;
    double ang = (double)pos * inv_freq[i];
    tab[(ulong)pos * (ulong)(hrot * 2u) + i] = (float)cos(ang);
    tab[(ulong)pos * (ulong)(hrot * 2u) + hrot + i] = (float)sin(ang);
}

__kernel void hm_qsa_norm_rope_m(
    __global const float *rope_tab,
    __global float *dst_k, __global const float *src_k, __global const float *gk,
    __global float *dst_q, __global const float *src_q, __global const float *gq,
    __global float *dst_i, __global const float *src_i, __global const float *gi,
    __global float *dst_d, __global const float *src_d, __global const float *gd,
    __global const double *inv_freq,
    uint nkv, uint nh, uint ikh, uint hd, uint idim, uint n_rot, uint pos, float eps,
    uint do_dead,
    __global ushort *pooled, __global const ushort *raw_cache,
    uint block, uint block_pos, uint rblock, uint do_pool) {
    uint g = get_group_id(0);
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __local float rowbuf[256];
    if (g < nkv) {
        hm_norm_rope_job(dst_k + (ulong)g * hd, src_k + (ulong)g * hd, gk, inv_freq,
                         hd, hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh) {
        uint h = g - nkv;
        hm_norm_rope_job(dst_q + (ulong)h * hd, src_q + (ulong)h * 2u * hd, gq, inv_freq,
                         hd, 2u * hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh + ikh) {
        uint h = g - nkv - nh;
        hm_norm_rope_job(dst_i + (ulong)h * idim, src_i + (ulong)h * idim, gi, inv_freq,
                         idim, idim, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (do_dead && g == nkv + nh + ikh) {
        hm_norm_rope_job(dst_d, src_d, gd, inv_freq, idim, idim, n_rot, 0u, eps, lid, lb, rowbuf, rope_tab);
    } else if (do_pool) {
        // mean of rblock raw keys -> weighted RMSNorm -> RoPE(block_pos)
        __global const ushort *base = raw_cache + (ulong)block * rblock * idim;
        double ss = 0.0;
        for (uint d = lid; d < idim; d += HM_WG) {
            float m = 0.0f;
            for (uint i = 0; i < rblock; i++) m += bf16_to_f32(base[i * idim + d]);
            m /= (float)rblock;
            rowbuf[d] = m;
            double v = (double)m;
            ss += v * v;
        }
        lb[lid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_WG / 2; s > 0; s >>= 1) {
            if (lid < s) lb[lid] += lb[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv = (float)(1.0 / sqrt(lb[0] / (double)idim + (double)eps));
        for (uint d = lid; d < idim; d += HM_WG)
            rowbuf[d] = rowbuf[d] * inv * gd[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint hrot = n_rot >> 1;
        __global const float *cs = rope_tab ? rope_tab + (ulong)block_pos * (ulong)(hrot * 2u) : 0;
        for (uint i = lid; i < hrot; i += HM_WG) {
            float c, s;
            if (cs) {
                c = cs[i];
                s = cs[hrot + i];
            } else {
                double ang = (double)block_pos * inv_freq[i];
                c = (float)cos(ang);
                s = (float)sin(ang);
            }
            float a = rowbuf[i];
            float b = rowbuf[i + hrot];
            rowbuf[i] = a * c - b * s;
            rowbuf[i + hrot] = a * s + b * c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __global ushort *out = pooled + (ulong)block * idim;
        for (uint d = lid; d < idim; d += HM_WG) out[d] = (ushort)(as_uint(round_bf16_f32(rowbuf[d])) >> 16);
    }
}

// Batched hm_qsa_norm_rope_m for a prefill chunk: grid = [nkv + nh + ikh + 1, m],
// group (g, b) runs job g for the token at position pos0 + b. K rows live in
// the cache (pos * nkv * hd), Q / IQ rows in the per-token slot workspace
// (`stride` floats apart). Job nkv + nh + ikh is the dead key (pos 0 only) or
// the indexer block pool (when the token completes a block), as per-token.
__kernel void hm_qsa_norm_rope_mt(
    __global const float *rope_tab,
    __global float *k_cache, __global const float *gk,
    __global float *dst_q, __global const float *src_q, __global const float *gq,
    __global float *dst_i, __global const float *gi,
    __global float *dead, __global const float *src_d, __global const float *gd,
    __global const double *inv_freq,
    uint nkv, uint nh, uint ikh, uint hd, uint idim, uint n_rot, uint pos0, float eps,
    __global ushort *pooled, __global const ushort *raw_cache, uint rblock, uint stride) {
    uint g = get_group_id(0);
    uint b = get_group_id(1);
    uint pos = pos0 + b;
    uint n_kv = pos + 1u;
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __local float rowbuf[256];
    if (g < nkv) {
        __global float *kslot = k_cache + (ulong)pos * nkv * hd;
        hm_norm_rope_job(kslot + (ulong)g * hd, kslot + (ulong)g * hd, gk, inv_freq,
                         hd, hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh) {
        uint h = g - nkv;
        hm_norm_rope_job(dst_q + (ulong)b * stride + (ulong)h * hd,
                         src_q + (ulong)b * stride + (ulong)h * 2u * hd, gq, inv_freq,
                         hd, 2u * hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh + ikh) {
        uint h = g - nkv - nh;
        hm_norm_rope_job(dst_i + (ulong)b * stride + (ulong)h * idim,
                         dst_i + (ulong)b * stride + (ulong)h * idim, gi, inv_freq,
                         idim, idim, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (pos == 0u) {
        hm_norm_rope_job(dead, src_d, gd, inv_freq, idim, idim, n_rot, 0u, eps, lid, lb, rowbuf, rope_tab);
    } else if (n_kv % rblock == 0u) {
        // mean of rblock raw keys -> weighted RMSNorm -> RoPE(block_pos)
        uint block = n_kv / rblock - 1u;
        uint block_pos = block * rblock;
        __global const ushort *base = raw_cache + (ulong)block * rblock * idim;
        double ss = 0.0;
        for (uint d = lid; d < idim; d += HM_WG) {
            float m = 0.0f;
            for (uint i = 0; i < rblock; i++) m += bf16_to_f32(base[i * idim + d]);
            m /= (float)rblock;
            rowbuf[d] = m;
            double v = (double)m;
            ss += v * v;
        }
        lb[lid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_WG / 2; s > 0; s >>= 1) {
            if (lid < s) lb[lid] += lb[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv = (float)(1.0 / sqrt(lb[0] / (double)idim + (double)eps));
        for (uint d = lid; d < idim; d += HM_WG)
            rowbuf[d] = rowbuf[d] * inv * gd[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint hrot = n_rot >> 1;
        __global const float *cs = rope_tab ? rope_tab + (ulong)block_pos * (ulong)(hrot * 2u) : 0;
        for (uint i = lid; i < hrot; i += HM_WG) {
            float c, s;
            if (cs) {
                c = cs[i];
                s = cs[hrot + i];
            } else {
                double ang = (double)block_pos * inv_freq[i];
                c = (float)cos(ang);
                s = (float)sin(ang);
            }
            float a = rowbuf[i];
            float bq = rowbuf[i + hrot];
            rowbuf[i] = a * c - bq * s;
            rowbuf[i + hrot] = a * s + bq * c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __global ushort *out = pooled + (ulong)block * idim;
        for (uint d = lid; d < idim; d += HM_WG) out[d] = (ushort)(as_uint(round_bf16_f32(rowbuf[d])) >> 16);
    }
}

// GDN delta-rule step v3 (generic s_dim): 256-thread workgroup per v-head
// (128 columns x 2 i-halves), q/k L2 normalisation inline.
__kernel void hm_gdn_step3_gen(__global float *y, __global float *state,
                           __global const float *h,
                           __global const float *dec, __global const float *beta,
                           __global const float *z, __global const float *ssm_norm,
                           float eps, uint s_dim, uint hk, uint hv, float q_scale) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint lid = get_local_id(0);
    uint j = lid & 127u;
    uint h2 = lid >> 7;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __local float qn[128];
    __local float kn[128];
    __local float part[256];
    __local double red[256];
    __local double redk[256];
    double sq = 0.0, sk2 = 0.0;
    if (lid < s_dim) {
        double vq = (double)h[(ulong)kh * s_dim + lid];
        double vk = (double)h[(ulong)qk_dim + (ulong)kh * s_dim + lid];
        sq = vq * vq;
        sk2 = vk * vk;
    }
    red[lid] = sq;
    redk[lid] = sk2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            red[lid] += red[lid + s];
            redk[lid] += redk[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float invq = (float)(1.0 / sqrt(red[0] + (double)eps));
    float invk = (float)(1.0 / sqrt(redk[0] + (double)eps));
    if (lid < s_dim) {
        qn[lid] = h[(ulong)kh * s_dim + lid] * invq * q_scale;
        kn[lid] = h[(ulong)qk_dim + (ulong)kh * s_dim + lid] * invk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global float *col = state + (ulong)head * s_dim * s_dim;
    __global const float *vr = h + 2u * (ulong)qk_dim + (ulong)head * s_dim;
    float dec_h = dec[head];
    float beta_h = beta[head];
    uint i0 = h2 * 64u;
    uint i1 = i0 + 64u;
    if (i1 > s_dim) i1 = s_dim;
    float sk = 0.0f;
    for (uint i = i0; i < i1; i++) {
        float sv = col[(ulong)i * s_dim + j] * dec_h;
        col[(ulong)i * s_dim + j] = sv;
        sk += sv * kn[i];
    }
    part[lid] = sk;
    barrier(CLK_LOCAL_MEM_FENCE);
    float skj = part[j] + part[128u + j];
    float d = (vr[j] - skj) * beta_h;
    float o = 0.0f;
    for (uint i = i0; i < i1; i++) {
        float sv = col[(ulong)i * s_dim + j] + kn[i] * d;
        col[(ulong)i * s_dim + j] = sv;
        o += sv * qn[i];
    }
    part[lid] = o;
    barrier(CLK_LOCAL_MEM_FENCE);
    float oj = part[j] + part[128u + j];
    red[lid] = (h2 == 0) ? ((double)oj * (double)oj) : 0.0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(red[0] / (double)s_dim + (double)eps));
    if (h2 == 0 && j < s_dim) {
        float zz = sigmoid_f(z[(ulong)head * s_dim + j]);
        y[(ulong)head * s_dim + j] = round_bf16_f32(oj * inv * ssm_norm[j] * zz);
    }
}

// GDN delta-rule step v4 (s_dim == 128): 512-thread workgroup per v-head
// (128 columns x 4 i-quarters of 32 rows). Each thread loads its 32 state
// values once into registers, computes both partial dot products and writes
// the updated state back once (half the state memory traffic of v3).
__kernel void hm_gdn_step3(__global float *y, __global float *state,
                           __global const float *h,
                           __global const float *dec, __global const float *beta,
                           __global const float *z, __global const float *ssm_norm,
                           float eps, uint s_dim, uint hk, uint hv, float q_scale) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint lid = get_local_id(0);
    uint j = lid & 127u;
    uint q = lid >> 7;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __local float qn[128];
    __local float kn[128];
    __local float part[512];
    __local double red[128];
    __local double redk[128];
    if (lid < 128u) {
        double vq = (double)h[(ulong)kh * s_dim + lid];
        double vk = (double)h[(ulong)qk_dim + (ulong)kh * s_dim + lid];
        red[lid] = vq * vq;
        redk[lid] = vk * vk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64; s > 0; s >>= 1) {
        if (lid < s) {
            red[lid] += red[lid + s];
            redk[lid] += redk[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float invq = (float)(1.0 / sqrt(red[0] + (double)eps));
    float invk = (float)(1.0 / sqrt(redk[0] + (double)eps));
    if (lid < 128u) {
        qn[lid] = h[(ulong)kh * s_dim + lid] * invq * q_scale;
        kn[lid] = h[(ulong)qk_dim + (ulong)kh * s_dim + lid] * invk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global float *col = state + (ulong)head * 128u * 128u;
    __global const float *vr = h + 2u * (ulong)qk_dim + (ulong)head * 128u;
    float dec_h = dec[head];
    float beta_h = beta[head];
    uint i0 = q * 32u;
    float sv[32];
    float sk = 0.0f;
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) {
        uint i = i0 + (uint)ii;
        float v = col[(ulong)i * 128u + j] * dec_h;
        sv[ii] = v;
        sk += v * kn[i];
    }
    part[lid] = sk;
    barrier(CLK_LOCAL_MEM_FENCE);
    float skj = (part[j] + part[128u + j]) + (part[256u + j] + part[384u + j]);
    float d = (vr[j] - skj) * beta_h;
    float o = 0.0f;
    #pragma unroll
    for (int ii = 0; ii < 32; ii++) {
        uint i = i0 + (uint)ii;
        float nv = sv[ii] + kn[i] * d;
        col[(ulong)i * 128u + j] = nv;
        o += nv * qn[i];
    }
    part[lid] = o;
    barrier(CLK_LOCAL_MEM_FENCE);
    float oj = (part[j] + part[128u + j]) + (part[256u + j] + part[384u + j]);
    if (q == 0) red[lid] = (double)oj * (double)oj;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = (float)(1.0 / sqrt(red[0] / (double)s_dim + (double)eps));
    if (q == 0) {
        float zz = sigmoid_f(z[(ulong)head * s_dim + j]);
        y[(ulong)head * s_dim + j] = round_bf16_f32(oj * inv * ssm_norm[j] * zz);
    }
}

// Multi-token GDN delta-rule step (s_dim=128 fast path): each head work-group
// loops over the chunk tokens in order, advancing its own recurrent state.
__kernel void hm_gdn_step3_mt(__global float *y, __global float *state,
                              __global const float *h,
                              __global const float *dec, __global const float *beta,
                              __global const float *z, __global const float *ssm_norm,
                              float eps, uint s_dim, uint hk, uint hv, float q_scale,
                              uint M, uint stride) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint lid = get_local_id(0);
    uint j = lid & 127u;
    uint q = lid >> 7;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __local float qn[128];
    __local float kn[128];
    __local float part[512];
    __local double red[128];
    __local double redk[128];
    __global float *col = state + (ulong)head * 128u * 128u;
    for (uint tok = 0; tok < M; tok++) {
        __global const float *ht = h + (ulong)tok * stride;
        __global const float *dect = dec + (ulong)tok * stride;
        __global const float *betat = beta + (ulong)tok * stride;
        __global const float *zt = z + (ulong)tok * stride;
        __global float *yt = y + (ulong)tok * stride;
        if (lid < 128u) {
            double vq = (double)ht[(ulong)kh * s_dim + lid];
            double vk = (double)ht[(ulong)qk_dim + (ulong)kh * s_dim + lid];
            red[lid] = vq * vq;
            redk[lid] = vk * vk;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64; s > 0; s >>= 1) {
            if (lid < s) {
                red[lid] += red[lid + s];
                redk[lid] += redk[lid + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float invq = (float)(1.0 / sqrt(red[0] + (double)eps));
        float invk = (float)(1.0 / sqrt(redk[0] + (double)eps));
        if (lid < 128u) {
            qn[lid] = ht[(ulong)kh * s_dim + lid] * invq * q_scale;
            kn[lid] = ht[(ulong)qk_dim + (ulong)kh * s_dim + lid] * invk;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float *vr = ht + 2u * (ulong)qk_dim + (ulong)head * 128u;
        float dec_h = dect[head];
        float beta_h = betat[head];
        uint i0 = q * 32u;
        float sv[32];
        float sk = 0.0f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) {
            uint i = i0 + (uint)ii;
            float v = col[(ulong)i * 128u + j] * dec_h;
            sv[ii] = v;
            sk += v * kn[i];
        }
        part[lid] = sk;
        barrier(CLK_LOCAL_MEM_FENCE);
        float skj = (part[j] + part[128u + j]) + (part[256u + j] + part[384u + j]);
        float d = (vr[j] - skj) * beta_h;
        float o = 0.0f;
        #pragma unroll
        for (int ii = 0; ii < 32; ii++) {
            uint i = i0 + (uint)ii;
            float nv = sv[ii] + kn[i] * d;
            col[(ulong)i * 128u + j] = nv;
            o += nv * qn[i];
        }
        part[lid] = o;
        barrier(CLK_LOCAL_MEM_FENCE);
        float oj = (part[j] + part[128u + j]) + (part[256u + j] + part[384u + j]);
        if (q == 0) red[lid] = (double)oj * (double)oj;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64; s > 0; s >>= 1) {
            if (lid < s) red[lid] += red[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv = (float)(1.0 / sqrt(red[0] / (double)s_dim + (double)eps));
        if (q == 0) {
            float zz = sigmoid_f(zt[(ulong)head * s_dim + j]);
            yt[(ulong)head * s_dim + j] = round_bf16_f32(oj * inv * ssm_norm[j] * zz);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Multi-token GDN recurrence in three launches, bit-identical to
// hm_gdn_step3_mt (same terms, same summation order, same double trees) but
// with no work-group barrier on the token path: the ~17 barriers per token of
// hm_gdn_step3_mt cost far more than its arithmetic.
//  hm_gdn_qk_norm_mt   q, k RMS norms, parallel over tokens (in place in h)
//  hm_gdn_step5_mt     the recurrence: state rows in registers; the only
//                      communication is a 16-item SLM exchange inside one
//                      sub-group (no dependency between sub-groups)
//  hm_gdn_out_norm_mt  output RMS norm + gate, parallel over tokens
// The 128-item double trees are evaluated in the step3 order: lanes 0-7 own
// elements w + 8k, which keeps the s = 64..8 steps inside a lane, and the
// s = 4, 2, 1 steps are repeated by every lane from the exchanged partials.
#define HM_GDN_SG 16

__attribute__((intel_reqd_sub_group_size(HM_GDN_SG)))
__kernel void hm_gdn_qk_norm_mt(__global float *h, float eps, uint qk_dim, uint hk,
                                float q_scale, uint M, uint stride) {
    uint tok = get_group_id(0);
    uint kh = get_sub_group_id();
    if (kh >= hk) return;
    uint w = get_sub_group_local_id();
    // Lanes 0-7 own q elements w + 8k, lanes 8-15 the k elements.
    uint hf = w >> 3;
    uint ww = w & 7u;
    __global float *row = h + (ulong)tok * stride + (ulong)hf * qk_dim + (ulong)kh * 128u;
    __local double lex[32][2][8];
    float v[16];
    double e[16];
    #pragma unroll
    for (uint k = 0; k < 16u; k++) {
        v[k] = row[ww + 8u * k];
        e[k] = (double)v[k] * (double)v[k];
    }
    #pragma unroll
    for (uint k = 0; k < 8u; k++) e[k] = e[k] + e[k + 8u];
    #pragma unroll
    for (uint k = 0; k < 4u; k++) e[k] = e[k] + e[k + 4u];
    lex[kh][hf][ww] = (e[0] + e[2]) + (e[1] + e[3]);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    double t[8];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) t[k] = lex[kh][hf][k];
    double sum = ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]));
    float inv = (float)(1.0 / sqrt(sum + (double)eps));
    float scale = (hf == 0u) ? q_scale : 1.0f;
    #pragma unroll
    for (uint k = 0; k < 16u; k++) row[ww + 8u * k] = v[k] * inv * scale;
}

__attribute__((intel_reqd_sub_group_size(HM_GDN_SG)))
__kernel void hm_gdn_out_norm_mt(__global float *y, __global const float *z,
                                 __global const float *ssm_norm, float eps, uint s_dim,
                                 uint hv, uint M, uint stride) {
    uint tok = get_group_id(0);
    uint sg = get_sub_group_id();
    uint w = get_sub_group_local_id();
    // Lanes 0-7 take head g*32 + sg, lanes 8-15 head g*32 + 16 + sg.
    uint hf = w >> 3;
    uint ww = w & 7u;
    uint head = get_group_id(1) * 32u + sg + hf * 16u;
    bool act = head < hv;
    __global float *row = y + (ulong)tok * stride + (ulong)head * s_dim;
    __local double lex[16][2][8];
    float o[16];
    double e[16];
    #pragma unroll
    for (uint k = 0; k < 16u; k++) {
        o[k] = act ? row[ww + 8u * k] : 0.0f;
        e[k] = (double)o[k] * (double)o[k];
    }
    #pragma unroll
    for (uint k = 0; k < 8u; k++) e[k] = e[k] + e[k + 8u];
    #pragma unroll
    for (uint k = 0; k < 4u; k++) e[k] = e[k] + e[k + 4u];
    lex[sg][hf][ww] = (e[0] + e[2]) + (e[1] + e[3]);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    double t[8];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) t[k] = lex[sg][hf][k];
    double sum = ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]));
    float inv = (float)(1.0 / sqrt(sum / (double)s_dim + (double)eps));
    if (!act) return;
    #pragma unroll
    for (uint k = 0; k < 16u; k++) {
        uint j = ww + 8u * k;
        float zz = sigmoid_f(z[(ulong)tok * stride + (ulong)head * s_dim + j]);
        row[j] = round_bf16_f32(o[k] * inv * ssm_norm[j] * zz);
    }
}

__attribute__((intel_reqd_sub_group_size(HM_GDN_SG)))
__kernel void hm_gdn_step5_mt(__global float *y, __global float *state, __global const float *h,
                              __global const float *dec, __global const float *beta,
                              uint s_dim, uint hk, uint hv, uint M, uint stride) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint sg = get_sub_group_id();
    uint w = get_sub_group_local_id();
    uint c = w >> 2;     // state column (4 per sub-group)
    uint r = w & 3u;     // row group 32r .. 32r+31 (hm_gdn_step3_mt's teams)
    uint col = sg * 4u + c;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __global float *colp = state + ((ulong)head * 128u) * 128u + col;
    float s[32];
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) s[ii] = colp[(ulong)(r * 32u + ii) * 128u];
    for (uint tok = 0; tok < M; tok++) {
        // The resident sub-groups move through the tokens in lockstep, so a
        // load latency that is not covered is paid once per token by the whole
        // GPU: warm the caches with the next token's rows (results unused; the
        // volatile loads cannot be dropped) and issue every operand of the
        // current token before the first arithmetic.
        if (tok + 1u < M) {
            __global const volatile float *hn = h + (ulong)(tok + 1u) * stride + (ulong)kh * 128u;
            // One line per lane (the four row-group lanes cover the rows).
            uint wl = (w & 3u) * 16u;
            float warm = hn[wl];
            warm += hn[wl + 64u];
            warm += hn[qk_dim + wl];
            warm += hn[qk_dim + wl + 64u];
            warm += *(const __global volatile float *)(dec + (ulong)(tok + 1u) * stride + head);
            warm += *(const __global volatile float *)(beta + (ulong)(tok + 1u) * stride + head);
            if (warm == 1.0e37f) y[0] = warm;
        }
        __global const float *ht = h + (ulong)tok * stride;
        __global const float *krow = ht + qk_dim + (ulong)kh * 128u + r * 32u;
        __global const float *qrow = ht + (ulong)kh * 128u + r * 32u;
        float dec_h = dec[(ulong)tok * stride + head];
        float beta_h = beta[(ulong)tok * stride + head];
        float vj = ht[2u * (ulong)qk_dim + (ulong)head * s_dim + col];
        float4 kn4[8];
        float sv[32];
        float sk = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) kn4[g] = *(__global const float4 *)(krow + g * 4u);
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                float v = s[g * 4u + q] * dec_h;
                sv[g * 4u + q] = v;
                sk += v * kn4[g][q];
            }
        }
        // Sum the 4 row-group lanes (r = 0..3 of this column group) in the
        // exact order (r0+r1)+(r2+r3) of hm_gdn_step3_mt's SLM exchange, using
        // subgroup shuffles so the token loop needs no SLM access or barrier.
        float sk1 = sub_group_shuffle_xor(sk, 1u);
        float ska = sk + sk1;
        float skj = ska + sub_group_shuffle_xor(ska, 2u);
        float d = (vj - skj) * beta_h;
        float o = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            float4 q4 = *(__global const float4 *)(qrow + g * 4u);
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                uint ii = g * 4u + q;
                float nv = sv[ii] + kn4[g][q] * d;
                s[ii] = nv;
                o += nv * q4[q];
            }
        }
        float o1 = sub_group_shuffle_xor(o, 1u);
        float oa = o + o1;
        float oj = oa + sub_group_shuffle_xor(oa, 2u);
        y[(ulong)tok * stride + (ulong)head * s_dim + col] = oj;
    }
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) colp[(ulong)(r * 32u + ii) * 128u] = s[ii];
}

__kernel void hm_gdn_step5_split_mt(__global float *y, __global float *state, __global const float *h,
                                    __global const float *dec, __global const float *beta,
                                    uint s_dim, uint hk, uint hv, uint M, uint stride, uint nsplit) {
    uint gid = get_group_id(0);
    uint head = gid / nsplit;
    if (head >= hv) return;
    uint sg = get_sub_group_id();
    uint w = get_sub_group_local_id();
    uint c = w >> 2;     // state column (4 per sub-group)
    uint r = w & 3u;     // row group 32r .. 32r+31 (hm_gdn_step3_mt's teams)
    uint col = (gid % nsplit) * (128u / nsplit) + sg * 4u + c;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __global float *colp = state + ((ulong)head * 128u) * 128u + col;
    float s[32];
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) s[ii] = colp[(ulong)(r * 32u + ii) * 128u];
    for (uint tok = 0; tok < M; tok++) {
        // The resident sub-groups move through the tokens in lockstep, so a
        // load latency that is not covered is paid once per token by the whole
        // GPU: warm the caches with the next token's rows (results unused; the
        // volatile loads cannot be dropped) and issue every operand of the
        // current token before the first arithmetic.
        if (tok + 1u < M) {
            __global const volatile float *hn = h + (ulong)(tok + 1u) * stride + (ulong)kh * 128u;
            // One line per lane (the four row-group lanes cover the rows).
            uint wl = (w & 3u) * 16u;
            float warm = hn[wl];
            warm += hn[wl + 64u];
            warm += hn[qk_dim + wl];
            warm += hn[qk_dim + wl + 64u];
            warm += *(const __global volatile float *)(dec + (ulong)(tok + 1u) * stride + head);
            warm += *(const __global volatile float *)(beta + (ulong)(tok + 1u) * stride + head);
            if (warm == 1.0e37f) y[0] = warm;
        }
        __global const float *ht = h + (ulong)tok * stride;
        __global const float *krow = ht + qk_dim + (ulong)kh * 128u + r * 32u;
        __global const float *qrow = ht + (ulong)kh * 128u + r * 32u;
        float dec_h = dec[(ulong)tok * stride + head];
        float beta_h = beta[(ulong)tok * stride + head];
        float vj = ht[2u * (ulong)qk_dim + (ulong)head * s_dim + col];
        float4 kn4[8];
        float sv[32];
        float sk = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) kn4[g] = *(__global const float4 *)(krow + g * 4u);
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                float v = s[g * 4u + q] * dec_h;
                sv[g * 4u + q] = v;
                sk += v * kn4[g][q];
            }
        }
        // Sum the 4 row-group lanes (r = 0..3 of this column group) in the
        // exact order (r0+r1)+(r2+r3) of hm_gdn_step3_mt's SLM exchange, using
        // subgroup shuffles so the token loop needs no SLM access or barrier.
        float sk1 = sub_group_shuffle_xor(sk, 1u);
        float ska = sk + sk1;
        float skj = ska + sub_group_shuffle_xor(ska, 2u);
        float d = (vj - skj) * beta_h;
        float o = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            float4 q4 = *(__global const float4 *)(qrow + g * 4u);
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                uint ii = g * 4u + q;
                float nv = sv[ii] + kn4[g][q] * d;
                s[ii] = nv;
                o += nv * q4[q];
            }
        }
        float o1 = sub_group_shuffle_xor(o, 1u);
        float oa = o + o1;
        float oj = oa + sub_group_shuffle_xor(oa, 2u);
        y[(ulong)tok * stride + (ulong)head * s_dim + col] = oj;
    }
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) colp[(ulong)(r * 32u + ii) * 128u] = s[ii];
}

__attribute__((intel_reqd_sub_group_size(HM_GDN_SG)))
__kernel void hm_gdn_step5_slm_mt(__global float *y, __global float *state, __global const float *h,
                              __global const float *dec, __global const float *beta,
                              uint s_dim, uint hk, uint hv, uint M, uint stride) {
    uint head = get_group_id(0);
    if (head >= hv) return;
    uint sg = get_sub_group_id();
    uint w = get_sub_group_local_id();
    uint c = w >> 2;     // state column (4 per sub-group)
    uint r = w & 3u;     // row group 32r .. 32r+31 (hm_gdn_step3_mt's teams)
    uint col = sg * 4u + c;
    uint kh = head % hk;
    uint qk_dim = hk * s_dim;
    __global float *colp = state + ((ulong)head * 128u) * 128u + col;
    __local float sc0[32][16];
    __local float sc1[32][16];
    float s[32];
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) s[ii] = colp[(ulong)(r * 32u + ii) * 128u];
    for (uint tok = 0; tok < M; tok++) {
        // The resident sub-groups move through the tokens in lockstep, so a
        // load latency that is not covered is paid once per token by the whole
        // GPU: warm the caches with the next token's rows (results unused; the
        // volatile loads cannot be dropped) and issue every operand of the
        // current token before the first arithmetic.
        if (tok + 1u < M) {
            __global const volatile float *hn = h + (ulong)(tok + 1u) * stride + (ulong)kh * 128u;
            // One line per lane (the four row-group lanes cover the rows).
            uint wl = (w & 3u) * 16u;
            float warm = hn[wl];
            warm += hn[wl + 64u];
            warm += hn[qk_dim + wl];
            warm += hn[qk_dim + wl + 64u];
            warm += *(const __global volatile float *)(dec + (ulong)(tok + 1u) * stride + head);
            warm += *(const __global volatile float *)(beta + (ulong)(tok + 1u) * stride + head);
            if (warm == 1.0e37f) y[0] = warm;
        }
        __global const float *ht = h + (ulong)tok * stride;
        __global const float *krow = ht + qk_dim + (ulong)kh * 128u + r * 32u;
        __global const float *qrow = ht + (ulong)kh * 128u + r * 32u;
        float dec_h = dec[(ulong)tok * stride + head];
        float beta_h = beta[(ulong)tok * stride + head];
        float vj = ht[2u * (ulong)qk_dim + (ulong)head * s_dim + col];
        float4 kn4[8];
        float sv[32];
        float sk = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) kn4[g] = *(__global const float4 *)(krow + g * 4u);
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                float v = s[g * 4u + q] * dec_h;
                sv[g * 4u + q] = v;
                sk += v * kn4[g][q];
            }
        }
        sc0[sg][w] = sk;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float4 p = *(__local float4 *)&sc0[sg][c * 4u];
        float skj = (p.x + p.y) + (p.z + p.w);
        float d = (vj - skj) * beta_h;
        float o = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8u; g++) {
            float4 q4 = *(__global const float4 *)(qrow + g * 4u);
            #pragma unroll
            for (uint q = 0; q < 4u; q++) {
                uint ii = g * 4u + q;
                float nv = sv[ii] + kn4[g][q] * d;
                s[ii] = nv;
                o += nv * q4[q];
            }
        }
        sc1[sg][w] = o;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float4 p2 = *(__local float4 *)&sc1[sg][c * 4u];
        float oj = (p2.x + p2.y) + (p2.z + p2.w);
        y[(ulong)tok * stride + (ulong)head * s_dim + col] = oj;
    }
    #pragma unroll
    for (uint ii = 0; ii < 32u; ii++) colp[(ulong)(r * 32u + ii) * 128u] = s[ii];
}

// MoE combine v2: shared*g_gate + sum_{i<topk} w[i]*downs[i] (+ CPU partial
// of the non-resident experts already weighted by their routing weights).
// Decode combine with the 8 routing weights passed as kernel arguments
// (skips the per-layer weights H2D copy + barrier).
__kernel void hm_moe_combine_v2_args(__global float *y, __global const float *downs,
                                     __global const float *ggate,
                                     __global const float *partial_cpu, uint n, uint topk,
                                     uint use_cpu,
                                     float w0, float w1, float w2, float w3,
                                     float w4, float w5, float w6, float w7) {
    uint j = get_global_id(0);
    if (j >= n) return;
    float w[8];
    w[0] = w0; w[1] = w1; w[2] = w2; w[3] = w3;
    w[4] = w4; w[5] = w5; w[6] = w6; w[7] = w7;
    float v = downs[(ulong)topk * n + j] * ggate[0];
    for (uint i = 0; i < topk; i++)
        v += w[i] * downs[(ulong)i * n + j];
    if (use_cpu) v += partial_cpu[j];
    y[j] = round_bf16_f32(v);
}

// Multi-token verify combine: one launch for all m tokens of a verify window.
// y/downs/ggate/partial_cpu are the token-0 workspace pointers; token b lives
// at + b*stride floats. Per-token h, use_cpu and routing weights come from
// device arrays (h[b], use_cpu[b], weights[b*8 + i]); the shared row of token
// b is downs[h[b]*n .. ) (per-token h offset, unlike the fixed topk_cfg*n row
// of hm_moe_combine_uses_mt).
__kernel void hm_moe_combine_v2_mt(__global float *y, __global const float *downs,
                                   __global const float *ggate,
                                   __global const float *partial_cpu,
                                   __global const uint *hs, __global const uint *use_cpu,
                                   __global const float *weights,
                                   uint n, uint m, uint stride) {
    uint b = get_group_id(0);
    if (b >= m) return;
    uint j = get_group_id(1) * get_local_size(0) + get_local_id(0);
    if (j >= n) return;
    ulong off = (ulong)b * (ulong)stride;
    __global const float *db = downs + off;
    __global const float *gb = ggate + off;
    uint h = hs[b];
    float v = db[(ulong)h * n + j] * gb[0];
    for (uint i = 0; i < h; i++)
        v += weights[b * 8u + i] * db[(ulong)i * n + j];
    if (use_cpu[b]) v += partial_cpu[off + j];
    y[off + j] = round_bf16_f32(v);
}

__kernel void hm_moe_combine_v2(__global float *y, __global const float *downs,
                                __global const float *weights, __global const float *ggate,
                                __global const float *partial_cpu, uint n, uint topk, uint use_cpu) {
    uint j = get_global_id(0);
    if (j >= n) return;
    float v = downs[(ulong)topk * n + j] * ggate[0];
    for (uint i = 0; i < topk; i++)
        v += weights[i] * downs[(ulong)i * n + j];
    if (use_cpu) v += partial_cpu[j];
    y[j] = round_bf16_f32(v);
}

// ================================================================ Prefill multi-token GEMV
// Process up to HM_MT_MAXM token activations in one launch so each weight row
// is read from memory once and dotted against all tokens (GEMM M<=4).
// x layout: x[m] at x + m*x_stride (floats); y layout: y[m] at y + m*y_stride.
// Same flags as v2: bit0 = round output to bf16, bit1 = bf16(silu(v*aux)).
// Grid: ceil(N / (HM_MT_TEAMS * HM_MT_RB)) workgroups, 256 threads each.
#define HM_MT_MAXM 8
#define HM_MT_TILE 1024
#define HM_MT_RB 2
#define HM_MT_WG 256
#define HM_MT_TEAMS 8
#define HM_MT_STAGE 1152

static inline void hm_mt_load_x(__local float *xs, __global const float *x, uint x_stride,
                                uint M, uint k0, uint tile, uint lid) {
    uint n4 = tile >> 2;
    for (int m = 0; m < HM_MT_MAXM; m++) {
        if ((uint)m >= M) break;
        __global const float *xm = x + (ulong)m * x_stride;
        __local float *xsm = xs + m * HM_MT_TILE;
        for (uint i = lid; i < n4; i += HM_MT_WG) {
            float4 v = *(__global const float4 *)(xm + k0 + (i << 2));
            xsm[(i << 2) + 0] = v.x;
            xsm[(i << 2) + 1] = v.y;
            xsm[(i << 2) + 2] = v.z;
            xsm[(i << 2) + 3] = v.w;
        }
    }
}

static inline void hm_mt_store(__local float *red, uint lane, uint team,
                               __global float *y, uint m, uint row, uint N,
                               uint y_stride, float acc, uint flags, float aux) {
    float v = hm_warp_sum(red, lane, team, acc);
    if (lane == 0 && row < N) {
        if (flags & 2u) v = round_bf16_f32(silu_f(v * aux));
        if (flags & 1u) v = round_bf16_f32(v);
        y[(ulong)m * y_stride + row] = v;
    }
}

// ---------------------------------------------------------------- BF16 mt
// Grid: [row_groups, ceil(M / HM_MT_MAXM), 1]. Each grid.y slice owns up to
// HM_MT_MAXM consecutive tokens; launching all slices together lets the slices
// of the same row group hit the same weight bytes in L2 instead of re-reading
// the matrix once per 8-token launch.
__kernel void hm_gemv_bf16_mt(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint tok0 = get_group_id(1) * HM_MT_MAXM;
    if (tok0 >= M) return;
    uint Mt = min((uint)HM_MT_MAXM, M - tok0);
    x += (ulong)tok0 * x_stride;
    y += (ulong)tok0 * y_stride;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float xs[HM_MT_MAXM * HM_MT_TILE];
    __local float red[HM_MT_WG];
    float acc[HM_MT_RB][HM_MT_MAXM];
    for (int r = 0; r < HM_MT_RB; r++)
        for (int m = 0; m < HM_MT_MAXM; m++) acc[r][m] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_MT_TILE) {
        uint tile = min((uint)HM_MT_TILE, K - k0);
        hm_mt_load_x(xs, x, x_stride, Mt, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_MT_RB; r++) {
            uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
            if (r0 >= N) continue;
            uint row = r0 + team;
            if (row < N) {
                __global const uint4 *wr = (__global const uint4 *)(w + (ulong)row * (ulong)K * 2u);
                uint u_per_tile = tile >> 3;
                uint u0 = k0 >> 3;
                float a[HM_MT_MAXM];
                for (int m = 0; m < HM_MT_MAXM; m++) a[m] = 0.0f;
                for (uint ut = lane; ut < u_per_tile; ut += 32u) {
                    uint4 v = wr[u0 + ut];
                    float wv0 = bf16_to_f32((ushort)(v.x & 0xffffu));
                    float wv1 = bf16_to_f32((ushort)(v.x >> 16));
                    float wv2 = bf16_to_f32((ushort)(v.y & 0xffffu));
                    float wv3 = bf16_to_f32((ushort)(v.y >> 16));
                    float wv4 = bf16_to_f32((ushort)(v.z & 0xffffu));
                    float wv5 = bf16_to_f32((ushort)(v.z >> 16));
                    float wv6 = bf16_to_f32((ushort)(v.w & 0xffffu));
                    float wv7 = bf16_to_f32((ushort)(v.w >> 16));
                    for (int m = 0; m < HM_MT_MAXM; m++) {
                        if ((uint)m >= Mt) break;
                        __local const float *xp = xs + m * HM_MT_TILE + (ut << 3);
                        a[m] += wv0 * xp[0];
                        a[m] += wv1 * xp[1];
                        a[m] += wv2 * xp[2];
                        a[m] += wv3 * xp[3];
                        a[m] += wv4 * xp[4];
                        a[m] += wv5 * xp[5];
                        a[m] += wv6 * xp[6];
                        a[m] += wv7 * xp[7];
                    }
                }
                for (int m = 0; m < HM_MT_MAXM; m++) {
                    if ((uint)m >= Mt) break;
                    acc[r][m] += a[m];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_MT_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_MT_MAXM; m++) {
            if ((uint)m >= Mt) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// ---------------------------------------------------------------- Q8_0 mt
__kernel void hm_gemv_q8_0_mt(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint tok0 = get_group_id(1) * HM_MT_MAXM;
    if (tok0 >= M) return;
    uint Mt = min((uint)HM_MT_MAXM, M - tok0);
    x += (ulong)tok0 * x_stride;
    y += (ulong)tok0 * y_stride;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float xs[HM_MT_MAXM * HM_MT_TILE];
    __local float red[HM_MT_WG];
    __local uchar lw[HM_MT_TEAMS * HM_MT_STAGE];
    __local uchar *dst = lw + team * HM_MT_STAGE;
    float acc[HM_MT_RB][HM_MT_MAXM];
    for (int r = 0; r < HM_MT_RB; r++)
        for (int m = 0; m < HM_MT_MAXM; m++) acc[r][m] = 0.0f;
    uint rb = (K >> 5) * 34u;
    for (uint k0 = 0; k0 < K; k0 += HM_MT_TILE) {
        uint tile = min((uint)HM_MT_TILE, K - k0);
        hm_mt_load_x(xs, x, x_stride, Mt, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nb = tile >> 5;
        uint seg = nb * 34u;
        uint n16 = seg >> 4;
        uint rem = seg & 15u;
        for (int r = 0; r < HM_MT_RB; r++) {
            uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
            if (r0 >= N) break;
            uint row = r0 + team;
            uint srow = (row < N) ? row : 0u;
            __global const uchar *src = w + (ulong)srow * (ulong)rb + (ulong)(k0 >> 5) * 34u;
            for (uint c = lane; c < n16; c += 32u) {
                uint4 v = *(__global const uint4 *)(src + (c << 4));
                *(__local uint4 *)(dst + (c << 4)) = v;
            }
            if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < N) {
                for (int m = 0; m < HM_MT_MAXM; m++) {
                    if ((uint)m >= Mt) break;
                    __local const float *xsm = xs + m * HM_MT_TILE;
                    float a = 0.0f;
                    for (uint bt = lane; bt < nb; bt += 32u)
                        a += hm_q8_block_dot(dst + bt * 34u, xsm + (bt << 5));
                    acc[r][m] += a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int r = 0; r < HM_MT_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_MT_MAXM; m++) {
            if ((uint)m >= Mt) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// ---------------------------------------------------------------- Q5_K mt
__kernel void hm_gemv_q5_k_mt(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint tok0 = get_group_id(1) * HM_MT_MAXM;
    if (tok0 >= M) return;
    uint Mt = min((uint)HM_MT_MAXM, M - tok0);
    x += (ulong)tok0 * x_stride;
    y += (ulong)tok0 * y_stride;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float xs[HM_MT_MAXM * HM_MT_TILE];
    __local float red[HM_MT_WG];
    float acc[HM_MT_RB][HM_MT_MAXM];
    for (int r = 0; r < HM_MT_RB; r++)
        for (int m = 0; m < HM_MT_MAXM; m++) acc[r][m] = 0.0f;
    // Two lanes share one 64-element Q5_K sub-unit: lane&1 selects the low
    // (elements 0..31) or high (32..63) hpart, so all 32 lanes stay busy at
    // HM_MT_TILE=1024 (16 units) while HM_MT_MAXM=8 keeps local memory at the
    // same 32 KiB as the old 4-token / 2048-element tile.
    uint hpart = lane & 1u;
    uint ulane = lane >> 1;
    for (uint k0 = 0; k0 < K; k0 += HM_MT_TILE) {
        uint tile = min((uint)HM_MT_TILE, K - k0);
        hm_mt_load_x(xs, x, x_stride, Mt, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_MT_RB; r++) {
            uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
            if (r0 >= N) continue;
            uint row = r0 + team;
            if (row < N) {
                __global const uchar *wr = w + (ulong)row * (ulong)(K >> 8) * 176u;
                uint nu = tile >> 6;
                uint u0 = k0 >> 6;
                float a[HM_MT_MAXM];
                for (int m = 0; m < HM_MT_MAXM; m++) a[m] = 0.0f;
                for (uint ut = ulane; ut < nu; ut += 16u) {
                    uint u = u0 + ut;
                    uint g = u & 3u;
                    __global const uchar *blk = wr + (ulong)(u >> 2) * 176u;
                    float d = fp16_to_f32((ushort)load_u16(blk));
                    float dmin = fp16_to_f32((ushort)load_u16(blk + 2));
                    __global const uchar *sc = blk + 4;
                    uint sv0, mv0, sv1, mv1;
                    hm_q4k_sm(2u * g, sc, &sv0, &mv0);
                    hm_q4k_sm(2u * g + 1u, sc, &sv1, &mv1);
                    float dl = d * (float)(hpart ? sv1 : sv0);
                    float ml = dmin * (float)(hpart ? mv1 : mv0);
                    __global const uint4 *qhp = (__global const uint4 *)(blk + 16u);
                    __global const uint4 *qp = (__global const uint4 *)(blk + 48u + 32u * g);
                    uint bit = 2u * g + hpart;
                    uint4 qa = qp[0];
                    uint4 qb = qp[1];
                    uint4 ha = qhp[0];
                    uint4 hb = qhp[1];
                    uint xb0 = (ut << 6) + (hpart << 5);
                    for (int m = 0; m < HM_MT_MAXM; m++) {
                        if ((uint)m >= Mt) break;
                        __local const float *xb = xs + m * HM_MT_TILE + xb0;
                        float s;
                        if (hpart == 0u) {
                            s = hm_q5k_lo4(qa.x, ha.x, bit, xb + 0, dl, ml)
                              + hm_q5k_lo4(qa.y, ha.y, bit, xb + 4, dl, ml)
                              + hm_q5k_lo4(qa.z, ha.z, bit, xb + 8, dl, ml)
                              + hm_q5k_lo4(qa.w, ha.w, bit, xb + 12, dl, ml)
                              + hm_q5k_lo4(qb.x, hb.x, bit, xb + 16, dl, ml)
                              + hm_q5k_lo4(qb.y, hb.y, bit, xb + 20, dl, ml)
                              + hm_q5k_lo4(qb.z, hb.z, bit, xb + 24, dl, ml)
                              + hm_q5k_lo4(qb.w, hb.w, bit, xb + 28, dl, ml);
                        } else {
                            s = hm_q5k_hi4(qa.x, ha.x, bit, xb + 0, dl, ml)
                              + hm_q5k_hi4(qa.y, ha.y, bit, xb + 4, dl, ml)
                              + hm_q5k_hi4(qa.z, ha.z, bit, xb + 8, dl, ml)
                              + hm_q5k_hi4(qa.w, ha.w, bit, xb + 12, dl, ml)
                              + hm_q5k_hi4(qb.x, hb.x, bit, xb + 16, dl, ml)
                              + hm_q5k_hi4(qb.y, hb.y, bit, xb + 20, dl, ml)
                              + hm_q5k_hi4(qb.z, hb.z, bit, xb + 24, dl, ml)
                              + hm_q5k_hi4(qb.w, hb.w, bit, xb + 28, dl, ml);
                        }
                        a[m] += s;
                    }
                }
                for (int m = 0; m < HM_MT_MAXM; m++) {
                    if ((uint)m >= Mt) break;
                    acc[r][m] += a[m];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_MT_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_MT_MAXM; m++) {
            if ((uint)m >= Mt) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// ---------------------------------------------------------------- GR up+mix mt
// Multi-token variant of hm_gr_up_mix (Q6_K / Q8_0, K=256): x = lo per
// token (stride x_stride), xn per token (stride x_stride), y = mixed per
// token (stride y_stride).
__kernel void hm_gr_up_mix_mt(__global float *mixed, __global const float *lo,
                              __global const uchar *w_up, __global const float *xn,
                              uint n, uint lr, uint hc, uint ty, uint row_bytes,
                              uint M, uint x_stride, uint y_stride) {
    uint tok0 = get_group_id(1) * HM_MT_MAXM;
    if (tok0 >= M) return;
    uint Mt = min((uint)HM_MT_MAXM, M - tok0);
    mixed += (ulong)tok0 * y_stride;
    lo += (ulong)tok0 * x_stride;
    xn += (ulong)tok0 * x_stride;
    uint gid = get_group_id(0);
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint d0 = gid * 8u;
    if (d0 >= n) return;
    uint d = d0 + team;
    __local float xs[HM_MT_MAXM * 256];
    __local float red[HM_MT_WG];
    for (int m = 0; m < HM_MT_MAXM; m++) {
        if ((uint)m >= Mt) break;
        __global const float *lom = lo + (ulong)m * x_stride;
        __local float *xsm = xs + m * 256;
        if (lid < lr) xsm[lid] = lom[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mac[HM_MT_MAXM];
    for (int m = 0; m < HM_MT_MAXM; m++) mac[m] = 0.0f;
    for (uint c = 0; c < hc; c++) {
        __global const uchar *wr = w_up + (ulong)(c * n + d) * (ulong)row_bytes;
        if (ty == 14u) {
            // Q6_K: decode each weight block once for all M tokens.
            float am[HM_MT_MAXM];
            hm_row_q6_k_lane8_m(wr, 0u, 256u, xs, 256u, lane, Mt, am);
            for (int m = 0; m < HM_MT_MAXM; m++) {
                if ((uint)m >= Mt) break;
                float gate = hm_warp_sum(red, lane, team, am[m]);
                if (lane == 0 && d < n) {
                    __global const float *xnm = xn + (ulong)m * x_stride;
                    mac[m] += xnm[(ulong)c * n + d] * sigmoid_f(gate);
                }
            }
        } else {
            for (int m = 0; m < HM_MT_MAXM; m++) {
                if ((uint)m >= Mt) break;
                float a = 0.0f;
                if (d < n) {
                    __local const float *xsm = xs + m * 256;
                    if (ty == 30u) a = hm_row_bf16_k256_lane8(wr, xsm, lane);
                    else a = hm_row_q8_0_k256_lane8(wr, xsm, lane);
                }
                float gate = hm_warp_sum(red, lane, team, a);
                if (lane == 0 && d < n) {
                    __global const float *xnm = xn + (ulong)m * x_stride;
                    mac[m] += xnm[(ulong)c * n + d] * sigmoid_f(gate);
                }
            }
        }
    }
    if (lane == 0 && d < n) {
        for (int m = 0; m < HM_MT_MAXM; m++) {
            if ((uint)m >= Mt) break;
            mixed[(ulong)m * y_stride + d] = round_bf16_f32(mac[m] / (float)hc);
        }
    }
}

// Apply the hyper-connection up projection for a prefill chunk: gate_raw holds
// W_up * lo with hc * n rows per token ([c * n + d]).
__kernel void hm_gr_up_apply_mt(__global float *mixed, __global const float *gate_raw,
                                __global const float *xn, uint n, uint hc, uint M,
                                uint x_stride, uint y_stride) {
    uint tok = get_group_id(1);
    if (tok >= M) return;
    uint d = get_group_id(0) * get_local_size(0) + get_local_id(0);
    if (d >= n) return;
    __global const float *g = gate_raw + (ulong)tok * x_stride;
    __global const float *x = xn + (ulong)tok * x_stride;
    float m = 0.0f;
    for (uint c = 0; c < hc; c++) {
        uint i = c * n + d;
        m += x[i] * sigmoid_f(g[i]);
    }
    mixed[(ulong)tok * y_stride + d] = round_bf16_f32(m / (float)hc);
}

// Reduce the split-K partial slices produced by xmx_split_q8 (+ flags).
__kernel void hm_splitk_reduce(__global float *y, __global const float *partial,
                               uint M, uint N, uint splits, uint y_stride,
                               uint flags, float aux) {
    uint r = get_group_id(1);
    if (r >= M) return;
    uint c = get_group_id(0) * get_local_size(0) + get_local_id(0);
    if (c >= N) return;
    float s = 0.0f;
    for (uint k = 0; k < splits; k++)
        s += partial[((ulong)k * M + r) * N + c];
    if (flags & 2u) s = silu_f(s * aux);
    if (flags & 3u) s = round_bf16_f32(s);
    y[(ulong)r * y_stride + c] = s;
}

// ---------------------------------------------------------------- Q6_K mt
// Reads x directly from global (cached; no 32 KiB local x tile) and pairs the
// two weight rows of each team so both share one x load.
__kernel void hm_gemv_q6_k_mt(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint tok0 = get_group_id(1) * HM_MT_MAXM;
    if (tok0 >= M) return;
    uint Mt = min((uint)HM_MT_MAXM, M - tok0);
    x += (ulong)tok0 * x_stride;
    y += (ulong)tok0 * y_stride;
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float red[HM_MT_WG];
    float acc[HM_MT_RB][HM_MT_MAXM];
    for (int r = 0; r < HM_MT_RB; r++)
        for (int m = 0; m < HM_MT_MAXM; m++) acc[r][m] = 0.0f;
    uint rb = (K >> 8) * 210u;
    for (uint k0 = 0; k0 < K; k0 += HM_MT_TILE) {
        uint tile = min((uint)HM_MT_TILE, K - k0);
        for (int r = 0; r < HM_MT_RB; r += 2) {
            uint r0a = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
            uint r0b = r0a + HM_MT_TEAMS;
            uint rowA = r0a + team;
            uint rowB = r0b + team;
            uint vA = rowA < N;
            uint vB = rowB < N;
            if (!vA && !vB) continue;
            __global const uchar *wA = w + (ulong)(vA ? rowA : 0u) * (ulong)rb;
            __global const uchar *wB = w + (ulong)(vB ? rowB : 0u) * (ulong)rb;
            float tA[HM_MT_MAXM];
            float tB[HM_MT_MAXM];
            for (int m = 0; m < (int)Mt; m++) {
                tA[m] = 0.0f;
                tB[m] = 0.0f;
            }
            hm_row2_q6_k_gx_add(wA, wB, vA, vB, k0, tile, x, x_stride, lane, Mt, tA, tB);
            for (int m = 0; m < (int)Mt; m++) {
                if (vA) acc[r][m] += tA[m];
                if (vB) acc[r + 1][m] += tB[m];
            }
        }
    }
    for (int r = 0; r < HM_MT_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_MT_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_MT_MAXM; m++) {
            if ((uint)m >= Mt) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// ---------------------------------------------------------------- MTP MoE Q8_0
// Routed gate/up for Q8_0 expert blobs: y layout [gate(topk*ff) | up(topk*ff)],
// bases = topk device pointers to expert blob starts (layout gate|up|down).
__kernel void hm_mtp_moe_q8_gu(__global float *y, __global const float *x,
                               __global const ulong *bases,
                               uint k, uint ff, uint topk, uint up_off, uint row_bytes) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint total = topk * 2u * ff;
    uint row = gid * HM_V2_TEAMS + team;
    uint srow = (row < total) ? row : 0u;
    uint m = srow / ff;
    uint rr = srow - m * ff;
    ulong wbase;
    if (m < topk) wbase = bases[m] + (ulong)rr * (ulong)row_bytes;
    else wbase = bases[m - topk] + (ulong)up_off + (ulong)rr * (ulong)row_bytes;
    __global const uchar *wrow = (__global const uchar *)wbase;
    __local float xs[512];
    __local float red[HM_V2_WG];
    __local uchar lw[HM_V2_TEAMS * 544];
    __local uchar *dst = lw + team * 544;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += 512u) {
        uint tile = min(512u, k - k0);
        uint n4 = tile >> 2;
        for (uint i = lid; i < n4; i += HM_V2_WG) {
            float4 v = *(__global const float4 *)(x + k0 + (i << 2));
            xs[(i << 2) + 0] = v.x;
            xs[(i << 2) + 1] = v.y;
            xs[(i << 2) + 2] = v.z;
            xs[(i << 2) + 3] = v.w;
        }
        uint nb = tile >> 5;
        uint seg = nb * 34u;
        uint n16 = seg >> 4;
        uint rem = seg & 15u;
        __global const uchar *src = wrow + (ulong)(k0 >> 5) * 34u;
        for (uint c = lane; c < n16; c += HM_V2_TEAM) {
            uint4 v = *(__global const uint4 *)(src + (c << 4));
            *(__local uint4 *)(dst + (c << 4)) = v;
        }
        if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint bt = lane; bt < nb; bt += HM_V2_TEAM)
            acc += hm_q8_block_dot(dst + bt * 34u, xs + (bt << 5));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float v = hm_warp_sum(red, lane, team, acc);
    if (lane == 0 && row < total) y[row] = v;
}

// Routed down (topk experts, Q8_0) + shared expert down (Q8_0) in one launch.
// x layout: acts[topk][ff] routed then acts[topk*ff..] shared; y layout:
// downs[(topk+1)*n] routed first then shared.
__kernel void hm_mtp_moe_q8_down(__global float *y, __global const float *x,
                                 __global const ulong *bases, uint down_off,
                                 __global const uchar *shared_w, uint shared_row_bytes,
                                 uint ff, uint n, uint topk, uint row_bytes_down) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    uint total = (topk + 1u) * n;
    uint row = gid * HM_V2_TEAMS + team;
    uint srow = (row < total) ? row : 0u;
    __global const uchar *wrow;
    __global const float *xe;
    if (srow < topk * n) {
        uint e = srow / n;
        uint rr = srow - e * n;
        wrow = (__global const uchar *)(bases[e] + (ulong)down_off + (ulong)rr * (ulong)row_bytes_down);
        xe = x + (ulong)e * (ulong)ff;
    } else {
        uint rr = srow - topk * n;
        wrow = shared_w + (ulong)rr * (ulong)shared_row_bytes;
        xe = x + (ulong)topk * (ulong)ff;
    }
    __local float xs[HM_V2_TEAMS * 512];
    __local float red[HM_V2_WG];
    __local uchar lw[HM_V2_TEAMS * 544];
    __local float *xsm = xs + team * 512;
    __local uchar *dst = lw + team * 544;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < ff; k0 += 512u) {
        uint tile = min(512u, ff - k0);
        uint n4 = tile >> 2;
        for (uint i = lane; i < n4; i += HM_V2_TEAM) {
            float4 v = *(__global const float4 *)(xe + k0 + (i << 2));
            xsm[(i << 2) + 0] = v.x;
            xsm[(i << 2) + 1] = v.y;
            xsm[(i << 2) + 2] = v.z;
            xsm[(i << 2) + 3] = v.w;
        }
        uint nb = tile >> 5;
        uint seg = nb * 34u;
        uint n16 = seg >> 4;
        uint rem = seg & 15u;
        __global const uchar *src = wrow + (ulong)(k0 >> 5) * 34u;
        for (uint c = lane; c < n16; c += HM_V2_TEAM) {
            uint4 v = *(__global const uint4 *)(src + (c << 4));
            *(__local uint4 *)(dst + (c << 4)) = v;
        }
        if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint bt = lane; bt < nb; bt += HM_V2_TEAM)
            acc += hm_q8_block_dot(dst + bt * 34u, xsm + (bt << 5));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float v = hm_warp_sum(red, lane, team, acc);
    if (lane == 0 && row < total) y[row] = v;
}

// Row-wise greedy argmax (largest value, ties -> smallest index).
__kernel void hm_argmax_rows(__global const float *logits, __global uint *out_ids,
                             uint n, uint rows, uint stride) {
    uint r = get_group_id(0);
    if (r >= rows) return;
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local float bv[256];
    __local uint bi[256];
    __global const float *x = logits + (ulong)r * (ulong)stride;
    float bval = -3.402823466e+38f;
    uint bidx = 0u;
    for (uint i = lid; i < n; i += wg) {
        float v = x[i];
        if (v > bval || (v == bval && i < bidx)) {
            bval = v;
            bidx = i;
        }
    }
    bv[lid] = bval;
    bi[lid] = bidx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = wg / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float ov = bv[lid + s];
            uint oi = bi[lid + s];
            if (ov > bv[lid] || (ov == bv[lid] && oi < bi[lid])) {
                bv[lid] = ov;
                bi[lid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_ids[r] = bi[0];
}

// Split vocab argmax, phase 1: one work-group per (row, split) chunk writes
// its partial (value, index) so a single row scan is spread over many
// work-groups instead of one DRAM-latency-bound loop. Tie-break: smallest
// index wins, so merging partials in index order preserves hm_argmax_rows.
__kernel void hm_argmax_split(__global const float *logits, __global float *pval,
                              __global uint *pidx, uint n, uint rows, uint stride,
                              uint nsplits) {
    uint gid = get_group_id(0);
    uint row = gid / nsplits;
    uint s = gid - row * nsplits;
    if (row >= rows) return;
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local float bv[256];
    __local uint bi[256];
    uint chunk = (n + nsplits - 1u) / nsplits;
    uint lo = s * chunk;
    uint hi = min(n, lo + chunk);
    __global const float *x = logits + (ulong)row * (ulong)stride;
    float bval = -3.402823466e+38f;
    uint bidx = 0u;
    for (uint i = lo + lid; i < hi; i += wg) {
        float v = x[i];
        if (v > bval || (v == bval && i < bidx)) {
            bval = v;
            bidx = i;
        }
    }
    bv[lid] = bval;
    bi[lid] = bidx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = wg / 2; st > 0; st >>= 1) {
        if (lid < st) {
            float ov = bv[lid + st];
            uint oi = bi[lid + st];
            if (ov > bv[lid] || (ov == bv[lid] && oi < bi[lid])) {
                bv[lid] = ov;
                bi[lid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        pval[row * nsplits + s] = bv[0];
        pidx[row * nsplits + s] = bi[0];
    }
}

// Split vocab argmax, phase 2: merge nsplits (<= 64) partials per row.
__kernel void hm_argmax_merge(__global const float *pval, __global const uint *pidx,
                              __global uint *out_ids, uint rows, uint nsplits) {
    uint r = get_group_id(0);
    if (r >= rows) return;
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local float bv[64];
    __local uint bi[64];
    float bval = -3.402823466e+38f;
    uint bidx = 0u;
    for (uint s = lid; s < nsplits; s += wg) {
        float v = pval[r * nsplits + s];
        uint i = pidx[r * nsplits + s];
        if (v > bval || (v == bval && i < bidx)) {
            bval = v;
            bidx = i;
        }
    }
    bv[lid] = bval;
    bi[lid] = bidx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = wg / 2; st > 0; st >>= 1) {
        if (lid < st) {
            float ov = bv[lid + st];
            uint oi = bi[lid + st];
            if (ov > bv[lid] || (ov == bv[lid] && oi < bi[lid])) {
                bv[lid] = ov;
                bi[lid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_ids[r] = bi[0];
}

// dst[c*n+i] = h2[c*n+i] + e2[i] (MTP input branch merge).
__kernel void hm_add_streams(__global float *dst, __global const float *h,
                             __global const float *e, uint n, uint hc) {
    uint i = get_global_id(0);
    if (i >= n) return;
    float ev = e[i];
    for (uint c = 0; c < hc; c++)
        dst[(ulong)c * n + i] = round_bf16_f32(h[(ulong)c * n + i] + ev);
}

// ---------------------------------------------------------------- DFlash2 draft (device pipeline)
// The 5-layer block-parallel draft runs end-to-end on device (see gpu/dflash.rs):
// per-row RMSNorm, dynamic 2-tap conv, GQA attention over a 2048-slot KV ring,
// SwiGLU, Q8_0/BF16 multi-row GEMV (M<=8) and the target Q6_K head.

static inline float hm_df_block_sum(__local float *red, uint tid, uint nthreads, float v) {
    red[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = nthreads >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float out = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return out;
}

// grid = [m], local = 256; out[r][i] = x[r][i] * inv_rms * w[i].
__kernel void hm_df_rmsnorm(__global float *out, __global const float *x,
                            __global const float *w, uint n, uint m, float eps) {
    uint r = get_group_id(0);
    uint tid = get_local_id(0);
    if (r >= m) return;
    __global const float *xr = x + (ulong)r * n;
    __global float *orow = out + (ulong)r * n;
    __local float red[256];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    float tot = hm_df_block_sum(red, tid, 256u, ss);
    float inv = 1.0f / sqrt(tot / (float)n + eps);
    for (uint i = tid; i < n; i += 256u) orow[i] = xr[i] * inv * w[i];
}

// Dynamic 2-tap conv: out[t][d] = (add_res ? res : 0) + sum_tap
//   hidden[t-tap][d] * (base[(side*kk+tap)*n+d] + dyn[t][side*kk*ng+tap*ng+g]).
__kernel void hm_df_conv(__global float *out, __global const float *res,
                         __global const float *hidden, __global const float *dyn,
                         __global const float *base, uint n, uint m, uint group,
                         uint kk, uint side, uint add_res) {
    ulong idx = get_global_id(0);
    ulong total = (ulong)m * (ulong)n;
    if (idx >= total) return;
    uint t = (uint)(idx / n);
    uint d = (uint)(idx - (ulong)t * n);
    uint ng = n / group;
    uint g = d / group;
    uint row_dyn = 2u * kk * ng;
    float s = 0.0f;
    for (uint tap = 0; tap < kk; tap++) {
        float val = (t >= tap) ? hidden[(ulong)(t - tap) * n + d] : 0.0f;
        float b = base[(ulong)(side * kk + tap) * n + d];
        float c = dyn[(ulong)t * row_dyn + side * kk * ng + tap * ng + g];
        s += val * (b + c);
    }
    if (add_res) s += res[idx];
    out[idx] = s;
}

// Draft q/k weighted RMSNorm + RoPE; k heads also write the KV ring together
// with v.  grid = [m, nh + nkv], local = hd threads.
__kernel void hm_df_qkv_rope(__global float *q, __global const float *k_in,
                             __global const float *v_in,
                             __global const float *q_norm, __global const float *k_norm,
                             __global const float *rope_inv,
                             __global float *k_cache, __global float *v_cache,
                             uint nh, uint nkv, uint hd, uint m, uint pos_base,
                             uint layer, uint win, float eps) {
    uint r = get_group_id(0);
    uint bh = get_group_id(1);
    uint tid = get_local_id(0);
    if (r >= m || tid >= hd) return;
    uint hd2 = hd >> 1;
    __local float red[256];
    __local float tmp[256];
    int is_q = (bh < nh) ? 1 : 0;
    uint h = is_q ? bh : (bh - nh);
    __global const float *src = is_q ? (q + ((ulong)r * nh + h) * hd)
                                     : (k_in + ((ulong)r * nkv + h) * hd);
    float v = src[tid];
    float tot = hm_df_block_sum(red, tid, hd, v * v);
    float inv = 1.0f / sqrt(tot / (float)hd + eps);
    tmp[tid] = v * inv * (is_q ? q_norm[tid] : k_norm[tid]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd2) {
        uint p = pos_base + r;
        float a = (float)p * rope_inv[tid];
        float s = sin(a);
        float c = cos(a);
        float x0 = tmp[tid];
        float x1 = tmp[tid + hd2];
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        if (is_q) {
            __global float *dst = q + ((ulong)r * nh + h) * hd;
            dst[tid] = y0;
            dst[tid + hd2] = y1;
        } else {
            uint slot = p % win;
            ulong kb = ((ulong)layer * win + slot) * nkv * hd + (ulong)h * hd;
            k_cache[kb + tid] = y0;
            k_cache[kb + tid + hd2] = y1;
            __global const float *vs = v_in + ((ulong)r * nkv + h) * hd;
            v_cache[kb + tid] = vs[tid];
            v_cache[kb + tid + hd2] = vs[tid + hd2];
        }
    }
}

// Causal sliding-window GQA attention.  grid = [m, nh], local = 32 (one warp);
// lane owns hd/32 dims (4 for hd=128).  Non-causal mode reads slots 0..kv_valid.
__kernel void hm_df_attn(__global float *out, __global const float *q,
                         __global const float *k_cache, __global const float *v_cache,
                         uint nh, uint nkv, uint hd, uint m, uint pos_base,
                         uint layer, uint win, uint kv_valid, uint causal) {
    uint r = get_group_id(0);
    uint h = get_group_id(1);
    uint lid = get_local_id(0);
    if (r >= m) return;
    uint group = nh / nkv;
    uint kh = h / group;
    float scale = 1.0f / sqrt((float)hd);
    uint qpos = pos_base + r;
    uint start = 0u;
    uint end = kv_valid;
    if (causal) {
        uint max_written = pos_base + m;
        if (max_written > win) start = (qpos + 1u > win) ? (qpos + 1u - win) : 0u;
        end = qpos + 1u;
    }
    uint d0 = lid * 4u;
    ulong qb = ((ulong)r * nh + h) * hd + d0;
    float qv[4];
    for (uint j = 0; j < 4u; j++) qv[j] = (d0 + j < hd) ? q[qb + j] : 0.0f;
    __local float red[32];
    float mx = -3.0e38f;
    float sum = 0.0f;
    float ov[4];
    for (uint j = 0; j < 4u; j++) ov[j] = 0.0f;
    for (uint p = start; p < end; p++) {
        uint slot = p % win;
        ulong kb = ((ulong)layer * win + slot) * nkv * hd + (ulong)kh * hd + d0;
        float part = 0.0f;
        for (uint j = 0; j < 4u; j++) {
            if (d0 + j < hd) part += qv[j] * k_cache[kb + j];
        }
        red[lid] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        float dot = 0.0f;
        for (uint i = 0; i < 32u; i++) dot += red[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        float s = dot * scale;
        if (s > mx) {
            float corr = exp(mx - s);
            sum *= corr;
            for (uint j = 0; j < 4u; j++) ov[j] *= corr;
            mx = s;
        }
        float w = exp(s - mx);
        sum += w;
        ulong vb = ((ulong)layer * win + slot) * nkv * hd + (ulong)kh * hd + d0;
        for (uint j = 0; j < 4u; j++) {
            if (d0 + j < hd) ov[j] += w * v_cache[vb + j];
        }
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    ulong ob = ((ulong)r * nh + h) * hd + d0;
    for (uint j = 0; j < 4u; j++) {
        if (d0 + j < hd) out[ob + j] = ov[j] * inv;
    }
}

// act[i] = silu(gate[i]) * up[i].
__kernel void hm_df_swiglu(__global float *act, __global const float *gate,
                           __global const float *up, ulong total) {
    ulong i = (ulong)get_global_id(0);
    if (i >= total) return;
    float g = gate[i];
    act[i] = (g / (1.0f + exp(-g))) * up[i];
}

// Target-tap KV injection: k_in/v_in [m, nkv*hd] -> KV ring at positions
// pos0..pos0+m-1 (k gets weighted RMSNorm + RoPE, v copied verbatim).
// grid = [m, nkv], local = hd threads.
__kernel void hm_df_kv_inject(__global const float *k_in, __global const float *v_in,
                              __global const float *k_norm, __global const float *rope_inv,
                              __global float *k_cache, __global float *v_cache,
                              uint nkv, uint hd, uint m, uint pos0, uint layer,
                              uint win, float eps) {
    uint r = get_group_id(0);
    uint h = get_group_id(1);
    uint tid = get_local_id(0);
    if (r >= m || tid >= hd) return;
    uint hd2 = hd >> 1;
    __local float red[256];
    __local float tmp[256];
    __global const float *src = k_in + ((ulong)r * nkv + h) * hd;
    float v = src[tid];
    float tot = hm_df_block_sum(red, tid, hd, v * v);
    float inv = 1.0f / sqrt(tot / (float)hd + eps);
    tmp[tid] = v * inv * k_norm[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd2) {
        uint pos = pos0 + r;
        uint slot = pos % win;
        ulong kb = ((ulong)layer * win + slot) * nkv * hd + (ulong)h * hd;
        float a = (float)pos * rope_inv[tid];
        float s = sin(a);
        float c = cos(a);
        float x0 = tmp[tid];
        float x1 = tmp[tid + hd2];
        k_cache[kb + tid] = x0 * c - x1 * s;
        k_cache[kb + tid + hd2] = x0 * s + x1 * c;
        __global const float *vs = v_in + ((ulong)r * nkv + h) * hd;
        v_cache[kb + tid] = vs[tid];
        v_cache[kb + tid + hd2] = vs[tid + hd2];
    }
}

// ---------------------------------------------------------------- DFlash multi-row GEMV (M<=8)
#define HM_DF_MAXM 8
#define HM_DF_TILE 1024
#define HM_DF_TILE4 (HM_DF_TILE / 4)
#define HM_DF_STAGE 1088
#define HM_DF_RB 2
#define HM_DF_HEAD_RB 2

// Load the M-row x tile into local as float4 (16-byte aligned by construction).
static inline void hm_df_load_x(__local float4 *xs, __global const float *x, uint x_stride,
                                uint M, uint k0, uint tile, uint lid) {
    uint n4 = tile >> 2;
    for (int m = 0; m < HM_DF_MAXM; m++) {
        if ((uint)m >= M) break;
        __global const float *xm = x + (ulong)m * x_stride + k0;
        __local float4 *xsm = xs + m * HM_DF_TILE4;
        for (uint i = lid; i < n4; i += HM_MT_WG) {
            xsm[i] = *(__global const float4 *)(xm + (i << 2));
        }
    }
}

__kernel void hm_df_gemv_q8(__global float *y, __global const float *x,
                            __global const uchar *w, uint N, uint K,
                            uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float4 xs[HM_DF_MAXM * HM_DF_TILE4];
    __local float red[HM_MT_WG];
    __local uchar lw[HM_MT_TEAMS * HM_DF_STAGE];
    __local uchar *dst = lw + team * HM_DF_STAGE;
    float acc[HM_DF_RB][HM_DF_MAXM];
    for (int r = 0; r < HM_DF_RB; r++)
        for (int m = 0; m < HM_DF_MAXM; m++) acc[r][m] = 0.0f;
    uint rb = (K >> 5) * 34u;
    for (uint k0 = 0; k0 < K; k0 += HM_DF_TILE) {
        uint tile = min((uint)HM_DF_TILE, K - k0);
        hm_df_load_x(xs, x, x_stride, M, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nb = tile >> 5;
        uint seg = nb * 34u;
        uint n16 = seg >> 4;
        uint rem = seg & 15u;
        for (int r = 0; r < HM_DF_RB; r++) {
            uint r0 = gid * (HM_MT_TEAMS * HM_DF_RB) + (uint)r * HM_MT_TEAMS;
            if (r0 >= N) break;
            uint row = r0 + team;
            uint srow = (row < N) ? row : 0u;
            __global const uchar *src = w + (ulong)srow * (ulong)rb + (ulong)(k0 >> 5) * 34u;
            for (uint c = lane; c < n16; c += 32u) {
                uint4 v = *(__global const uint4 *)(src + (c << 4));
                *(__local uint4 *)(dst + (c << 4)) = v;
            }
            if (lane < rem) dst[(n16 << 4) + lane] = src[(n16 << 4) + lane];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < N) {
                for (int m = 0; m < HM_DF_MAXM; m++) {
                    if ((uint)m >= M) break;
                    __local const float *xsm = (__local const float *)(xs + m * HM_DF_TILE4);
                    float a = 0.0f;
                    for (uint bt = lane; bt < nb; bt += 32u)
                        a += hm_q8_block_dot(dst + bt * 34u, xsm + (bt << 5));
                    acc[r][m] += a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int r = 0; r < HM_DF_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_DF_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_DF_MAXM; m++) {
            if ((uint)m >= M) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

__kernel void hm_df_gemv_bf16(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float4 xs[HM_DF_MAXM * HM_DF_TILE4];
    __local float red[HM_MT_WG];
    float acc[HM_DF_RB][HM_DF_MAXM];
    for (int r = 0; r < HM_DF_RB; r++)
        for (int m = 0; m < HM_DF_MAXM; m++) acc[r][m] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += HM_DF_TILE) {
        uint tile = min((uint)HM_DF_TILE, K - k0);
        hm_df_load_x(xs, x, x_stride, M, k0, tile, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < HM_DF_RB; r++) {
            uint r0 = gid * (HM_MT_TEAMS * HM_DF_RB) + (uint)r * HM_MT_TEAMS;
            if (r0 >= N) continue;
            uint row = r0 + team;
            if (row < N) {
                __global const uint4 *wr = (__global const uint4 *)(w + (ulong)row * (ulong)K * 2u);
                uint u_per_tile = tile >> 3;
                uint u0 = k0 >> 3;
                float a[HM_DF_MAXM];
                for (int m = 0; m < HM_DF_MAXM; m++) a[m] = 0.0f;
                for (uint ut = lane; ut < u_per_tile; ut += 32u) {
                    uint4 v = wr[u0 + ut];
                    float wv0 = bf16_to_f32((ushort)(v.x & 0xffffu));
                    float wv1 = bf16_to_f32((ushort)(v.x >> 16));
                    float wv2 = bf16_to_f32((ushort)(v.y & 0xffffu));
                    float wv3 = bf16_to_f32((ushort)(v.y >> 16));
                    float wv4 = bf16_to_f32((ushort)(v.z & 0xffffu));
                    float wv5 = bf16_to_f32((ushort)(v.z >> 16));
                    float wv6 = bf16_to_f32((ushort)(v.w & 0xffffu));
                    float wv7 = bf16_to_f32((ushort)(v.w >> 16));
                    for (int m = 0; m < HM_DF_MAXM; m++) {
                        if ((uint)m >= M) break;
                        __local const float4 *xp = xs + m * HM_DF_TILE4 + (ut << 1);
                        float4 xa = xp[0];
                        float4 xb = xp[1];
                        a[m] += wv0 * xa.x;
                        a[m] += wv1 * xa.y;
                        a[m] += wv2 * xa.z;
                        a[m] += wv3 * xa.w;
                        a[m] += wv4 * xb.x;
                        a[m] += wv5 * xb.y;
                        a[m] += wv6 * xb.z;
                        a[m] += wv7 * xb.w;
                    }
                }
                for (int m = 0; m < HM_DF_MAXM; m++) {
                    if ((uint)m >= M) break;
                    acc[r][m] += a[m];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < HM_DF_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_DF_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_DF_MAXM; m++) {
            if ((uint)m >= M) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// Q6_K row block dot for up to 8 token rows sharing one weight decode.
static inline void hm_row_q6_k_lane8_m8(__global const uchar *wrow, uint k0, uint tile,
                                        __local const float4 *xs4,
                                        uint lane, uint M, float *out) {
    uint nb = tile >> 8;
    __global const uchar *src = wrow + (ulong)(k0 >> 8) * 210u;
    uint hf = lane >> 4;
    uint l16 = lane & 15u;
    uint quad = l16 >> 2;
    uint o8 = l16 & 3u;
    uint ql_off = 64u * hf + 32u * (quad & 1u) + 8u * o8;
    uint qh_off = 128u + 32u * hf + 8u * o8;
    uint qsh = 2u * quad;
    uint nib = 4u * (quad >> 1);
    uint sc_off = 8u * hf + (l16 >> 1);
    uint xbase = (hf << 7) + (l16 << 3);
    float a[HM_DF_MAXM];
    for (int m = 0; m < HM_DF_MAXM; m++) a[m] = 0.0f;
    for (uint bt = 0; bt < nb; bt++) {
        __global const uchar *blk = src + (ulong)bt * 210u;
        float d = fp16_to_f32((ushort)load_u16(blk + 208u));
        float sc = (float)(int)(signed char)blk[192u + sc_off];
        ulong ql64 = hm_load_u64_g(blk + ql_off);
        ulong qh64 = hm_load_u64_g(blk + qh_off);
        float qv[8];
        for (uint j = 0; j < 8u; j++) {
            uint qlv = (uint)(ql64 >> (8u * j + nib)) & 15u;
            uint qhv = (uint)(qh64 >> (8u * j + qsh)) & 3u;
            qv[j] = (float)((int)(qlv | (qhv << 4)) - 32);
        }
        uint xoff4 = (bt << 6) + (xbase >> 2);
        for (int m = 0; m < HM_DF_MAXM; m++) {
            if ((uint)m >= M) break;
            __local const float4 *xb4 = xs4 + (uint)m * HM_DF_TILE4 + xoff4;
            float4 v0 = xb4[0];
            float4 v1 = xb4[1];
            float s = 0.0f;
            s += qv[0] * v0.x;
            s += qv[1] * v0.y;
            s += qv[2] * v0.z;
            s += qv[3] * v0.w;
            s += qv[4] * v1.x;
            s += qv[5] * v1.y;
            s += qv[6] * v1.z;
            s += qv[7] * v1.w;
            a[m] += d * sc * s;
        }
    }
    for (int m = 0; m < HM_DF_MAXM; m++) {
        if ((uint)m < M) out[m] = a[m];
    }
}

// DFlash draft head: 2 rows per team (16 per WG), reading x directly from
// global (hot in L1/L2) and pairing the two rows per team so one x load feeds
// both weight rows. This drops the 32 KiB local x tile and its barriers.
__kernel void hm_gemv_q6_k_m8(__global float *y, __global const float *x,
                              __global const uchar *w, uint N, uint K,
                              uint flags, float aux, uint M, uint x_stride, uint y_stride) {
    uint lid = get_local_id(0);
    uint team = lid >> 5;
    uint lane = lid & 31;
    uint gid = get_group_id(0);
    __local float red[HM_MT_WG];
    float acc[HM_DF_HEAD_RB][HM_DF_MAXM];
    for (int r = 0; r < HM_DF_HEAD_RB; r++)
        for (int m = 0; m < HM_DF_MAXM; m++) acc[r][m] = 0.0f;
    uint rb = (K >> 8) * 210u;
    for (uint k0 = 0; k0 < K; k0 += HM_DF_TILE) {
        uint tile = min((uint)HM_DF_TILE, K - k0);
        for (int r = 0; r < HM_DF_HEAD_RB; r += 2) {
            uint r0a = gid * (HM_MT_TEAMS * HM_DF_HEAD_RB) + (uint)r * HM_MT_TEAMS;
            uint r0b = r0a + HM_MT_TEAMS;
            uint rowA = r0a + team;
            uint rowB = r0b + team;
            uint vA = rowA < N;
            uint vB = rowB < N;
            if (!vA && !vB) continue;
            __global const uchar *wA = w + (ulong)(vA ? rowA : 0u) * (ulong)rb;
            __global const uchar *wB = w + (ulong)(vB ? rowB : 0u) * (ulong)rb;
            float tA[HM_DF_MAXM];
            float tB[HM_DF_MAXM];
            for (int m = 0; m < (int)M; m++) {
                tA[m] = 0.0f;
                tB[m] = 0.0f;
            }
            hm_row2_q6_k_gx_add(wA, wB, vA, vB, k0, tile, x, x_stride, lane, M, tA, tB);
            for (int m = 0; m < (int)M; m++) {
                if (vA) acc[r][m] += tA[m];
                if (vB) acc[r + 1][m] += tB[m];
            }
        }
    }
    for (int r = 0; r < HM_DF_HEAD_RB; r++) {
        uint r0 = gid * (HM_MT_TEAMS * HM_DF_HEAD_RB) + (uint)r * HM_MT_TEAMS;
        if (r0 >= N) break;
        uint row = r0 + team;
        for (int m = 0; m < HM_DF_MAXM; m++) {
            if ((uint)m >= M) break;
            hm_mt_store(red, lane, team, y, (uint)m, row, N, y_stride, acc[r][m], flags, aux);
        }
    }
}

// ---------------------------------------------------------------- QSA quantized KV cache
// int8 mode (mode=1): K and V stored as int8 codes with one fp16 scale per 64
// values per cell per KV head (like STRATA's kv_q8.hpp layout).
// K8V4 mode (mode=2): K as int8; V rotated by the orthonormal 256-point FWHT
// and quantised into 4-bit blocks of 32 values (fp16 scale + 16 nibble bytes),
// the attention output is rotated back with the same self-inverse transform.
static inline ushort hm_f32_to_f16(float f) {
    union { float f; uint u; } uu;
    uu.f = f;
    uint bits = uu.u;
    uint sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu);
    uint mant = bits & 0x007fffffu;
    if (exp == 0xff) return (ushort)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    int e = exp - 127 + 15;
    if (e >= 31) return (ushort)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (ushort)sign;
        uint m = mant | 0x00800000u;
        uint shift = (uint)(14 - e);
        uint hb2 = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hb2 & 1u))) hb2 += 1u;
        return (ushort)(sign | hb2);
    }
    uint hb = ((uint)e << 10) | (mant >> 13);
    uint rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hb & 1u))) hb += 1u;
    return (ushort)(sign | hb);
}

// grid = [nkv], local = 256; hd multiple of 64 and <= 256 (mode 2 needs 256).
__kernel void hm_qsa_kv_quant(__global const float *kf, __global const float *vf,
                              __global char *k_q, __global ushort *k_s,
                              __global uchar *v_q, __global ushort *v_s,
                              uint nkv, uint hd, uint pos, uint mode) {
    uint kv = get_group_id(0);
    uint tid = get_local_id(0);
    __local float sg[256];
    __local uchar lcode[256];
    __local float bscale[8];
    uint ngrp = hd >> 6;
    // ---- K: int8 codes + fp16 scale per 64 values ----
    __global const float *kr = kf + (ulong)kv * hd;
    ulong cell = (ulong)pos * nkv + kv;
    __global char *krow = k_q + cell * hd;
    __global ushort *kss = k_s + cell * ngrp;
    sg[tid] = (tid < hd) ? fabs(kr[tid]) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 32u; off > 0u; off >>= 1) {
        if ((tid & 63u) < off && tid < hd) sg[tid] = fmax(sg[tid], sg[tid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < hd && (tid & 63u) == 0u) {
        float d = sg[tid] > 0.0f ? sg[tid] / 127.0f : 0.0f;
        kss[tid >> 6] = hm_f32_to_f16(d);
        bscale[tid >> 6] = d;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        float d = bscale[tid >> 6];
        int q = 0;
        if (d > 0.0f) {
            q = (int)round(kr[tid] / d);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
        }
        krow[tid] = (char)q;
    }
    // ---- V ----
    __global const float *vr = vf + (ulong)kv * hd;
    if (mode == 1u) {
        __global char *vrow = (__global char *)v_q + cell * hd;
        __global ushort *vss = v_s + cell * ngrp;
        sg[tid] = (tid < hd) ? fabs(vr[tid]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint off = 32u; off > 0u; off >>= 1) {
            if ((tid & 63u) < off && tid < hd) sg[tid] = fmax(sg[tid], sg[tid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid < hd && (tid & 63u) == 0u) {
            float d = sg[tid] > 0.0f ? sg[tid] / 127.0f : 0.0f;
            vss[tid >> 6] = hm_f32_to_f16(d);
            bscale[tid >> 6] = d;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd) {
            float d = bscale[tid >> 6];
            int q = 0;
            if (d > 0.0f) {
                q = (int)round(vr[tid] / d);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
            }
            vrow[tid] = (char)q;
        }
    } else {
        // FWHT256 of the V row, then q4_0-style blocks of 32.
        sg[tid] = (tid < hd) ? vr[tid] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint len = 1u; len < 256u; len <<= 1) {
            if (tid < 128u) {
                uint blk = tid / len;
                uint j = tid - blk * len;
                uint i0 = (blk * len << 1) + j;
                uint i1 = i0 + len;
                float a = sg[i0];
                float b = sg[i1];
                sg[i0] = a + b;
                sg[i1] = a - b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid < 256u) sg[tid] *= 0.0625f;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nblk = hd >> 5;
        if (tid < nblk) {
            uint b0 = tid * 32u;
            float amax = 0.0f;
            for (uint j = 0; j < 32u; j++) amax = fmax(amax, fabs(sg[b0 + j]));
            float d = amax / 8.0f;
            bscale[tid] = d;
            __global uchar *blk = v_q + (cell * nblk + tid) * 18u;
            ushort dh = hm_f32_to_f16(d);
            blk[0] = (uchar)(dh & 0xffu);
            blk[1] = (uchar)(dh >> 8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd) {
            float d = bscale[tid >> 5];
            int q = 0;
            if (d > 0.0f) {
                q = (int)round(sg[tid] / d);
                q = q > 7 ? 7 : (q < -8 ? -8 : q);
            }
            lcode[tid] = (uchar)(q + 8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd && (tid & 31u) < 16u) {
            uint b = tid >> 5;
            uint j = tid & 31u;
            uchar lo = lcode[b * 32u + j] & 15u;
            uchar hi = lcode[b * 32u + j + 16u] & 15u;
            __global uchar *blk = v_q + (cell * nblk + b) * 18u;
            blk[2u + j] = (uchar)(lo | (hi << 4));
        }
    }
}

// Batched hm_qsa_kv_quant for prefill chunks: grid = [nkv, m], 256 threads.
// Reads the per-token f32 scratch rows (kf/vf at +b*stride) and writes the
// quantised cache cells at pos0+b (mode 1 = int8 K/V, mode 2 = int8 K + FWHT
// q4_0 V). Identical arithmetic to the per-token kernel.
__kernel void hm_qsa_kv_quant_q8_mt(__global const float *kf, __global const float *vf,
                                    __global char *k_q, __global ushort *k_s,
                                    __global uchar *v_q, __global ushort *v_s,
                                    uint nkv, uint hd, uint pos0, uint mode, uint stride) {
    uint kv = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint pos = pos0 + b;
    __local float sg[256];
    __local uchar lcode[256];
    __local float bscale[8];
    uint ngrp = hd >> 6;
    __global const float *kr = kf + (ulong)b * (ulong)stride + (ulong)kv * hd;
    __global const float *vr = vf + (ulong)b * (ulong)stride + (ulong)kv * hd;
    ulong cell = (ulong)pos * nkv + kv;
    __global char *krow = k_q + cell * hd;
    __global ushort *kss = k_s + cell * ngrp;
    sg[tid] = (tid < hd) ? fabs(kr[tid]) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 32u; off > 0u; off >>= 1) {
        if ((tid & 63u) < off && tid < hd) sg[tid] = fmax(sg[tid], sg[tid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < hd && (tid & 63u) == 0u) {
        float d = sg[tid] > 0.0f ? sg[tid] / 127.0f : 0.0f;
        kss[tid >> 6] = hm_f32_to_f16(d);
        bscale[tid >> 6] = d;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        float d = bscale[tid >> 6];
        int q = 0;
        if (d > 0.0f) {
            q = (int)round(kr[tid] / d);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
        }
        krow[tid] = (char)q;
    }
    if (mode == 1u) {
        __global char *vrow = (__global char *)v_q + cell * hd;
        __global ushort *vss = v_s + cell * ngrp;
        sg[tid] = (tid < hd) ? fabs(vr[tid]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint off = 32u; off > 0u; off >>= 1) {
            if ((tid & 63u) < off && tid < hd) sg[tid] = fmax(sg[tid], sg[tid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid < hd && (tid & 63u) == 0u) {
            float d = sg[tid] > 0.0f ? sg[tid] / 127.0f : 0.0f;
            vss[tid >> 6] = hm_f32_to_f16(d);
            bscale[tid >> 6] = d;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd) {
            float d = bscale[tid >> 6];
            int q = 0;
            if (d > 0.0f) {
                q = (int)round(vr[tid] / d);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
            }
            vrow[tid] = (char)q;
        }
    } else {
        sg[tid] = (tid < hd) ? vr[tid] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint len = 1u; len < 256u; len <<= 1) {
            if (tid < 128u) {
                uint blk = tid / len;
                uint j = tid - blk * len;
                uint i0 = (blk * len << 1) + j;
                uint i1 = i0 + len;
                float a = sg[i0];
                float bv = sg[i1];
                sg[i0] = a + bv;
                sg[i1] = a - bv;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid < 256u) sg[tid] *= 0.0625f;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint nblk = hd >> 5;
        if (tid < nblk) {
            uint b0 = tid * 32u;
            float amax = 0.0f;
            for (uint j = 0; j < 32u; j++) amax = fmax(amax, fabs(sg[b0 + j]));
            float d = amax / 8.0f;
            bscale[tid] = d;
            __global uchar *blk = v_q + (cell * nblk + tid) * 18u;
            ushort dh = hm_f32_to_f16(d);
            blk[0] = (uchar)(dh & 0xffu);
            blk[1] = (uchar)(dh >> 8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd) {
            float d = bscale[tid >> 5];
            int q = 0;
            if (d > 0.0f) {
                q = (int)round(sg[tid] / d);
                q = q > 7 ? 7 : (q < -8 ? -8 : q);
            }
            lcode[tid] = (uchar)(q + 8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < hd && (tid & 31u) < 16u) {
            uint bb = tid >> 5;
            uint j = tid & 31u;
            uchar lo = lcode[bb * 32u + j] & 15u;
            uchar hi = lcode[bb * 32u + j + 16u] & 15u;
            __global uchar *blk = v_q + (cell * nblk + bb) * 18u;
            blk[2u + j] = (uchar)(lo | (hi << 4));
        }
    }
}

// QSA attention over the quantized KV cache (see hm_qsa_kv_quant).
__kernel void hm_qsa_attn_v2_q8(__global float *attn, __global float *logits_buf,
                                __global const float *qn, __global const float *q_full,
                                __global const char *k_q, __global const ushort *k_s,
                                __global const uchar *v_q, __global const ushort *v_s,
                                __global const uint *ids, uint use_ids,
                                uint n_kv, uint n_sel, uint nkv, uint hd, uint group,
                                uint lstride, float scale, uint mode) {
    uint h = get_group_id(0);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint kv = h / group;
    __global const float *qh = qn + (ulong)h * (ulong)hd;
    __global float *lg = logits_buf + (ulong)h * (ulong)lstride;
    __local float lb[HM_QSA_ATTN_WG];
    __local float ov[256];
    uint ngrp = hd >> 6;
    uint nblk = hd >> 5;
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float acc = 0.0f;
        if (t < n_sel) {
            uint id = use_ids ? ids[t] : t;
            ulong cell = (ulong)id * nkv + kv;
            __global const char *kr = k_q + cell * hd;
            __global const ushort *ksr = k_s + cell * ngrp;
            for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                float sc = fp16_to_f32((ushort)ksr[d0 >> 6]);
                float4 qv = *(__global const float4 *)(qh + d0);
                float k0 = (float)kr[d0];
                float k1 = (float)kr[d0 + 1u];
                float k2 = (float)kr[d0 + 2u];
                float k3 = (float)kr[d0 + 3u];
                acc += (qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * sc;
            }
        }
        float s = hm_warp_sum(lb, lane, warp, acc);
        if (lane == 0u && t < n_sel) lg[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lg[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    // Every work-item must read the max before work-item 0 reuses lb[0]
    // for its phase-3 partial (a slow reader would take that sum as the max).
    barrier(CLK_LOCAL_MEM_FENCE);
    float part = 0.0f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
        float e = exp(lg[t] - mxv);
        lg[t] = e;
        part += e;
    }
    lb[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / lb[0];
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float acc = 0.0f;
    if (tid < hd) {
        for (uint t = 0; t < n_sel; t++) {
            uint id = use_ids ? ids[t] : t;
            ulong cell = (ulong)id * nkv + kv;
            float w = lg[t] * inv;
            if (mode == 1u) {
                __global const char *vr = (__global const char *)v_q + cell * hd;
                float sc = fp16_to_f32((ushort)v_s[cell * ngrp + (tid >> 6)]);
                acc += w * (float)vr[tid] * sc;
            } else {
                __global const uchar *blk = v_q + (cell * nblk + (tid >> 5)) * 18u;
                float d = fp16_to_f32((ushort)(blk[0] | ((ushort)blk[1] << 8)));
                uint j = tid & 31u;
                uchar bb = blk[2u + (j & 15u)];
                uchar nib = (j < 16u) ? (bb & 15u) : (bb >> 4);
                acc += w * (((float)nib - 8.0f) * d);
            }
        }
    }
    if (mode == 2u) {
        ov[tid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint len = 1u; len < 256u; len <<= 1) {
            if (tid < 128u) {
                uint blk = tid / len;
                uint j = tid - blk * len;
                uint i0 = (blk * len << 1) + j;
                uint i1 = i0 + len;
                float a = ov[i0];
                float b = ov[i1];
                ov[i0] = a + b;
                ov[i1] = a - b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        acc = ov[tid] * 0.0625f;
    }
    __global const float *gate = q_full + (ulong)h * 2u * (ulong)hd + hd;
    if (tid < hd) attn[(ulong)h * (ulong)hd + tid] = round_bf16_f32(acc * sigmoid_f(gate[tid]));
}

// Store f32 scratch rows [rows][src_stride] as bf16 [rows][dst_stride]
// (used to compress the QSA indexer raw keys after the K projection).
__kernel void hm_qsa_raw_bf16(__global ushort *dst, __global const float *src,
                              uint rows, uint dim, uint dst_stride, uint src_stride) {
    uint b = get_group_id(1);
    uint i = get_group_id(0) * 256u + get_local_id(0);
    if (b >= rows || i >= dim) return;
    dst[(ulong)b * dst_stride + i] =
        (ushort)(as_uint(round_bf16_f32(src[(ulong)b * src_stride + i])) >> 16);
}

// ---------------------------------------------------------------------------
// rk4v4 4-bit KV cache (rotated K + Lloyd-Max 4-bit, V G32 absmax INT4).
// K layout per (cell, kv): 128 packed bytes (low nibble first; index =
// (sign<<3)|mag) + 4 fp16 scales (one per 64-value group). V: 128 packed
// bytes (nibble = q+7 in 0..14) + 8 fp16 scales (one per 32-value group).
// Q is rotated with the same normalized Hadamard-256 as K before QK.
// ---------------------------------------------------------------------------
__constant float hm_rk4_levels[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6181f, 2.0690f, 2.7326f};
__constant float hm_rk4_thresh[7] = {0.25825f, 0.52245f, 0.79960f, 1.09930f, 1.43715f, 1.84355f, 2.40080f};

static inline void hm_hadamard256(__local float *x, uint tid) {
    for (uint len = 1u; len < 256u; len <<= 1) {
        if (tid < 128u) {
            uint blk = tid / len;
            uint j = tid - blk * len;
            uint i0 = (blk * len << 1) + j;
            uint i1 = i0 + len;
            float a = x[i0];
            float b = x[i1];
            x[i0] = a + b;
            x[i1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid < 256u) x[tid] *= 0.0625f;
    barrier(CLK_LOCAL_MEM_FENCE);
}

// One work-group per (cell, kv) pair: encodes one K row and one V row.
__kernel void hm_qsa_kv_quant_rk4(__global const float *kf, __global const float *vf,
                                  __global uchar *k_q, __global ushort *k_s,
                                  __global uchar *v_q, __global ushort *v_s,
                                  uint nkv, uint hd, uint pos) {
    uint kv = get_group_id(0);
    uint tid = get_local_id(0);
    __local float sg[256];
    __local uchar lcode[256];
    __local float bscale[8];
    __local float rscale[4];
    ulong cell = (ulong)pos * nkv + kv;
    // ---- K: Hadamard rotation -> G64 RMS -> Lloyd-Max 4-bit ----
    __global const float *kr = kf + (ulong)kv * hd;
    sg[tid] = (tid < hd) ? kr[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    hm_hadamard256(sg, tid);
    // group RMS (64 values per group)
    if (tid < 4u) {
        uint b0 = tid * 64u;
        float ss = 0.0f;
        for (uint j = 0; j < 64u; j++) ss += sg[b0 + j] * sg[b0 + j];
        rscale[tid] = sqrt(ss / 64.0f + 1e-12f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        uint g = tid >> 6;
        float rms = rscale[g];
        float v = sg[tid];
        float z = v / rms;
        float a = fabs(z);
        uint m = 7u;
        for (uint t = 0; t < 7u; t++) {
            if (a <= hm_rk4_thresh[t]) { m = t; break; }
        }
        uchar sign = (z < 0.0f) ? 8u : 0u;
        lcode[tid] = (uchar)(sign | m);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // least-squares scale per group: sc = sum(v*lv)/sum(lv*lv)
    if (tid < 4u) {
        uint b0 = tid * 64u;
        float num = 0.0f, den = 0.0f;
        for (uint j = 0; j < 64u; j++) {
            uchar c = lcode[b0 + j];
            float lv = hm_rk4_levels[c & 7u];
            if (c & 8u) lv = -lv;
            float v = sg[b0 + j];
            num += v * lv;
            den += lv * lv;
        }
        float sc = (den > 0.0f) ? num / den : rscale[tid];
        ushort sh = hm_f32_to_f16(sc);
        k_s[cell * 4u + tid] = sh;
        bscale[tid] = fp16_to_f32(sh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd && (tid & 1u) == 0u) {
        uchar lo = lcode[tid];
        uchar hi = lcode[tid + 1u];
        k_q[cell * 128u + (tid >> 1)] = (uchar)(lo | (hi << 4));
    }
    // ---- V: G32 absmax INT4 (no rotation) ----
    __global const float *vr = vf + (ulong)kv * hd;
    sg[tid] = (tid < hd) ? vr[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8u) {
        uint b0 = tid * 32u;
        float amax = 0.0f;
        for (uint j = 0; j < 32u; j++) amax = fmax(amax, fabs(sg[b0 + j]));
        float d = amax / 7.0f;
        ushort sh = hm_f32_to_f16(d);
        v_s[cell * 8u + tid] = sh;
        bscale[tid] = fp16_to_f32(sh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        uint g = tid >> 5;
        float d = bscale[g];
        int q = 0;
        if (d > 0.0f) {
            q = (int)round(sg[tid] / d);
            q = q > 7 ? 7 : (q < -7 ? -7 : q);
        }
        lcode[tid] = (uchar)(q + 7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd && (tid & 1u) == 0u) {
        uchar lo = lcode[tid];
        uchar hi = lcode[tid + 1u];
        v_q[cell * 128u + (tid >> 1)] = (uchar)(lo | (hi << 4));
    }
}

// Q rotation for rk4v4: reads q_in[nh][src_stride] (the first hd values of
// each head), writes the rotated query into q_rot[nh*hd]. One WG per head.
__kernel void hm_qsa_q_rot_rk4(__global const float *q_in, __global float *q_rot,
                               uint nh, uint hd, uint src_stride) {
    uint h = get_group_id(0);
    uint tid = get_local_id(0);
    __local float sg[256];
    __global const float *src = q_in + (ulong)h * (ulong)src_stride;
    sg[tid] = (tid < hd) ? src[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    hm_hadamard256(sg, tid);
    if (tid < hd) q_rot[(ulong)h * (ulong)hd + tid] = sg[tid];
}

// rk4v4 decode attention: one work-group per head (256 threads).
// Same softmax/gate structure as hm_qsa_attn_v2_q8, reading the 4-bit K/V.
__kernel void hm_qsa_attn_v2_rk4(__global float *attn, __global float *logits_buf,
                                 __global const float *qn, __global const float *q_full,
                                 __global const uchar *k_q, __global const ushort *k_s,
                                 __global const uchar *v_q, __global const ushort *v_s,
                                 __global const uint *ids, uint use_ids,
                                 uint n_kv, uint n_sel, uint nkv, uint hd, uint group,
                                 uint lstride, float scale) {
    uint h = get_group_id(0);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint kv = h / group;
    __global const float *qh = qn + (ulong)h * (ulong)hd;
    __global float *lg = logits_buf + (ulong)h * (ulong)lstride;
    __local float lb[HM_QSA_ATTN_WG];
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float acc = 0.0f;
        if (t < n_sel) {
            uint id = use_ids ? ids[t] : t;
            ulong cell = (ulong)id * nkv + kv;
            __global const uchar *kr = k_q + cell * 128u;
            __global const ushort *ksr = k_s + cell * 4u;
            for (uint d0 = lane << 2; d0 < hd; d0 += 128u) {
                float sc = fp16_to_f32((ushort)ksr[d0 >> 6]);
                float4 qv = *(__global const float4 *)(qh + d0);
                float k0, k1, k2, k3;
                uchar b0 = kr[d0 >> 1];
                uchar b1 = kr[(d0 + 2u) >> 1];
                uchar c0 = b0 & 15u, c1 = b0 >> 4;
                uchar c2 = b1 & 15u, c3 = b1 >> 4;
                k0 = hm_rk4_levels[c0 & 7u] * ((c0 & 8u) ? -1.0f : 1.0f);
                k1 = hm_rk4_levels[c1 & 7u] * ((c1 & 8u) ? -1.0f : 1.0f);
                k2 = hm_rk4_levels[c2 & 7u] * ((c2 & 8u) ? -1.0f : 1.0f);
                k3 = hm_rk4_levels[c3 & 7u] * ((c3 & 8u) ? -1.0f : 1.0f);
                acc += (qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * sc;
            }
        }
        float s = hm_warp_sum(lb, lane, warp, acc);
        if (lane == 0u && t < n_sel) lg[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lg[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float part = 0.0f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
        float e = exp(lg[t] - mxv);
        lg[t] = e;
        part += e;
    }
    lb[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / lb[0];
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float acc = 0.0f;
    if (tid < hd) {
        for (uint t = 0; t < n_sel; t++) {
            uint id = use_ids ? ids[t] : t;
            ulong cell = (ulong)id * nkv + kv;
            float w = lg[t] * inv;
            __global const uchar *vr = v_q + cell * 128u;
            uchar bb = vr[tid >> 1];
            uchar nib = (tid & 1u) ? (bb >> 4) : (bb & 15u);
            float sc = fp16_to_f32((ushort)v_s[cell * 8u + (tid >> 5)]);
            acc += w * ((float)nib - 7.0f) * sc;
        }
    }
    __global const float *gate = q_full + (ulong)h * 2u * (ulong)hd + hd;
    if (tid < hd) attn[(ulong)h * (ulong)hd + tid] = round_bf16_f32(acc * sigmoid_f(gate[tid]));
}

// ---------------------------------------------------------------------------
// rk4v4 batched prefill / decode kernels: per-token encode, Q rotation,
// all-cell online-softmax attention, selected-cell attention and split-cell
// decode attention over the 4-bit K/V cache.
// ---------------------------------------------------------------------------

// Encode one K row (kr, normed+roped) and one V row (vr) into the packed
// rk4v4 layout at `cell`. 256-thread work-group, hd <= 256.
static inline void hm_rk4_encode_cell(__global const float *kr, __global const float *vr,
                                      __global uchar *k_q, __global ushort *k_s,
                                      __global uchar *v_q, __global ushort *v_s,
                                      __local float *sg, __local uchar *lcode,
                                      __local float *bscale, __local float *rscale,
                                      uint hd, ulong cell, uint tid) {
    sg[tid] = (tid < hd) ? kr[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    hm_hadamard256(sg, tid);
    if (tid < 4u) {
        uint b0 = tid * 64u;
        float ss = 0.0f;
        for (uint j = 0; j < 64u; j++) ss += sg[b0 + j] * sg[b0 + j];
        rscale[tid] = sqrt(ss / 64.0f + 1e-12f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        uint g = tid >> 6;
        float rms = rscale[g];
        float v = sg[tid];
        float z = v / rms;
        float a = fabs(z);
        uint m = 7u;
        for (uint t = 0; t < 7u; t++) {
            if (a <= hm_rk4_thresh[t]) { m = t; break; }
        }
        uchar sign = (z < 0.0f) ? 8u : 0u;
        lcode[tid] = (uchar)(sign | m);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4u) {
        uint b0 = tid * 64u;
        float num = 0.0f, den = 0.0f;
        for (uint j = 0; j < 64u; j++) {
            uchar c = lcode[b0 + j];
            float lv = hm_rk4_levels[c & 7u];
            if (c & 8u) lv = -lv;
            float v = sg[b0 + j];
            num += v * lv;
            den += lv * lv;
        }
        float sc = (den > 0.0f) ? num / den : rscale[tid];
        ushort sh = hm_f32_to_f16(sc);
        k_s[cell * 4u + tid] = sh;
        bscale[tid] = fp16_to_f32(sh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd && (tid & 1u) == 0u) {
        uchar lo = lcode[tid];
        uchar hi = lcode[tid + 1u];
        k_q[cell * 128u + (tid >> 1)] = (uchar)(lo | (hi << 4));
    }
    // ---- V: G32 absmax INT4 (no rotation) ----
    sg[tid] = (tid < hd) ? vr[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8u) {
        uint b0 = tid * 32u;
        float amax = 0.0f;
        for (uint j = 0; j < 32u; j++) amax = fmax(amax, fabs(sg[b0 + j]));
        float d = amax / 7.0f;
        ushort sh = hm_f32_to_f16(d);
        v_s[cell * 8u + tid] = sh;
        bscale[tid] = fp16_to_f32(sh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd) {
        uint g = tid >> 5;
        float d = bscale[g];
        int q = 0;
        if (d > 0.0f) {
            q = (int)round(sg[tid] / d);
            q = q > 7 ? 7 : (q < -7 ? -7 : q);
        }
        lcode[tid] = (uchar)(q + 7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < hd && (tid & 1u) == 0u) {
        uchar lo = lcode[tid];
        uchar hi = lcode[tid + 1u];
        v_q[cell * 128u + (tid >> 1)] = (uchar)(lo | (hi << 4));
    }
}

// Batched KV quantisation: grid = [nkv, m], one work-group per (kv, token).
// kf/vf are per-slot f32 scratch rows `k_stride`/`v_stride` floats apart.
__kernel void hm_qsa_kv_quant_rk4_mt(__global const float *kf, __global const float *vf,
                                     __global uchar *k_q, __global ushort *k_s,
                                     __global uchar *v_q, __global ushort *v_s,
                                     uint nkv, uint hd, uint pos0,
                                     uint k_stride, uint v_stride) {
    uint kv = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    __local float sg[256];
    __local uchar lcode[256];
    __local float bscale[8];
    __local float rscale[4];
    ulong cell = (ulong)(pos0 + b) * nkv + kv;
    __global const float *kr = kf + (ulong)b * (ulong)k_stride + (ulong)kv * hd;
    __global const float *vr = vf + (ulong)b * (ulong)v_stride + (ulong)kv * hd;
    hm_rk4_encode_cell(kr, vr, k_q, k_s, v_q, v_s, sg, lcode, bscale, rscale, hd, cell, tid);
}

// Batched rk4v4 Q rotation: grid = [nh, m]; q_in is [m][row_stride] with head
// h at h * src_stride, writes rotated queries to q_rot[b * row_stride + h*hd].
__kernel void hm_qsa_q_rot_rk4_mt(__global const float *q_in, __global float *q_rot,
                                  uint nh, uint hd, uint src_stride, uint row_stride) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    __local float sg[256];
    __global const float *src = q_in + (ulong)b * (ulong)row_stride + (ulong)h * (ulong)src_stride;
    sg[tid] = (tid < hd) ? src[tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    hm_hadamard256(sg, tid);
    if (tid < hd)
        q_rot[(ulong)b * (ulong)row_stride + (ulong)h * (ulong)hd + tid] = sg[tid];
}

// Batched hm_qsa_norm_rope_m for quantized KV: K rows live in per-slot f32
// scratch (`k_buf`, stride floats apart) and are normed+roped in place; Q/IQ
// go to the per-slot workspace at the same `stride`; the block pool and dead
// key jobs match hm_qsa_norm_rope_mt.
__kernel void hm_qsa_norm_rope_mt_q(
    __global const float *rope_tab,
    __global float *k_buf, __global const float *gk,
    __global float *dst_q, __global const float *src_q, __global const float *gq,
    __global float *dst_i, __global const float *gi,
    __global float *dead, __global const float *src_d, __global const float *gd,
    __global const double *inv_freq,
    uint nkv, uint nh, uint ikh, uint hd, uint idim, uint n_rot, uint pos0, float eps,
    __global ushort *pooled, __global const ushort *raw_cache, uint rblock, uint stride) {
    uint g = get_group_id(0);
    uint b = get_group_id(1);
    uint pos = pos0 + b;
    uint n_kv = pos + 1u;
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __local float rowbuf[256];
    if (g < nkv) {
        __global float *kslot = k_buf + (ulong)b * (ulong)stride + (ulong)g * hd;
        hm_norm_rope_job(kslot, kslot, gk, inv_freq, hd, hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh) {
        uint h = g - nkv;
        hm_norm_rope_job(dst_q + (ulong)b * (ulong)stride + (ulong)h * hd,
                         src_q + (ulong)b * (ulong)stride + (ulong)h * 2u * hd, gq, inv_freq,
                         hd, 2u * hd, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (g < nkv + nh + ikh) {
        uint h = g - nkv - nh;
        hm_norm_rope_job(dst_i + (ulong)b * (ulong)stride + (ulong)h * idim,
                         dst_i + (ulong)b * (ulong)stride + (ulong)h * idim, gi, inv_freq,
                         idim, idim, n_rot, pos, eps, lid, lb, rowbuf, rope_tab);
    } else if (pos == 0u) {
        hm_norm_rope_job(dead, src_d, gd, inv_freq, idim, idim, n_rot, 0u, eps, lid, lb, rowbuf, rope_tab);
    } else if (n_kv % rblock == 0u) {
        uint block = n_kv / rblock - 1u;
        uint block_pos = block * rblock;
        __global const ushort *base = raw_cache + (ulong)block * rblock * idim;
        double ss = 0.0;
        for (uint d = lid; d < idim; d += HM_WG) {
            float m = 0.0f;
            for (uint i = 0; i < rblock; i++) m += bf16_to_f32(base[i * idim + d]);
            m /= (float)rblock;
            rowbuf[d] = m;
            double v = (double)m;
            ss += v * v;
        }
        lb[lid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_WG / 2; s > 0; s >>= 1) {
            if (lid < s) lb[lid] += lb[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv = (float)(1.0 / sqrt(lb[0] / (double)idim + (double)eps));
        for (uint d = lid; d < idim; d += HM_WG)
            rowbuf[d] = rowbuf[d] * inv * gd[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        uint hrot = n_rot >> 1;
        __global const float *cs = rope_tab ? rope_tab + (ulong)block_pos * (ulong)(hrot * 2u) : 0;
        for (uint i = lid; i < hrot; i += HM_WG) {
            float c, s;
            if (cs) {
                c = cs[i];
                s = cs[hrot + i];
            } else {
                double ang = (double)block_pos * inv_freq[i];
                c = (float)cos(ang);
                s = (float)sin(ang);
            }
            float a = rowbuf[i];
            float bq = rowbuf[i + hrot];
            rowbuf[i] = a * c - bq * s;
            rowbuf[i + hrot] = a * s + bq * c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __global ushort *out = pooled + (ulong)block * idim;
        for (uint d = lid; d < idim; d += HM_WG) out[d] = (ushort)(as_uint(round_bf16_f32(rowbuf[d])) >> 16);
    }
}

static inline float hm_rk4_kval(__global const uchar *kr, uint d) {
    uchar b = kr[d >> 1];
    uchar c = (d & 1u) ? (b >> 4) : (b & 15u);
    float lv = hm_rk4_levels[c & 7u];
    return (c & 8u) ? -lv : lv;
}

static inline float hm_rk4_vval(__global const uchar *vr, __global const ushort *v_s,
                                ulong cell, uint d) {
    uchar b = vr[d >> 1];
    uchar nib = (d & 1u) ? (b >> 4) : (b & 15u);
    float sc = fp16_to_f32((ushort)v_s[cell * 8u + (d >> 5)]);
    return ((float)nib - 7.0f) * sc;
}

// Batched all-cells rk4v4 attention: grid = [nh, m], one 256-thread work-group
// per (head, token), online block softmax over 256-key blocks (same structure
// as hm_qsa_attn_v2_mt).
__kernel void hm_qsa_attn_v2_rk4_mt(__global float *attn, __global const float *qn,
                                    __global const float *q_full,
                                    __global const uchar *k_q, __global const ushort *k_s,
                                    __global const uchar *v_q, __global const ushort *v_s,
                                    uint pos0, uint nkv, uint hd, uint group,
                                    float scale, uint stride) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint kv = h / group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h * (ulong)hd;
    __local float sc[256];
    __local float red[HM_QSA_ATTN_WG];
    __local float ovred[(HM_QSA_ATTN_WG / 32) * 256];
    int fast = ((hd & 127u) == 0u) && (hd <= 256u);
    float4 qv0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    if (fast) {
        qv0 = *(__global const float4 *)(qh + (lane << 2));
        if (hd > 128u) qv1 = *(__global const float4 *)(qh + (lane << 2) + 128u);
    }
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    float o_run = 0.0f;
    float4 va0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 va1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint base = 0; base < n_kv; base += 256u) {
        uint nb = min(256u, n_kv - base);
        uint niter = (nb + nwarps - 1u) / nwarps;
        for (uint it = 0; it < niter; it++) {
            uint t = it * nwarps + warp;
            float a = 0.0f;
            if (t < nb) {
                ulong cell = (ulong)(base + t) * nkv + kv;
                __global const uchar *kr = k_q + cell * 128u;
                __global const ushort *ksr = k_s + cell * 4u;
                if (fast) {
                    uint d0 = lane << 2;
                    float s0 = fp16_to_f32((ushort)ksr[d0 >> 6]);
                    uchar bb = kr[d0 >> 1];
                    a += (qv0.x * hm_rk4_levels[bb & 15u & 7u] * ((bb & 8u) ? -1.0f : 1.0f) +
                          qv0.y * hm_rk4_levels[(bb >> 4) & 7u] * ((bb & 0x80u) ? -1.0f : 1.0f)) * s0;
                    uchar b1 = kr[(d0 >> 1) + 1u];
                    a += (qv0.z * hm_rk4_levels[b1 & 7u] * ((b1 & 8u) ? -1.0f : 1.0f) +
                          qv0.w * hm_rk4_levels[(b1 >> 4) & 7u] * ((b1 & 0x80u) ? -1.0f : 1.0f)) * s0;
                    if (hd > 128u) {
                        uint d1 = d0 + 128u;
                        float s1 = fp16_to_f32((ushort)ksr[d1 >> 6]);
                        uchar c0 = kr[d1 >> 1];
                        a += (qv1.x * hm_rk4_levels[c0 & 7u] * ((c0 & 8u) ? -1.0f : 1.0f) +
                              qv1.y * hm_rk4_levels[(c0 >> 4) & 7u] * ((c0 & 0x80u) ? -1.0f : 1.0f)) * s1;
                        uchar c1 = kr[(d1 >> 1) + 1u];
                        a += (qv1.z * hm_rk4_levels[c1 & 7u] * ((c1 & 8u) ? -1.0f : 1.0f) +
                              qv1.w * hm_rk4_levels[(c1 >> 4) & 7u] * ((c1 & 0x80u) ? -1.0f : 1.0f)) * s1;
                    }
                } else {
                    for (uint d = lane; d < hd; d += 32u) {
                        float scg = fp16_to_f32((ushort)ksr[d >> 6]);
                        a += qh[d] * hm_rk4_kval(kr, d) * scg;
                    }
                }
            }
            float s = hm_warp_sum(red, lane, warp, a);
            if (lane == 0u && t < nb) sc[t] = s * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float vmax = -3.402823466e+38f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) vmax = max(vmax, sc[t]);
        red[tid] = vmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] = max(red[tid], red[tid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float nm = max(m_run, red[0]);
        float rescale = (m_run > -1e30f) ? exp(m_run - nm) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        float psum = 0.0f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) {
            float e = exp(sc[t] - nm);
            sc[t] = e;
            psum += e;
        }
        red[tid] = psum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        l_run = l_run * rescale + red[0];
        m_run = nm;
        if (fast) {
            va0.x *= rescale; va0.y *= rescale; va0.z *= rescale; va0.w *= rescale;
            va1.x *= rescale; va1.y *= rescale; va1.z *= rescale; va1.w *= rescale;
            for (uint t = warp; t < nb; t += nwarps) {
                float w = sc[t];
                ulong cell = (ulong)(base + t) * nkv + kv;
                __global const uchar *vr = v_q + cell * 128u;
                __global const ushort *vsr = v_s + cell * 8u;
                uint d0 = lane << 2;
                float s0 = fp16_to_f32((ushort)vsr[d0 >> 5]);
                uchar eb = vr[d0 >> 1];
                va0.x += w * (((float)(int)(eb & 15u) - 7.0f) * s0);
                va0.y += w * (((float)(int)(eb >> 4) - 7.0f) * s0);
                uchar eb1 = vr[(d0 >> 1) + 1u];
                va0.z += w * (((float)(int)(eb1 & 15u) - 7.0f) * s0);
                va0.w += w * (((float)(int)(eb1 >> 4) - 7.0f) * s0);
                if (hd > 128u) {
                    uint d1 = d0 + 128u;
                    float s1 = fp16_to_f32((ushort)vsr[d1 >> 5]);
                    uchar fb = vr[d1 >> 1];
                    va1.x += w * (((float)(int)(fb & 15u) - 7.0f) * s1);
                    va1.y += w * (((float)(int)(fb >> 4) - 7.0f) * s1);
                    uchar fb1 = vr[(d1 >> 1) + 1u];
                    va1.z += w * (((float)(int)(fb1 & 15u) - 7.0f) * s1);
                    va1.w += w * (((float)(int)(fb1 >> 4) - 7.0f) * s1);
                }
            }
        } else {
            o_run *= rescale;
            if (tid < hd) {
                for (uint t = 0; t < nb; t++) {
                    ulong cell = (ulong)(base + t) * nkv + kv;
                    o_run += sc[t] * hm_rk4_vval(v_q + cell * 128u, v_s, cell, tid);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (fast) {
        uint d0 = lane << 2;
        *(__local float4 *)(ovred + warp * 256u + d0) = va0;
        if (hd > 128u) *(__local float4 *)(ovred + warp * 256u + d0 + 128u) = va1;
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc = 0.0f;
            for (uint w = 0; w < nwarps; w++) acc += ovred[w * 256u + d];
            attn_b[(ulong)h * (ulong)hd + d] = round_bf16_f32((acc / l_run) * sigmoid_f(gate[d]));
        }
    } else if (tid < hd) {
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        attn_b[(ulong)h * (ulong)hd + tid] = round_bf16_f32((o_run / l_run) * sigmoid_f(gate[tid]));
    }
}

// Batched int8 / k8v4 attention (prefill chunks and sparse prefill): grid =
// [nh, m], one 256-thread work-group per (head, token); online block softmax
// over 256-key blocks. `use_ids` = 0 attends cells 0..n_kv-1 (dense chunk),
// 1 attends the selected cells ids[b*id_stride + t], n_sel = min(n_kv, id_stride).
// K is int8 with a fp16 scale per 64 values; V is int8 per 64 (mode 1) or
// FWHT + q4_0-style 32-blocks (mode 2). Arithmetic matches hm_qsa_attn_v2_q8.
__kernel void hm_qsa_attn_v2_q8_mt(__global float *attn, __global const uint *ids,
                                   __global const float *qn, __global const float *q_full,
                                   __global const char *k_q, __global const ushort *k_s,
                                   __global const uchar *v_q, __global const ushort *v_s,
                                   uint pos0, uint nkv, uint hd, uint group, uint id_stride,
                                   float scale, uint stride, uint mode, uint use_ids) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint n_sel = use_ids ? min(n_kv, id_stride) : n_kv;
    uint kv = h / group;
    uint ngrp = hd >> 6;
    uint nblk = hd >> 5;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float sc[256];
    __local float red[HM_QSA_ATTN_WG];
    __local float ovred[(HM_QSA_ATTN_WG / 32) * 256];
    __local float ov[256];
    int fast = ((hd & 127u) == 0u) && (hd <= 256u);
    float4 qv0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    if (fast) {
        qv0 = *(__global const float4 *)(qh + (lane << 2));
        if (hd > 128u) qv1 = *(__global const float4 *)(qh + (lane << 2) + 128u);
    }
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    float o_run = 0.0f;
    float4 va0 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float4 va1 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint base = 0; base < n_sel; base += 256u) {
        uint nb = min(256u, n_sel - base);
        uint niter = (nb + nwarps - 1u) / nwarps;
        for (uint it = 0; it < niter; it++) {
            uint t = it * nwarps + warp;
            float a = 0.0f;
            if (t < nb) {
                uint id = use_ids ? idb[base + t] : (base + t);
                ulong cell = (ulong)id * nkv + kv;
                __global const char *kr = k_q + cell * hd;
                __global const ushort *ksr = k_s + cell * ngrp;
                if (fast) {
                    uint d0 = lane << 2;
                    float s0 = fp16_to_f32((ushort)ksr[d0 >> 6]);
                    char4 k0 = *(__global const char4 *)(kr + d0);
                    a += (qv0.x * (float)k0.x + qv0.y * (float)k0.y + qv0.z * (float)k0.z +
                          qv0.w * (float)k0.w) * s0;
                    if (hd > 128u) {
                        uint d1 = d0 + 128u;
                        float s1 = fp16_to_f32((ushort)ksr[d1 >> 6]);
                        char4 k1 = *(__global const char4 *)(kr + d1);
                        a += (qv1.x * (float)k1.x + qv1.y * (float)k1.y + qv1.z * (float)k1.z +
                              qv1.w * (float)k1.w) * s1;
                    }
                } else {
                    for (uint d = lane; d < hd; d += 32u) {
                        float scg = fp16_to_f32((ushort)ksr[d >> 6]);
                        a += qh[d] * (float)kr[d] * scg;
                    }
                }
            }
            float s = hm_warp_sum(red, lane, warp, a);
            if (lane == 0u && t < nb) sc[t] = s * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float vmax = -3.402823466e+38f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) vmax = max(vmax, sc[t]);
        red[tid] = vmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] = max(red[tid], red[tid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float nm = max(m_run, red[0]);
        float rescale = (m_run > -1e30f) ? exp(m_run - nm) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        float psum = 0.0f;
        for (uint t = tid; t < nb; t += HM_QSA_ATTN_WG) {
            float e = exp(sc[t] - nm);
            sc[t] = e;
            psum += e;
        }
        red[tid] = psum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        l_run = l_run * rescale + red[0];
        m_run = nm;
        if (fast) {
            va0.x *= rescale; va0.y *= rescale; va0.z *= rescale; va0.w *= rescale;
            va1.x *= rescale; va1.y *= rescale; va1.z *= rescale; va1.w *= rescale;
            for (uint t = warp; t < nb; t += nwarps) {
                float w = sc[t];
                uint id = use_ids ? idb[base + t] : (base + t);
                ulong cell = (ulong)id * nkv + kv;
                if (mode == 1u) {
                    __global const char *vr = (__global const char *)v_q + cell * hd;
                    __global const ushort *vsr = v_s + cell * ngrp;
                    uint d0 = lane << 2;
                    float s0 = fp16_to_f32((ushort)vsr[d0 >> 6]);
                    char4 v0 = *(__global const char4 *)(vr + d0);
                    va0.x += w * (float)v0.x * s0;
                    va0.y += w * (float)v0.y * s0;
                    va0.z += w * (float)v0.z * s0;
                    va0.w += w * (float)v0.w * s0;
                    if (hd > 128u) {
                        uint d1 = d0 + 128u;
                        float s1 = fp16_to_f32((ushort)vsr[d1 >> 6]);
                        char4 v1 = *(__global const char4 *)(vr + d1);
                        va1.x += w * (float)v1.x * s1;
                        va1.y += w * (float)v1.y * s1;
                        va1.z += w * (float)v1.z * s1;
                        va1.w += w * (float)v1.w * s1;
                    }
                } else {
                    uint d0 = lane << 2;
                    __global const uchar *blk = v_q + (cell * nblk + (d0 >> 5)) * 18u;
                    float dsc = fp16_to_f32((ushort)(blk[0] | ((ushort)blk[1] << 8)));
                    uint off = d0 & 31u;
                    uchar4 n4 = *(__global const uchar4 *)(blk + 2u + (off & 15u));
                    float n0, n1, n2, n3;
                    if (off < 16u) {
                        n0 = (float)(int)(n4.x & 15u); n1 = (float)(int)(n4.y & 15u);
                        n2 = (float)(int)(n4.z & 15u); n3 = (float)(int)(n4.w & 15u);
                    } else {
                        n0 = (float)(int)(n4.x >> 4); n1 = (float)(int)(n4.y >> 4);
                        n2 = (float)(int)(n4.z >> 4); n3 = (float)(int)(n4.w >> 4);
                    }
                    va0.x += w * (n0 - 8.0f) * dsc;
                    va0.y += w * (n1 - 8.0f) * dsc;
                    va0.z += w * (n2 - 8.0f) * dsc;
                    va0.w += w * (n3 - 8.0f) * dsc;
                    if (hd > 128u) {
                        uint d1 = d0 + 128u;
                        __global const uchar *blk1 = v_q + (cell * nblk + (d1 >> 5)) * 18u;
                        float dsc1 = fp16_to_f32((ushort)(blk1[0] | ((ushort)blk1[1] << 8)));
                        uint off1 = d1 & 31u;
                        uchar4 m4 = *(__global const uchar4 *)(blk1 + 2u + (off1 & 15u));
                        float m0, m1, m2, m3;
                        if (off1 < 16u) {
                            m0 = (float)(int)(m4.x & 15u); m1 = (float)(int)(m4.y & 15u);
                            m2 = (float)(int)(m4.z & 15u); m3 = (float)(int)(m4.w & 15u);
                        } else {
                            m0 = (float)(int)(m4.x >> 4); m1 = (float)(int)(m4.y >> 4);
                            m2 = (float)(int)(m4.z >> 4); m3 = (float)(int)(m4.w >> 4);
                        }
                        va1.x += w * (m0 - 8.0f) * dsc1;
                        va1.y += w * (m1 - 8.0f) * dsc1;
                        va1.z += w * (m2 - 8.0f) * dsc1;
                        va1.w += w * (m3 - 8.0f) * dsc1;
                    }
                }
            }
        } else {
            o_run *= rescale;
            if (tid < hd) {
                for (uint t = 0; t < nb; t++) {
                    uint id = use_ids ? idb[base + t] : (base + t);
                    ulong cell = (ulong)id * nkv + kv;
                    float w = sc[t];
                    if (mode == 1u) {
                        __global const char *vr = (__global const char *)v_q + cell * hd;
                        float s0 = fp16_to_f32((ushort)v_s[cell * ngrp + (tid >> 6)]);
                        o_run += w * (float)vr[tid] * s0;
                    } else {
                        __global const uchar *blk = v_q + (cell * nblk + (tid >> 5)) * 18u;
                        float dsc = fp16_to_f32((ushort)(blk[0] | ((ushort)blk[1] << 8)));
                        uint j = tid & 31u;
                        uchar bb = blk[2u + (j & 15u)];
                        uchar nib = (j < 16u) ? (bb & 15u) : (bb >> 4);
                        o_run += w * (((float)nib - 8.0f) * dsc);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (fast) {
        uint d0 = lane << 2;
        *(__local float4 *)(ovred + warp * 256u + d0) = va0;
        if (hd > 128u) *(__local float4 *)(ovred + warp * 256u + d0 + 128u) = va1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc = 0.0f;
            for (uint w = 0; w < nwarps; w++) acc += ovred[w * 256u + d];
            ov[d] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (mode == 2u) {
            for (uint len = 1u; len < 256u; len <<= 1) {
                if (tid < 128u) {
                    uint blk = tid / len;
                    uint j = tid - blk * len;
                    uint i0 = (blk * len << 1) + j;
                    uint i1 = i0 + len;
                    float a = ov[i0];
                    float bv = ov[i1];
                    ov[i0] = a + bv;
                    ov[i1] = a - bv;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) ov[d] *= 0.0625f;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG)
            attn_b[(ulong)h * (ulong)hd + d] = round_bf16_f32((ov[d] / l_run) * sigmoid_f(gate[d]));
    } else if (tid < hd) {
        __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
        attn_b[(ulong)h * (ulong)hd + tid] =
            round_bf16_f32((o_run / l_run) * sigmoid_f(gate[tid]));
    }
}

// Batched selected-cell rk4v4 attention (sparse prefill / verify windows):
// grid = [nh, m], one 256-thread work-group per (head, token); ids[b*id_stride+t]
// lists the attended cells, n_sel = min(pos0+b+1, id_stride).
__kernel void hm_qsa_attn_v2_rk4_sel_mt(__global float *attn, __global const uint *ids,
                                        __global const float *qn, __global const float *q_full,
                                        __global const uchar *k_q, __global const ushort *k_s,
                                        __global const uchar *v_q, __global const ushort *v_s,
                                        uint pos0, uint nkv, uint hd, uint group,
                                        uint id_stride, float scale, uint stride) {
    uint h = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint kv = h / group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lb[HM_QSA_ATTN_WG];
    __local float lgl[HM_QSA_MAXSEL];
    uint niter = (n_sel + nwarps - 1u) / nwarps;
    for (uint it = 0; it < niter; it++) {
        uint t = it * nwarps + warp;
        float acc = 0.0f;
        if (t < n_sel) {
            uint id = idb[t];
            ulong cell = (ulong)id * nkv + kv;
            __global const uchar *kr = k_q + cell * 128u;
            __global const ushort *ksr = k_s + cell * 4u;
            for (uint d = lane; d < hd; d += 32u) {
                float scg = fp16_to_f32((ushort)ksr[d >> 6]);
                acc += qh[d] * hm_rk4_kval(kr, d) * scg;
            }
        }
        float s = hm_warp_sum(lb, lane, warp, acc);
        if (lane == 0u && t < n_sel) lgl[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) mx = max(mx, lgl[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float part = 0.0f;
    for (uint t = tid; t < n_sel; t += HM_QSA_ATTN_WG) {
        float e = exp(lgl[t] - mxv);
        lgl[t] = e;
        part += e;
    }
    lb[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HM_QSA_ATTN_WG / 2; s > 0; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const float *gate = qfull_b + (ulong)h * 2u * (ulong)hd + hd;
    if (tid < hd) {
        float acc = 0.0f;
        for (uint t = 0; t < n_sel; t++) {
            uint id = idb[t];
            ulong cell = (ulong)id * nkv + kv;
            acc += (lgl[t] * inv) * hm_rk4_vval(v_q + cell * 128u, v_s, cell, tid);
        }
        attn_b[(ulong)h * (ulong)hd + tid] = round_bf16_f32(acc * sigmoid_f(gate[tid]));
    }
}

// Split-cell decode attention over the rk4v4 cache (mirrors hm_qsa_attn_dec):
// grid = [nh, nsplits], partial layout [head][split][hd+4]; merge with
// hm_qsa_attn_dec_merge.
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void hm_qsa_attn_dec_rk4(__global float *part, __global const uint *ids,
                                  __global const float *qn,
                                  __global const uchar *k_q, __global const ushort *k_s,
                                  __global const uchar *v_q, __global const ushort *v_s,
                                  uint pos0, uint nkv, uint hd, uint group,
                                  uint id_stride, uint nsplits, float scale, uint pstride,
                                  uint use_ids) {
    uint h = get_group_id(0);
    uint sp = get_group_id(1);
    uint tid = get_local_id(0);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = get_local_size(0) >> 5;
    uint n_kv = pos0 + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint t0 = (uint)(((ulong)n_sel * (ulong)sp) / (ulong)nsplits);
    uint t1 = (uint)(((ulong)n_sel * (ulong)(sp + 1u)) / (ulong)nsplits);
    uint ns = t1 - t0;
    uint kv = h / group;
    __global const float *qh = qn + (ulong)h * (ulong)hd;
    __global float *pp = part + (ulong)(h * nsplits + sp) * (ulong)pstride;
    __local float lgl[HM_QSA_DEC_MAXNS];
    __local float lb[256];
    if (ns == 0u) {
        if (tid == 0u) {
            pp[hd] = -3.402823466e+38f;
            pp[hd + 1u] = 0.0f;
        }
        return;
    }
    for (uint t = warp; t < ns; t += nwarps) {
        uint id = use_ids ? ids[t0 + t] : (t0 + t);
        ulong cell = (ulong)id * nkv + kv;
        __global const uchar *kr = k_q + cell * 128u;
        __global const ushort *ksr = k_s + cell * 4u;
        float acc = 0.0f;
        for (uint d = lane; d < hd; d += 32u) {
            float scg = fp16_to_f32((ushort)ksr[d >> 6]);
            acc += qh[d] * hm_rk4_kval(kr, d) * scg;
        }
        float s = sub_group_reduce_add(acc);
        if (lane == 0u) lgl[t] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -3.402823466e+38f;
    for (uint t = tid; t < ns; t += 256u) mx = max(mx, lgl[t]);
    lb[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) lb[tid] = max(lb[tid], lb[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mxv = lb[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float prt = 0.0f;
    for (uint t = tid; t < ns; t += 256u) {
        float e = exp(lgl[t] - mxv);
        lgl[t] = e;
        prt += e;
    }
    lb[tid] = prt;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) lb[tid] += lb[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) {
        pp[hd] = mxv;
        pp[hd + 1u] = lb[0];
    }
    for (uint d = tid; d < hd; d += 256u) {
        float acc = 0.0f;
        for (uint t = 0; t < ns; t++) {
            uint id = use_ids ? ids[t0 + t] : (t0 + t);
            ulong cell = (ulong)id * nkv + kv;
            acc += lgl[t] * hm_rk4_vval(v_q + cell * 128u, v_s, cell, d);
        }
        pp[d] = acc;
    }
}

// Grouped rk4v4 selected-cell attention (8 heads per work-group, mirroring
// hm_qsa_attn_v2_sel_grp8b): the K/V rows of a cell are decoded once and
// shared by all 8 query heads of its kv head. grid = [nkv, m].
__kernel void hm_qsa_attn_v2_rk4_sel_grp8b(__global float *attn, __global const uint *ids,
                                           __global const float *qn, __global const float *q_full,
                                           __global const uchar *k_q, __global const ushort *k_s,
                                           __global const uchar *v_q, __global const ushort *v_s,
                                           uint pos0, uint nkv, uint hd, uint group,
                                           uint id_stride, float scale, uint stride) {
    uint kv = get_group_id(0);
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint n_kv = pos0 + b + 1u;
    uint n_sel = min(n_kv, id_stride);
    uint h0 = kv * group;
    __global const float *qn_b = qn + (ulong)b * (ulong)stride;
    __global const float *qfull_b = q_full + (ulong)b * (ulong)stride;
    __global float *attn_b = attn + (ulong)b * (ulong)stride;
    __global const float *qh = qn_b + (ulong)h0 * (ulong)hd;
    __global const uint *idb = ids + (ulong)b * (ulong)id_stride;
    __local float lgl[HM_QSA_HG8][HM_QSA_HALF];
    __local float lb2[HM_QSA_HG8][32];
    __local float lms[HM_QSA_HG8];
    __local float lls[HM_QSA_HG8];

    uint sgs = get_sub_group_size();
    uint sl = get_sub_group_local_id();
    uint team = get_sub_group_id();
    uint nteams = get_num_sub_groups();
    float mm[HM_QSA_HG8], lm[HM_QSA_HG8], am[HM_QSA_HG8];
    for (uint h = 0; h < HM_QSA_HG8; h++) {
        mm[h] = -3.402823466e+38f;
        lm[h] = 0.0f;
        am[h] = 0.0f;
    }
    uint npass = (n_sel + HM_QSA_HALF - 1u) / HM_QSA_HALF;
    for (uint pass = 0; pass < npass; pass++) {
        uint t0 = pass * HM_QSA_HALF;
        uint t1 = min(n_sel, t0 + HM_QSA_HALF);
        uint ns = t1 - t0;
        if (pass > 0u) barrier(CLK_LOCAL_MEM_FENCE);

        // Phase 1: one sub-group per cell, decode K once, score all 8 heads.
        uint niter = (ns + nteams - 1u) / nteams;
        for (uint it = 0; it < niter; it++) {
            uint t = t0 + it * nteams + team;
            if (t >= t1) break;
            uint id = idb[t];
            ulong cell = (ulong)id * nkv + kv;
            __global const uchar *kr = k_q + cell * 128u;
            __global const ushort *ksr = k_s + cell * 4u;
            float p[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) p[h] = 0.0f;
            for (uint d0 = sl << 2; d0 < hd; d0 += sgs << 2) {
                float scg = fp16_to_f32((ushort)ksr[d0 >> 6]);
                float k0 = hm_rk4_kval(kr, d0);
                float k1 = hm_rk4_kval(kr, d0 + 1u);
                float k2 = hm_rk4_kval(kr, d0 + 2u);
                float k3 = hm_rk4_kval(kr, d0 + 3u);
                for (uint h = 0; h < HM_QSA_HG8; h++) {
                    float4 qv = *(__global const float4 *)(qh + (ulong)h * (ulong)hd + d0);
                    p[h] += (qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * scg;
                }
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                float v = sub_group_reduce_add(p[h]);
                if (sl == 0u) lgl[h][t - t0] = v * scale;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phases 2-3: all heads at once, a 32-work-item team per head.
        uint hh = tid >> 5;
        uint jj = tid & 31u;
        float mx = -3.402823466e+38f;
        for (uint t = jj; t < ns; t += 32u) mx = max(mx, lgl[hh][t]);
        lb2[hh][jj] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (jj < s) lb2[hh][jj] = max(lb2[hh][jj], lb2[hh][jj + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float mxv = lb2[hh][0];
        barrier(CLK_LOCAL_MEM_FENCE);
        float part = 0.0f;
        for (uint t = jj; t < ns; t += 32u) {
            float e = exp(lgl[hh][t] - mxv);
            lgl[hh][t] = e;
            part += e;
        }
        lb2[hh][jj] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (jj < s) lb2[hh][jj] += lb2[hh][jj + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (jj == 0u) {
            lms[hh] = mxv;
            lls[hh] = lb2[hh][0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float invh[HM_QSA_HG8];
        for (uint h = 0; h < HM_QSA_HG8; h++) invh[h] = 1.0f / lls[h];

        // Phase 4: weighted sum of V rows over the pass, decode V once per dim.
        for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
            float acc[HM_QSA_HG8];
            for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] = 0.0f;
            for (uint t = 0; t < ns; t++) {
                uint id = idb[t0 + t];
                ulong cell = (ulong)id * nkv + kv;
                float v = hm_rk4_vval(v_q + cell * 128u, v_s, cell, d);
                for (uint h = 0; h < HM_QSA_HG8; h++) acc[h] += (lgl[h][t] * invh[h]) * v;
            }
            for (uint h = 0; h < HM_QSA_HG8; h++) {
                if (pass == 0u) {
                    mm[h] = lms[h];
                    lm[h] = lls[h];
                    am[h] = acc[h];
                } else {
                    float mn = max(mm[h], lms[h]);
                    float c0 = lm[h] * exp(mm[h] - mn);
                    float c1 = lls[h] * exp(lms[h] - mn);
                    am[h] = (c0 * am[h] + c1 * acc[h]) / (c0 + c1);
                    mm[h] = mn;
                    lm[h] = c0 + c1;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint d = tid; d < hd; d += HM_QSA_ATTN_WG) {
        for (uint h = 0; h < HM_QSA_HG8; h++) {
            __global const float *gate = qfull_b + (ulong)(h0 + h) * 2u * (ulong)hd + hd;
            attn_b[(ulong)(h0 + h) * (ulong)hd + d] = round_bf16_f32(am[h] * sigmoid_f(gate[d]));
        }
    }
}

// Batched draft K/V-only prefill helpers (grid.x over tokens or dims).
__kernel void hm_mtp_kv_norm_b(
    __global const float *r_src, uint r_stride,
    __global const float *emb_src,
    __global const float *gh, __global const float *ge,
    __global float *hnq, __global float *enq,
    uint hc_dim, uint n, float eps) {
    uint b = get_group_id(0);
    uint lid = get_local_id(0);
    uint wg = get_local_size(0);
    __local double lb[64];
    __global const float *row = r_src + (ulong)b * r_stride;
    double ss = 0.0;
    for (uint d = lid; d < hc_dim; d += wg) { double v = (double)row[d]; ss += v * v; }
    lb[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = wg >> 1; s > 0; s >>= 1) { if (lid < s) lb[lid] += lb[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float inv = (float)(1.0 / sqrt(lb[0] / (double)hc_dim + (double)eps));
    for (uint d = lid; d < hc_dim; d += wg) {
        float v = row[d] * inv * gh[d];
        hnq[(ulong)b * hc_dim + d] = round_bf16_f32(v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const float *erow = emb_src + (ulong)b * n;
    double es = 0.0;
    for (uint d = lid; d < n; d += wg) { double v = (double)erow[d]; es += v * v; }
    lb[lid] = es;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = wg >> 1; s > 0; s >>= 1) { if (lid < s) lb[lid] += lb[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float einv = (float)(1.0 / sqrt(lb[0] / (double)n + (double)eps));
    for (uint d = lid; d < n; d += wg) {
        float v = erow[d] * einv * ge[d];
        enq[(ulong)b * n + d] = round_bf16_f32(v);
    }
}

__kernel void hm_mtp_kv_add_b(__global float *dst, __global const float *h,
                              __global const float *e, uint n, uint hc) {
    uint b = get_group_id(1);
    uint i = get_global_id(0);
    if (i >= n) return;
    __global float *d = dst + (ulong)b * n * hc;
    __global const float *hh = h + (ulong)b * n * hc;
    __global const float *ee = e + (ulong)b * n;
    float ev = ee[i];
    for (uint c = 0; c < hc; c++) d[(ulong)c * n + i] = round_bf16_f32(hh[(ulong)c * n + i] + ev);
}

__kernel void hm_mtp_kv_rope_b(
    __global const float *rope_tab, __global float *k_base, __global const float *gk,
    __global const double *inv_freq, uint nkv, uint hd, uint n_rot,
    uint pos0, float eps, uint slot_stride) {
    uint g = get_group_id(0);
    uint b = get_group_id(1);
    if (g >= nkv) return;
    __global float *kslot = k_base + (ulong)b * slot_stride + (ulong)g * hd;
    __local double lb[HM_WG];
    __local float rowbuf[256];
    hm_norm_rope_job(kslot, kslot, gk, inv_freq, hd, hd, n_rot, pos0 + b, eps,
                     get_local_id(0), lb, rowbuf, rope_tab);
}
