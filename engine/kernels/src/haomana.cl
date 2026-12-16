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
__kernel void hm_qsa_pool_block(__global float *pooled, __global const float *raw_cache,
                                __global const float *gamma, __global const double *inv_freq,
                                uint block, uint block_pos, uint rblock,
                                uint dim, uint n_rot, float eps) {
    uint lid = get_local_id(0);
    __local float row[256];
    __local double lb[HM_WG];
    __global const float *base = raw_cache + (ulong)block * rblock * dim;
    double ss = 0.0;
    for (uint d = lid; d < dim; d += HM_WG) {
        float m = 0.0f;
        for (uint i = 0; i < rblock; i++) m += base[i * dim + d];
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
    __global float *out = pooled + (ulong)block * dim;
    for (uint d = lid; d < dim; d += HM_WG) out[d] = row[d];
}

// Indexer block score: sum over indexer heads of max(dot(q_head, key), 0).
// Workgroup b in [0, n_bid] scores pooled[b] (or the dead key at b == n_bid).
__kernel void hm_qsa_idx_score(__global float *scores,
                               __global const float *q_idx,
                               __global const float *pooled,
                               __global const float *dead,
                               uint idim, uint ikh, uint n_bid) {
    uint b = get_group_id(0);
    if (b > n_bid) return;
    uint lid = get_local_id(0);
    __local float buf[HM_WG];
    __global const float *key = (b < n_bid) ? pooled + (ulong)b * idim : dead;
    float total = 0.0f;
    for (uint h = 0; h < ikh; h++) {
        __global const float *qr = q_idx + (ulong)h * idim;
        float acc = 0.0f;
        for (uint d = lid; d < idim; d += HM_WG) acc += qr[d] * key[d];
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
                                    __local double *lb, __local float *rowbuf) {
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
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Merged QSA norm+RoPE for K / Q / IQ (+ dead key at pos 0) and indexer block
// pooling: grid = nkv + nh + ikh + do_dead + do_pool workgroups.
__kernel void hm_qsa_norm_rope_m(
    __global float *dst_k, __global const float *src_k, __global const float *gk,
    __global float *dst_q, __global const float *src_q, __global const float *gq,
    __global float *dst_i, __global const float *src_i, __global const float *gi,
    __global float *dst_d, __global const float *src_d, __global const float *gd,
    __global const double *inv_freq,
    uint nkv, uint nh, uint ikh, uint hd, uint idim, uint n_rot, uint pos, float eps,
    uint do_dead,
    __global float *pooled, __global const float *raw_cache,
    uint block, uint block_pos, uint rblock, uint do_pool) {
    uint g = get_group_id(0);
    uint lid = get_local_id(0);
    __local double lb[HM_WG];
    __local float rowbuf[256];
    if (g < nkv) {
        hm_norm_rope_job(dst_k + (ulong)g * hd, src_k + (ulong)g * hd, gk, inv_freq,
                         hd, hd, n_rot, pos, eps, lid, lb, rowbuf);
    } else if (g < nkv + nh) {
        uint h = g - nkv;
        hm_norm_rope_job(dst_q + (ulong)h * hd, src_q + (ulong)h * 2u * hd, gq, inv_freq,
                         hd, 2u * hd, n_rot, pos, eps, lid, lb, rowbuf);
    } else if (g < nkv + nh + ikh) {
        uint h = g - nkv - nh;
        hm_norm_rope_job(dst_i + (ulong)h * idim, src_i + (ulong)h * idim, gi, inv_freq,
                         idim, idim, n_rot, pos, eps, lid, lb, rowbuf);
    } else if (do_dead && g == nkv + nh + ikh) {
        hm_norm_rope_job(dst_d, src_d, gd, inv_freq, idim, idim, n_rot, 0u, eps, lid, lb, rowbuf);
    } else if (do_pool) {
        // mean of rblock raw keys -> weighted RMSNorm -> RoPE(block_pos)
        __global const float *base = raw_cache + (ulong)block * rblock * idim;
        double ss = 0.0;
        for (uint d = lid; d < idim; d += HM_WG) {
            float m = 0.0f;
            for (uint i = 0; i < rblock; i++) m += base[i * idim + d];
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
        for (uint i = lid; i < hrot; i += HM_WG) {
            double ang = (double)block_pos * inv_freq[i];
            float c = (float)cos(ang);
            float s = (float)sin(ang);
            float a = rowbuf[i];
            float b = rowbuf[i + hrot];
            rowbuf[i] = a * c - b * s;
            rowbuf[i + hrot] = a * s + b * c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __global float *out = pooled + (ulong)block * idim;
        for (uint d = lid; d < idim; d += HM_WG) out[d] = rowbuf[d];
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

// MoE combine v2: shared*g_gate + sum_{i<topk} w[i]*downs[i] (+ CPU partial
// of the non-resident experts already weighted by their routing weights).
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
