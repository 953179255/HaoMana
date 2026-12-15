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
