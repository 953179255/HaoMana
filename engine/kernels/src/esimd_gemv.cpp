// SYCL/ESIMD dense decode GEMV kernels for HaoMana (Plan B Phase 1).
//
// Compiled by kernels/build_gemv.bat with icx-cl -fsycl targeting bmg_g21
// (Arc B570/B580); the device ELF is extracted into
// prebuilt/haomana_gemv_bmg.bin and loaded by haomana-kernels-l0 as a
// separate Level Zero module (same AOT mechanism as xmx_gemm.cpp).
//
// All kernels read the RAW GGUF block layout (no repacked copies, no extra
// VRAM). Weight buffers carry 64 bytes of padding on both sides, which
// gpu.rs::upload_weight allocates for every dense weight.
//
// Mapping (one work-item == one ESIMD thread):
//   * A work-group has 32 work-items. KS = 1: each thread owns one row
//     (32 rows per work-group). KS = 4: four threads split K per row
//     (8 rows per work-group), partial sums reduce through 128 bytes of SLM.
//   * The 32-float accumulator lives in registers (simd<float,32>) and is
//     reduced with a 5-step select tree; one scalar store per row.
//   * K-splits are aligned to the native decode groups (256 elements for
//     Q8_0/Q5_K, 2048 elements for Q6_K, 64 elements for BF16) so every
//     split starts on a 16-byte aligned block boundary.
//
// v2 layout tricks (all offsets are compile-time constants, no runtime
// region selects):
//   Q8_0: 34 B blocks (f16 d + 32 i8). 8 blocks = 272 B = 17*16, so a group
//     starts 16B-aligned whenever the row start is (K % 256 == 0).
//     A = 256 B load at group base, C = 32 B load at group base + 240
//     (block 7 payload); blocks 0..6 payloads sit at offsets 34*b+2 of A,
//     block 7's scale at offset 238 of A.
//   Q5_K: 176 B blocks (11*16, aligned as-is). Header 16 B + qh 32 B + qs
//     128 B = three aligned loads covering the block exactly.
//   Q6_K: 210 B blocks. 8 blocks = 1680 B = 105*16 (aligned for
//     K % 2048 == 0). Block J (0..7) is loaded as a 16B-aligned 256 B window
//     at group_base + 208*J; the block starts at constant byte offset
//     2*J inside that window (windows overlap in L1/L2, no DRAM over-read).
//   BF16: 64-element (128 B) weight loads and 256 B x loads.
//   BF16 rows whose K is not a multiple of 64 / rows not 16B aligned fall
//   back to the generic per-32-element path (same for Q8_0/Q5_K/Q6_K when
//   the group alignment preconditions do not hold).
//
// Epilogue flags (same as haomana.cl hm_v2_reduce_ext / hm_mt_store):
//   flags & 2: v = round_bf16(silu(v * aux)); then flags & 1: round_bf16(v).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>

namespace hmesimd {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

// Weight stream: streaming L1 / cached L2 (overlapping Q6_K windows hit L2,
// and small matrices are re-read on the next token). x: cached L1/L2.
static constexpr auto kW16 = esimd::properties{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};
static constexpr auto kX16 = esimd::properties{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};

// ---------------------------------------------------------------- helpers

static inline float h2f(uint16_t h) {
    // Branchless fp16 -> fp32 (handles normals, zero, subnormals, inf/nan).
    uint32_t hh = (uint32_t)h;
    uint32_t sign = (hh & 0x8000u) << 16;
    uint32_t exp = (hh >> 10) & 0x1fu;
    uint32_t mant = hh & 0x3ffu;
    uint32_t f;
    if (exp == 31u) {
        f = 0x7f800000u | (mant << 13);
    } else if (exp != 0u) {
        f = ((exp + 112u) << 23) | (mant << 13);
    } else {
        // Subnormal: mant * 2^-24. Convert via float multiply (exact).
        f = sycl::bit_cast<uint32_t>((float)mant * 5.9604644775390625e-08f);
    }
    return sycl::bit_cast<float>(sign | f);
}

// fp16 from a uint16_t vector (e.g. an ESIMD load of the scale field).
static inline float h2f_vec(uint16_t h) { return h2f(h); }

static inline uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// Q5_K scale/min unpack (same as xmx_gemm.cpp::q5k_scale_min, j = 0..7 group).
static inline void q5k_scale_min(int j, const uint8_t* sc, uint32_t* sv, uint32_t* mv) {
    if (j < 4) {
        *sv = (uint32_t)(sc[j] & 63u);
        *mv = (uint32_t)(sc[j + 4] & 63u);
    } else {
        *sv = (uint32_t)(sc[j + 4] & 15u) | ((uint32_t)(sc[j - 4] >> 6) << 4);
        *mv = (uint32_t)(sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4);
    }
}

// Q5_K scale/min for group j (0..7) from the 16-byte header vector:
//   sv = j<4 ? H[j]&63 : (H[j+4]&15) | ((H[j-4]>>6)<<4)
//   mv = j<4 ? H[j+4]&63 : (H[j+4]>>4) | ((H[j]>>6)<<4)
// Done on the whole 8-lane vector once per block (vector ops only).
struct Q5KScales {
    esimd::simd<uint16_t, 8> sv, mv;
};

static inline Q5KScales q5k_scales(esimd::simd<uint8_t, 16> H) {
    // H[0..15] as 16 bytes; build the 8 low-scale bytes L[j]=H[j], U[j]=H[j+4].
    esimd::simd<uint8_t, 8> lo = H.template select<8, 1>(0).read();
    esimd::simd<uint8_t, 8> hi = H.template select<8, 1>(8).read();
    // j<4: sv=lo&63, mv=hi&63.  j>=4: sv=(hi&15)|((lo>>6)<<4), mv=(hi>>4)|((lo>>6)<<4).
    esimd::simd<uint8_t, 8> lo_lo = lo & (uint8_t)63;
    esimd::simd<uint8_t, 8> hi_lo = hi & (uint8_t)63;
    esimd::simd<uint8_t, 8> lo_hi = (lo & (uint8_t)63);  // for j>=4, lo byte is H[j-4] (in lanes 0..3)
    // lane arrangement: lanes 0..3 = groups 0..3, lanes 4..7 = groups 4..7.
    // For lanes 4..7, lo holds H[4..7] and hi holds H[8..11]; we need H[j-4]=H[0..3]
    // and H[j]=H[4..7].  Build with selects over 4-lane halves.
    esimd::simd<uint8_t, 4> l0 = H.template select<4, 1>(0).read();
    esimd::simd<uint8_t, 4> l1 = H.template select<4, 1>(4).read();
    esimd::simd<uint8_t, 4> l2 = H.template select<4, 1>(8).read();
    esimd::simd<uint8_t, 4> l3 = H.template select<4, 1>(12).read();
    // sv low 4 groups = l1 & 63; mv low = l2 & 63
    // sv high 4 groups = (l3 & 15) | ((l0 >> 6) << 4); mv high = (l3 >> 4) | ((l1 >> 6) << 4)
    esimd::simd<uint8_t, 4> sv_hi = (l3 & (uint8_t)15) | ((l1 >> (uint8_t)6) << (uint8_t)4);
    esimd::simd<uint8_t, 4> mv_hi = (l3 >> (uint8_t)4) | ((l2 >> (uint8_t)6) << (uint8_t)4);
    esimd::simd<uint16_t, 8> sv;
    sv.template select<4, 1>(0) = esimd::convert<uint16_t>(l1 & (uint8_t)63);
    sv.template select<4, 1>(4) = esimd::convert<uint16_t>(sv_hi);
    esimd::simd<uint16_t, 8> mv;
    mv.template select<4, 1>(0) = esimd::convert<uint16_t>(l2 & (uint8_t)63);
    mv.template select<4, 1>(4) = esimd::convert<uint16_t>(mv_hi);
    Q5KScales r;
    r.sv = sv;
    r.mv = mv;
    return r;
}

static inline float round_bf16_f32(float v) {
    uint32_t b = sycl::bit_cast<uint32_t>(v);
    if (((b >> 23) & 0xffu) == 0xffu) return sycl::bit_cast<float>(b & 0xffff0000u);
    uint32_t r = 0x7fffu + ((b >> 16) & 1u);
    return sycl::bit_cast<float>((b + r) & 0xffff0000u);
}

static inline float silu_f(float x) { return x / (1.0f + esimd::exp(-x)); }

static inline float reduce32(esimd::simd<float, 32> v) {
    esimd::simd<float, 16> a = v.template select<16, 1>(0).read() + v.template select<16, 1>(16).read();
    esimd::simd<float, 8> b = a.template select<8, 1>(0).read() + a.template select<8, 1>(8).read();
    esimd::simd<float, 4> c = b.template select<4, 1>(0).read() + b.template select<4, 1>(4).read();
    esimd::simd<float, 2> d = c.template select<2, 1>(0).read() + c.template select<2, 1>(2).read();
    return d[0] + d[1];
}

static inline float reduce64(esimd::simd<float, 64> v) {
    esimd::simd<float, 32> a = v.template select<32, 1>(0).read() + v.template select<32, 1>(32).read();
    return reduce32(a);
}

static inline float reduce16(esimd::simd<float, 16> v) {
    esimd::simd<float, 8> a = v.template select<8, 1>(0).read() + v.template select<8, 1>(8).read();
    esimd::simd<float, 4> b = a.template select<4, 1>(0).read() + a.template select<4, 1>(4).read();
    esimd::simd<float, 2> c = b.template select<2, 1>(0).read() + b.template select<2, 1>(2).read();
    return c[0] + c[1];
}

// 32-byte load at an arbitrary 2-byte-aligned address via a 16-byte-aligned
// 64-byte window and a runtime byte select (generic Q6_K fallback only).
static inline esimd::simd<uint8_t, 32> load32_a2(const uint8_t* p) {
    const uintptr_t a = (uintptr_t)p;
    const uint8_t* base = (const uint8_t*)(a & ~(uintptr_t)15);
    const uint16_t off = (uint16_t)(a & 15);
    esimd::simd<uint8_t, 64> w = esimd::block_load<uint8_t, 64>(base, kW16);
    return w.template select<32, 1>(off);
}

static inline float epilogue(float v, uint32_t flags, float aux) {
    if (flags & 2u) v = round_bf16_f32(silu_f(v * aux));
    if (flags & 1u) v = round_bf16_f32(v);
    return v;
}

template <int KIND>
static inline int row_bytes_for(int K) {
    if constexpr (KIND == 0) return (K >> 5) * 34;
    else if constexpr (KIND == 1) return (K >> 8) * 176;
    else if constexpr (KIND == 2) return (K >> 8) * 210;
    else return K * 2;
}

template <int OFF, int N>
static inline uint16_t get_u16(const esimd::simd<uint8_t, N>& v) {
    const uint8_t lo = v[OFF];
    const uint8_t hi = v[OFF + 1];
    return (uint16_t)((uint16_t)lo | ((uint16_t)hi << 8));
}

template <int OFF>
static inline esimd::simd<uint8_t, 32> cut32(esimd::simd<uint8_t, 256>& v) {
    return v.template select<32, 1>(OFF).read();
}

template <int OFF>
static inline esimd::simd<uint8_t, 32> cut32(esimd::simd<uint8_t, 128>& v) {
    return v.template select<32, 1>(OFF).read();
}

// Move bit J of each byte of `hb` to bit 4 (Q5_K high bit for group J).
template <int J>
static inline esimd::simd<uint8_t, 32> hbit4(esimd::simd<uint8_t, 32> hb) {
    if constexpr (J < 4) {
        return (hb << (uint8_t)(4 - J)) & (uint8_t)0x10;
    } else if constexpr (J == 4) {
        return hb & (uint8_t)0x10;
    } else {
        return (hb >> (uint8_t)(J - 4)) & (uint8_t)0x10;
    }
}

// Move bits 2R..2R+1 of each byte of `h` to bits 4..5 (Q6_K high bits).
template <int R>
static inline esimd::simd<uint8_t, 32> hbits_q6(esimd::simd<uint8_t, 32> h) {
    if constexpr (R == 0) {
        return (h << (uint8_t)4) & (uint8_t)0x30;
    } else if constexpr (R == 1) {
        return (h << (uint8_t)2) & (uint8_t)0x30;
    } else if constexpr (R == 2) {
        return h & (uint8_t)0x30;
    } else {
        return (h >> (uint8_t)2) & (uint8_t)0x30;
    }
}

// ---------------------------------------------------------------- Q8_0 fast
// KIND 0. One group = 8 blocks = 256 elements = 272 bytes.
template <int B, int MT>
static inline void q8_blk(esimd::simd<uint8_t, 256>& A, esimd::simd<uint8_t, 32>& C,
                          const float* xg, int x_stride, int mt,
                          esimd::simd<float, 32>* acc) {
    esimd::simd<uint8_t, 32> qu;
    if constexpr (B < 7) {
        qu = cut32<2 + 34 * B>(A);
    } else {
        qu = C;
    }
    const float d = h2f(get_u16<34 * B>(A));
    esimd::simd<int8_t, 32> qi = qu.template bit_cast_view<int8_t>().read();
    esimd::simd<float, 32> qf = esimd::convert<float>(qi) * d;
    const float* xb = xg + 32 * B;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < mt) {
            esimd::simd<float, 32> xv =
                esimd::block_load<float, 32>(xb + (size_t)t * (size_t)x_stride, kX16);
            acc[t] += qf * xv;
        }
    }
}

template <int MT>
static inline void q8_groups(const uint8_t* gp, const float* x, int x_stride, int ng, int mt,
                             esimd::simd<float, 32>* acc) {
    for (int g = 0; g < ng; ++g) {
        const uint8_t* p = gp + (size_t)g * 272u;
        esimd::simd<uint8_t, 256> A = esimd::block_load<uint8_t, 256>(p, kW16);
        esimd::simd<uint8_t, 32> C = esimd::block_load<uint8_t, 32>(p + 240, kW16);
        const float* xg = x + (size_t)g * 256u;
        q8_blk<0, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<1, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<2, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<3, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<4, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<5, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<6, MT>(A, C, xg, x_stride, mt, acc);
        q8_blk<7, MT>(A, C, xg, x_stride, mt, acc);
    }
}

// ---------------------------------------------------------------- Q5_K fast
// KIND 1. One block = 256 elements = 176 bytes.
template <int U, int HIGH, int MT>
static inline void q5k_half(esimd::simd<uint8_t, 128>& qs, esimd::simd<uint8_t, 32>& hb,
                            const Q5KScales& sc, float d, float dmin,
                            const float* xb, int x_stride, int mt,
                            esimd::simd<float, 32>* acc) {
    constexpr int J = 2 * U + HIGH;
    const float dl = d * (float)sc.sv[J];
    const float ml = dmin * (float)sc.mv[J];
    esimd::simd<uint8_t, 32> qb = qs.template select<32, 1>(32 * U).read();
    esimd::simd<uint8_t, 32> low;
    if constexpr (HIGH) {
        low = qb >> (uint8_t)4;
    } else {
        low = qb & (uint8_t)15;
    }
    esimd::simd<uint8_t, 32> qv = low | hbit4<J>(hb);
    esimd::simd<float, 32> wv = esimd::convert<float>(qv) * dl - ml;
    const float* xp = xb + 64 * U + 32 * HIGH;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < mt) {
            esimd::simd<float, 32> xv =
                esimd::block_load<float, 32>(xp + (size_t)t * (size_t)x_stride, kX16);
            acc[t] += wv * xv;
        }
    }
}

template <int MT>
static inline void q5k_blocks(const uint8_t* bp, const float* x, int x_stride, int nb, int mt,
                              esimd::simd<float, 32>* acc) {
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = bp + (size_t)i * 176u;
        esimd::simd<uint8_t, 16> H = esimd::block_load<uint8_t, 16>(blk, kW16);
        esimd::simd<uint8_t, 32> hb = esimd::block_load<uint8_t, 32>(blk + 16, kW16);
        esimd::simd<uint8_t, 128> qs = esimd::block_load<uint8_t, 128>(blk + 48, kW16);
        const Q5KScales sc = q5k_scales(H);
        const float d = h2f(get_u16<0>(H));
        const float dmin = h2f(get_u16<2>(H));
        const float* xb = x + (size_t)i * 256u;
        q5k_half<0, 0, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<0, 1, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<1, 0, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<1, 1, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<2, 0, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<2, 1, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<3, 0, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
        q5k_half<3, 1, MT>(qs, hb, sc, d, dmin, xb, x_stride, mt, acc);
    }
}

// ---------------------------------------------------------------- Q6_K fast
// KIND 2. One block = 256 elements = 210 bytes; 8 blocks = 1680 bytes.
template <int OFF, int SUB, int MT>
static inline void q6k_sub(esimd::simd<uint8_t, 256>& W, const esimd::simd<float, 16>& scf,
                           const float* xb, int x_stride, int mt,
                           esimd::simd<float, 32>* acc) {
    constexpr int N = SUB >> 2;
    constexpr int R = SUB & 3;
    constexpr int QL_OFF = OFF + 64 * N + 32 * (R & 1);
    constexpr int QH_OFF = OFF + 128 + 32 * N;
    esimd::simd<uint8_t, 32> ql = cut32<QL_OFF>(W);
    esimd::simd<uint8_t, 32> qh = cut32<QH_OFF>(W);
    esimd::simd<uint8_t, 32> low;
    if constexpr (R & 2) {
        low = ql >> (uint8_t)4;
    } else {
        low = ql & (uint8_t)15;
    }
    esimd::simd<uint8_t, 32> qv = low | hbits_q6<R>(qh);
    esimd::simd<float, 32> qf = esimd::convert<float>(qv) - 32.0f;
    esimd::simd<float, 32> sv(scf[8 * N + 2 * R]);
    sv.template select<16, 1>(16) = scf[8 * N + 2 * R + 1];
    esimd::simd<float, 32> wv = qf * sv;
    const float* xp = xb + 32 * SUB;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < mt) {
            esimd::simd<float, 32> xv =
                esimd::block_load<float, 32>(xp + (size_t)t * (size_t)x_stride, kX16);
            acc[t] += wv * xv;
        }
    }
}

template <int J, int MT>
static inline void q6k_block(esimd::simd<uint8_t, 256>& W, const uint8_t* blk, const float* xb,
                             int x_stride, int mt, esimd::simd<float, 32>* acc) {
    constexpr int OFF = 2 * J;
    const float d = h2f(rd16(blk + 208));
    esimd::simd<uint8_t, 32> tail = cut32<OFF + 192>(W);
    esimd::simd<uint8_t, 16> tl16 = tail.template select<16, 1>(0).read();
    esimd::simd<int8_t, 16> sci = tl16.template bit_cast_view<int8_t>().read();
    const esimd::simd<float, 16> scf = esimd::convert<float>(sci) * d;
    q6k_sub<OFF, 0, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 1, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 2, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 3, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 4, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 5, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 6, MT>(W, scf, xb, x_stride, mt, acc);
    q6k_sub<OFF, 7, MT>(W, scf, xb, x_stride, mt, acc);
}

// For Q6_K, a block's 8 sub-vectors are decoded in one go; a per-block window
// of 256 bytes at gbase + 208*J carries 2*J bytes of slack (the previous block's
// tail), so the block offset is a compile-time constant. `j` is a runtime loop
// index with a switch so the compiler does not hoist all 8 windows at once.
template <int MT>
static inline void q6k_groups(const uint8_t* gp, const float* x, int x_stride, int ng, int mt,
                              esimd::simd<float, 32>* acc) {
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gbase = gp + (size_t)g * 1680u;
        const float* xg = x + (size_t)g * 2048u;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            esimd::simd<uint8_t, 256> W =
                esimd::block_load<uint8_t, 256>(gbase + (size_t)(208 * j), kW16);
            const uint8_t* blk = gbase + (size_t)(210 * j);
            const float* xb = xg + ((size_t)j << 8);
            switch (j) {
                case 0: q6k_block<0, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 1: q6k_block<1, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 2: q6k_block<2, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 3: q6k_block<3, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 4: q6k_block<4, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 5: q6k_block<5, MT>(W, blk, xb, x_stride, mt, acc); break;
                case 6: q6k_block<6, MT>(W, blk, xb, x_stride, mt, acc); break;
                default: q6k_block<7, MT>(W, blk, xb, x_stride, mt, acc); break;
            }
        }
    }
}

// ---------------------------------------------------------------- BF16
// KIND 3. 64 elements = 128 B weight chunk, 256 B x load.
template <int MT>
static inline void bf16_chunks(const uint8_t* wp, const float* x, int x_stride, int nc, int mt,
                               esimd::simd<float, 64>* acc) {
    for (int c = 0; c < nc; ++c) {
        const bf16* p = reinterpret_cast<const bf16*>(wp + (size_t)c * 128u);
        esimd::simd<bf16, 64> wv = esimd::block_load<bf16, 64>(p, kW16);
        esimd::simd<float, 64> wf = esimd::convert<float>(wv);
        const float* xc = x + (size_t)c * 64u;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < mt) {
                esimd::simd<float, 64> xv =
                    esimd::block_load<float, 64>(xc + (size_t)t * (size_t)x_stride, kX16);
                acc[t] += wf * xv;
            }
        }
    }
}

// ---------------------------------------------------------------- generic fallback
// v1 per-32-element path. Used when the group-alignment preconditions do not
// hold (e.g. Q6_K K=256 rows whose 210 B rows are not 16B aligned).
template <int KIND, int MT>
static inline void row_dot_generic(const uint8_t* wrow, const float* x, int x_stride,
                                   int ub0, int ucount, int mt, float* out) {
    const int b_end = ub0 + ucount;
    if constexpr (KIND == 0) {
        esimd::simd<float, 32> acc[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) acc[t] = 0.0f;
        for (int b = ub0; b < b_end; b++) {
            const uint8_t* blk = wrow + (size_t)b * 34u;
            const float d = h2f(rd16(blk));
            const uintptr_t a = (uintptr_t)(blk + 2);
            const uint8_t* base = (const uint8_t*)(a & ~(uintptr_t)15);
            const uint16_t off = (uint16_t)(a & 15);
            esimd::simd<uint8_t, 64> w = esimd::block_load<uint8_t, 64>(base, kW16);
            esimd::simd<uint8_t, 32> qu = w.template select<32, 1>(off);
            esimd::simd<int8_t, 32> qi = qu.template bit_cast_view<int8_t>().read();
            esimd::simd<float, 32> qf = esimd::convert<float>(qi);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mt) {
                    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(
                        x + (size_t)t * (size_t)x_stride + (b << 5), kX16);
                    acc[t] += (qf * xv) * d;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]);
    } else if constexpr (KIND == 1) {
        esimd::simd<float, 32> acc[MT];
        float bias[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) {
            acc[t] = 0.0f;
            bias[t] = 0.0f;
        }
        for (int b = ub0; b < b_end; b++) {
            const int bi = b >> 3;
            const int g8 = b & 7;
            const int u = g8 >> 1;
            const int high = g8 & 1;
            const uint8_t* blk = wrow + (size_t)bi * 176u;
            const float d = h2f(rd16(blk));
            const float dmin = h2f(rd16(blk + 2));
            uint32_t sv, mv;
            q5k_scale_min(g8, blk + 4, &sv, &mv);
            const float dl = d * (float)sv;
            const float ml = dmin * (float)mv;
            esimd::simd<uint8_t, 32> qb = esimd::block_load<uint8_t, 32>(blk + 48 + 32 * u, kW16);
            esimd::simd<uint8_t, 32> hb = esimd::block_load<uint8_t, 32>(blk + 16, kW16);
            esimd::simd<uint8_t, 32> low = high ? (qb >> (uint8_t)4) : (qb & (uint8_t)15);
            esimd::simd<uint8_t, 32> hbit = (hb >> (uint8_t)g8) & (uint8_t)1;
            esimd::simd<uint8_t, 32> qv = low | (hbit << (uint8_t)4);
            esimd::simd<float, 32> qf = esimd::convert<float>(qv);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mt) {
                    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(
                        x + (size_t)t * (size_t)x_stride + (b << 5), kX16);
                    acc[t] += (qf * xv) * dl;
                    bias[t] -= ml * reduce32(xv);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]) + bias[t];
    } else if constexpr (KIND == 2) {
        esimd::simd<float, 16> acc_lo[MT];
        esimd::simd<float, 16> acc_hi[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) {
            acc_lo[t] = 0.0f;
            acc_hi[t] = 0.0f;
        }
        for (int b = ub0; b < b_end; b++) {
            const int bi = b >> 3;
            const int run = b & 7;
            const int n = run >> 2;
            const int r = run & 3;
            const uint8_t* blk = wrow + (size_t)bi * 210u;
            const float d = h2f(rd16(blk + 208));
            const uint8_t* ql = blk + 64 * n + 32 * (r & 1);
            const uint8_t* qh = blk + 128 + 32 * n;
            esimd::simd<uint8_t, 32> qlb = load32_a2(ql);
            esimd::simd<uint8_t, 32> qhb = load32_a2(qh);
            esimd::simd<uint8_t, 32> low = (r & 2) ? (qlb >> (uint8_t)4) : (qlb & (uint8_t)15);
            esimd::simd<uint8_t, 32> hb = (qhb >> (uint8_t)(2 * r)) & (uint8_t)3;
            esimd::simd<uint8_t, 32> qv = low | (hb << (uint8_t)4);
            esimd::simd<float, 32> qf = esimd::convert<float>(qv) - 32.0f;
            esimd::simd<float, 16> qlo = qf.template select<16, 1>(0).read();
            esimd::simd<float, 16> qhi = qf.template select<16, 1>(16).read();
            const uint8_t* sc = blk + 192 + 8 * n;
            const float s0 = d * (float)(int)(int8_t)sc[2 * r];
            const float s1 = d * (float)(int)(int8_t)sc[2 * r + 1];
#pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mt) {
                    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(
                        x + (size_t)t * (size_t)x_stride + (b << 5), kX16);
                    esimd::simd<float, 16> xlo = xv.template select<16, 1>(0).read();
                    esimd::simd<float, 16> xhi = xv.template select<16, 1>(16).read();
                    acc_lo[t] += (qlo * xlo) * s0;
                    acc_hi[t] += (qhi * xhi) * s1;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) out[t] = reduce16(acc_lo[t]) + reduce16(acc_hi[t]);
    } else {
        esimd::simd<float, 32> acc[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) acc[t] = 0.0f;
        for (int b = ub0; b < b_end; b++) {
            const uint8_t* p = wrow + (size_t)b * 64u;
            esimd::simd<bf16, 32> wv = esimd::block_load<bf16, 32>(reinterpret_cast<const bf16*>(p), kW16);
            esimd::simd<float, 32> wf = esimd::convert<float>(wv);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mt) {
                    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(
                        x + (size_t)t * (size_t)x_stride + (b << 5), kX16);
                    acc[t] += wf * xv;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]);
    }
}

// ---------------------------------------------------------------- dispatch
template <int KIND, int MT>
static inline void row_dot_multi(const uint8_t* wrow, const float* x, int x_stride,
                                 int b0, int cnt, int mt, float* out) {
    if (cnt <= 0) {
#pragma unroll
        for (int t = 0; t < MT; t++) out[t] = 0.0f;
        return;
    }
    const bool aligned = ((uintptr_t)wrow & 15u) == 0u;
    if constexpr (KIND == 0) {
        if (aligned && (b0 & 7) == 0 && (cnt & 7) == 0) {
            esimd::simd<float, 32> acc[MT];
#pragma unroll
            for (int t = 0; t < MT; t++) acc[t] = 0.0f;
            q8_groups<MT>(wrow + (size_t)b0 * 34u, x + ((size_t)b0 << 5), x_stride, cnt >> 3, mt,
                          acc);
#pragma unroll
            for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]);
            return;
        }
        row_dot_generic<0, MT>(wrow, x, x_stride, b0, cnt, mt, out);
    } else if constexpr (KIND == 1) {
        if (aligned && (b0 & 7) == 0 && (cnt & 7) == 0) {
            esimd::simd<float, 32> acc[MT];
#pragma unroll
            for (int t = 0; t < MT; t++) acc[t] = 0.0f;
            q5k_blocks<MT>(wrow + (size_t)(b0 >> 3) * 176u, x + ((size_t)b0 << 5), x_stride,
                           cnt >> 3, mt, acc);
#pragma unroll
            for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]);
            return;
        }
        row_dot_generic<1, MT>(wrow, x, x_stride, b0, cnt, mt, out);
    } else if constexpr (KIND == 2) {
        if (aligned && (b0 & 63) == 0 && (cnt & 63) == 0) {
            esimd::simd<float, 32> acc[MT];
#pragma unroll
            for (int t = 0; t < MT; t++) acc[t] = 0.0f;
            q6k_groups<MT>(wrow + (size_t)(b0 >> 6) * 1680u, x + ((size_t)b0 << 5), x_stride,
                           cnt >> 6, mt, acc);
#pragma unroll
            for (int t = 0; t < MT; t++) out[t] = reduce32(acc[t]);
            return;
        }
        row_dot_generic<2, MT>(wrow, x, x_stride, b0, cnt, mt, out);
    } else {
        if (aligned && (b0 & 1) == 0 && (cnt & 1) == 0) {
            esimd::simd<float, 64> acc[MT];
#pragma unroll
            for (int t = 0; t < MT; t++) acc[t] = 0.0f;
            bf16_chunks<MT>(wrow + (size_t)b0 * 64u, x + ((size_t)b0 << 5), x_stride, cnt >> 1, mt,
                            acc);
#pragma unroll
            for (int t = 0; t < MT; t++) out[t] = reduce64(acc[t]);
            return;
        }
        row_dot_generic<3, MT>(wrow, x, x_stride, b0, cnt, mt, out);
    }
}

template <int KIND>
static inline float row_dot_range(const uint8_t* wrow, const float* x, int b0, int cnt) {
    float out[1];
    row_dot_multi<KIND, 1>(wrow, x, 0, b0, cnt, 1, out);
    return out[0];
}

// K-split in 32-element units, aligned to native decode groups.
static inline void split_range_rt(int kind, int K, int split, int KS, int& b0, int& cnt) {
    const int nb = K >> 5;
    int gran = 1;
    if (kind == 0 || kind == 1) {
        gran = ((K & 255) == 0) ? 8 : 1;
    } else if (kind == 2) {
        gran = ((K & 2047) == 0) ? 64 : 1;
    } else {
        gran = ((K & 63) == 0) ? 2 : 1;
    }
    if (KS <= 1) {
        b0 = 0;
        cnt = nb;
        return;
    }
    const int ng = nb / gran;
    const int per = (ng + KS - 1) / KS;
    const int g0 = split * per;
    const int gc = (g0 < ng) ? ((g0 + per < ng) ? per : (ng - g0)) : 0;
    b0 = g0 * gran;
    cnt = gc * gran;
}

template <int KIND, int KS>
static inline void split_range(int K, int split, int& b0, int& cnt) {
    split_range_rt(KIND, K, split, KS, b0, cnt);
}

// ---------------------------------------------------------------- single-row kernel
// args: y, x, w, nk (n | k<<32), flags_ks (flags | ks<<8), aux
// ks = K-splits per row (1, 2, 4, 8, 16, 32); rows per WG = 32 / ks.
// grid.x = ceil(N / (32 / ks)), work-group = 32 threads.
template <int KIND>
struct DenseGemv {
    float* y;
    const float* x;
    const uint8_t* w;
    uint64_t nk;
    uint32_t flags_ks;
    float aux;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<128>();
        const int N = (int)(uint32_t)nk;
        const int K = (int)(uint32_t)(nk >> 32);
        const uint32_t flags = flags_ks & 0xffu;
        const int ks = (int)((flags_ks >> 8) & 0xffu);
        const int row_bytes = row_bytes_for<KIND>(K);
        const int lid = (int)it.get_local_id(0);
        const int rows_per_wg = 32 / ks;
        const int row_local = lid / ks;
        const int split = (ks <= 1) ? 0 : (lid - row_local * ks);
        const int row = (int)it.get_group(0) * rows_per_wg + row_local;
        const bool valid = row < N;
        const int srow = valid ? row : 0;
        const uint8_t* wrow = w + (size_t)srow * (size_t)row_bytes;
        if (ks <= 1) {
            if (valid) {
                const float sum = row_dot_range<KIND>(wrow, x, 0, K >> 5);
                y[row] = epilogue(sum, flags, aux);
            }
        } else {
            int b0, cnt;
            split_range_rt(KIND, K, split, ks, b0, cnt);
            float sum = 0.0f;
            if (valid && cnt > 0) sum = row_dot_range<KIND>(wrow, x, b0, cnt);
            esimd::slm_scalar_store<float>((uint32_t)(lid * 4), sum);
            esimd::barrier();
            if (split == 0 && valid) {
                float tot = esimd::slm_scalar_load<float>((uint32_t)(lid * 4));
                for (int t = 1; t < ks; t++)
                    tot += esimd::slm_scalar_load<float>((uint32_t)((lid + t) * 4));
                y[row] = epilogue(tot, flags, aux);
            }
        }
    }
};

// ---------------------------------------------------------------- 2-row Q8_0 single-token
// Two rows per thread: the x chunk is loaded once and reused for both weight
// rows, doubling the memory-level parallelism of the large Q8_0 projections
// (gdn.out / qsa.o) without changing the per-row accumulation order.
template <int B>
static inline void q8_blk_r2(esimd::simd<uint8_t, 256>& A0, esimd::simd<uint8_t, 32>& C0,
                             esimd::simd<uint8_t, 256>& A1, esimd::simd<uint8_t, 32>& C1,
                             const float* xg,
                             esimd::simd<float, 32>& acc0, esimd::simd<float, 32>& acc1) {
    esimd::simd<uint8_t, 32> qu0, qu1;
    if constexpr (B < 7) {
        qu0 = cut32<2 + 34 * B>(A0);
        qu1 = cut32<2 + 34 * B>(A1);
    } else {
        qu0 = C0;
        qu1 = C1;
    }
    const float d0 = h2f(get_u16<34 * B>(A0));
    const float d1 = h2f(get_u16<34 * B>(A1));
    esimd::simd<int8_t, 32> qi0 = qu0.template bit_cast_view<int8_t>().read();
    esimd::simd<int8_t, 32> qi1 = qu1.template bit_cast_view<int8_t>().read();
    esimd::simd<float, 32> qf0 = esimd::convert<float>(qi0) * d0;
    esimd::simd<float, 32> qf1 = esimd::convert<float>(qi1) * d1;
    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(xg + 32 * B, kX16);
    acc0 += qf0 * xv;
    acc1 += qf1 * xv;
}

struct DenseGemvQ8R2 {
    float* y;
    const float* x;
    const uint8_t* w;
    uint64_t nk;
    uint32_t flags;
    float aux;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int N = (int)(uint32_t)nk;
        const int K = (int)(uint32_t)(nk >> 32);
        const int row_bytes = (K >> 5) * 34;
        const int r0 = ((int)it.get_group(0) * 32 + (int)it.get_local_id(0)) * 2;
        if (r0 >= N) return;
        const uint8_t* w0 = w + (size_t)r0 * (size_t)row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const bool aligned = ((uintptr_t)w0 & 15u) == 0u && ((uintptr_t)w1 & 15u) == 0u;
        if (aligned && (K & 255) == 0) {
            esimd::simd<float, 32> acc0 = 0.0f, acc1 = 0.0f;
            const int ng = K >> 8;
            for (int g = 0; g < ng; ++g) {
                const uint8_t* p0 = w0 + (size_t)g * 272u;
                const uint8_t* p1 = w1 + (size_t)g * 272u;
                esimd::simd<uint8_t, 256> A0 = esimd::block_load<uint8_t, 256>(p0, kW16);
                esimd::simd<uint8_t, 32> C0 = esimd::block_load<uint8_t, 32>(p0 + 240, kW16);
                esimd::simd<uint8_t, 256> A1 = esimd::block_load<uint8_t, 256>(p1, kW16);
                esimd::simd<uint8_t, 32> C1 = esimd::block_load<uint8_t, 32>(p1 + 240, kW16);
                const float* xg = x + (size_t)g * 256u;
                q8_blk_r2<0>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<1>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<2>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<3>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<4>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<5>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<6>(A0, C0, A1, C1, xg, acc0, acc1);
                q8_blk_r2<7>(A0, C0, A1, C1, xg, acc0, acc1);
            }
            y[r0] = epilogue(reduce32(acc0), flags, aux);
            y[r0 + 1] = epilogue(reduce32(acc1), flags, aux);
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                const uint8_t* wr = (rr == 0) ? w0 : w1;
                float out[1];
                row_dot_multi<0, 1>(wr, x, 0, 0, K >> 5, 1, out);
                y[r0 + rr] = epilogue(out[0], flags, aux);
            }
        }
    }
};

// ---------------------------------------------------------------- multi-token kernel
// Up to 4 tokens per work-group; each weight block decodes once for all 4 rows.
// args: y, x, w, nk (n | k<<32), flags_ks (flags | ks<<8), aux, m, x_stride, y_stride.
// grid.x = ceil(N / (32 / ks)) * ceil(M / 4), 32 threads per work-group.
template <int KIND>
struct DenseGemvMt {
    float* y;
    const float* x;
    const uint8_t* w;
    uint64_t nk;
    uint32_t flags_ks;
    float aux;
    int M, x_stride, y_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<512>();
        const int N = (int)(uint32_t)nk;
        const int K = (int)(uint32_t)(nk >> 32);
        const uint32_t flags = flags_ks & 0xffu;
        const int ks = (int)((flags_ks >> 8) & 0xffu);
        const int row_bytes = row_bytes_for<KIND>(K);
        const int rows_per_wg = 32 / ks;
        const int row_groups = (N + rows_per_wg - 1) / rows_per_wg;
        const int gid = (int)it.get_group(0);
        const int tok0 = (gid / row_groups) * 4;
        if (tok0 >= M) return;
        const int mt = (M - tok0 < 4) ? (M - tok0) : 4;
        const int lid = (int)it.get_local_id(0);
        const int row_local = lid / ks;
        const int split = (ks <= 1) ? 0 : (lid - row_local * ks);
        const int row = (gid % row_groups) * rows_per_wg + row_local;
        const bool valid = row < N;
        const int srow = valid ? row : 0;
        const uint8_t* wrow = w + (size_t)srow * (size_t)row_bytes;
        int b0, cnt;
        split_range_rt(KIND, K, split, ks, b0, cnt);
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid && cnt > 0) {
            const float* xt = x + (size_t)tok0 * (size_t)x_stride;
            row_dot_multi<KIND, 4>(wrow, xt, x_stride, b0, cnt, mt, sums);
        }
        if (ks <= 1) {
            if (valid) {
                for (int t = 0; t < mt; t++)
                    y[(size_t)(tok0 + t) * (size_t)y_stride + (size_t)row] = epilogue(sums[t], flags, aux);
            }
        } else {
            for (int t = 0; t < mt; t++)
                esimd::slm_scalar_store<float>((uint32_t)((lid * 4 + t) * 4), sums[t]);
            esimd::barrier();
            if (split == 0 && valid) {
                for (int t = 0; t < mt; t++) {
                    float tot = esimd::slm_scalar_load<float>((uint32_t)((lid * 4 + t) * 4));
                    for (int k = 1; k < ks; k++)
                        tot += esimd::slm_scalar_load<float>((uint32_t)(((lid + k) * 4 + t) * 4));
                    y[(size_t)(tok0 + t) * (size_t)y_stride + (size_t)row] = epilogue(tot, flags, aux);
                }
            }
        }
    }
};

// One tile of a multi-token GEMV: `ks` threads split K per row (rows per
// work-group = 32/ks), up to 4 tokens per work-group. Shared by the fused
// multi-projection kernels below. Arithmetic is identical to DenseGemvMt<KIND>.
template <int KIND>
static inline void gemv_mt_tile(float* y, const float* x, const uint8_t* w, int N, int K,
                                uint32_t flags, float aux, int M, int x_stride, int y_stride,
                                int ks, int blk, int lid, int tok0, int mt) {
    const int rows_per_wg = 32 / ks;
    const int row_local = lid / ks;
    const int split = (ks <= 1) ? 0 : (lid - row_local * ks);
    const int row = blk * rows_per_wg + row_local;
    const bool valid = row < N;
    const int srow = valid ? row : 0;
    const int row_bytes = row_bytes_for<KIND>(K);
    const uint8_t* wrow = w + (size_t)srow * (size_t)row_bytes;
    int b0, cnt;
    split_range_rt(KIND, K, split, ks, b0, cnt);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid && cnt > 0) {
        const float* xt = x + (size_t)tok0 * (size_t)x_stride;
        row_dot_multi<KIND, 4>(wrow, xt, x_stride, b0, cnt, mt, sums);
    }
    if (ks <= 1) {
        if (valid) {
            for (int t = 0; t < mt; t++)
                y[(size_t)(tok0 + t) * (size_t)y_stride + (size_t)row] = epilogue(sums[t], flags, aux);
        }
        return;
    }
    for (int t = 0; t < mt; t++)
        esimd::slm_scalar_store<float>((uint32_t)((lid * 4 + t) * 4), sums[t]);
    esimd::barrier();
    if (split == 0 && valid) {
        for (int t = 0; t < mt; t++) {
            float tot = esimd::slm_scalar_load<float>((uint32_t)((lid * 4 + t) * 4));
            for (int k = 1; k < ks; k++)
                tot += esimd::slm_scalar_load<float>((uint32_t)(((lid + k) * 4 + t) * 4));
            y[(size_t)(tok0 + t) * (size_t)y_stride + (size_t)row] = epilogue(tot, flags, aux);
        }
    }
}

// Fused GDN projections for a verify/small window (m <= 8): qkv (Q5_K), gate
// (Q5_K), alpha (Q8_0), beta (Q8_0) all read the same x in one launch.
// Work-groups are laid out as [job0 blocks][job1 blocks][job2 blocks][job3 blocks]
// per 4-token slice; each job has its own K-split `ks` so small-N jobs still
// fill the GPU.
struct DenseGemvMt4 {
    const float* x;
    float* y0;
    float* y1;
    float* y2;
    float* y3;
    const uint8_t* w0;
    const uint8_t* w1;
    const uint8_t* w2;
    const uint8_t* w3;
    int n0, n1, n2, n3;
    int k0, k1, k2, k3;
    int ks0, ks1, ks2, ks3;
    int M, x_stride, y_stride;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<512>();
        const int lid = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0);
        const int rg0 = (n0 + (32 / ks0) - 1) / (32 / ks0);
        const int rg1 = (n1 + (32 / ks1) - 1) / (32 / ks1);
        const int rg2 = (n2 + (32 / ks2) - 1) / (32 / ks2);
        const int rg3 = (n3 + (32 / ks3) - 1) / (32 / ks3);
        const int rg = rg0 + rg1 + rg2 + rg3;
        const int tok0 = (gid / rg) * 4;
        if (tok0 >= M) return;
        const int mt = (M - tok0 < 4) ? (M - tok0) : 4;
        int r = gid % rg;
        if (r < rg0) {
            gemv_mt_tile<1>(y0, x, w0, n0, k0, 0u, 0.0f, M, x_stride, y_stride, ks0, r, lid, tok0, mt);
            return;
        }
        r -= rg0;
        if (r < rg1) {
            gemv_mt_tile<1>(y1, x, w1, n1, k1, 0u, 0.0f, M, x_stride, y_stride, ks1, r, lid, tok0, mt);
            return;
        }
        r -= rg1;
        if (r < rg2) {
            gemv_mt_tile<0>(y2, x, w2, n2, k2, 0u, 0.0f, M, x_stride, y_stride, ks2, r, lid, tok0, mt);
            return;
        }
        r -= rg2;
        gemv_mt_tile<0>(y3, x, w3, n3, k3, 0u, 0.0f, M, x_stride, y_stride, ks3, r, lid, tok0, mt);
    }
};

// Fused pair of Q8_0 projections sharing x (hyper-connection down + inject):
// each job has its own flags/aux epilogue and K-split `ks`.
struct DenseGemvMt2 {
    const float* x;
    float* y0;
    float* y1;
    const uint8_t* w0;
    const uint8_t* w1;
    int n0, n1;
    int k0, k1;
    int ks0, ks1;
    uint32_t flags0;
    float aux0;
    uint32_t flags1;
    float aux1;
    int M, x_stride, y_stride;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<512>();
        const int lid = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0);
        const int rg0 = (n0 + (32 / ks0) - 1) / (32 / ks0);
        const int rg1 = (n1 + (32 / ks1) - 1) / (32 / ks1);
        const int rg = rg0 + rg1;
        const int tok0 = (gid / rg) * 4;
        if (tok0 >= M) return;
        const int mt = (M - tok0 < 4) ? (M - tok0) : 4;
        int r = gid % rg;
        if (r < rg0) {
            gemv_mt_tile<0>(y0, x, w0, n0, k0, flags0, aux0, M, x_stride, y_stride, ks0, r, lid, tok0, mt);
            return;
        }
        r -= rg0;
        gemv_mt_tile<0>(y1, x, w1, n1, k1, flags1, aux1, M, x_stride, y_stride, ks1, r, lid, tok0, mt);
    }
};

// ---------------------------------------------------------------- GrUpMix
// Fused hyper-connection up-projection + sigmoid mix (replaces OpenCL
// hm_gr_up_mix for K = 256 dense hc_*_up projections):
//   mixed[d] = round_bf16( (1/hc) * sum_c xn[c*n+d] * sigmoid(dot(W[c*n+d], lo)) )
// Only K = lr = 256 and hc <= 4 are supported; n must be a multiple of 8.
//
// Work mapping: grid.x = 8 * ceil(n / 64) work-groups of 32 threads.
//   gid -> J = gid & 7 (column residue mod 8), kg = gid >> 3.
//   lid -> k_local = lid & 7 (column group), c = lid >> 3 (0..3).
//   The column is d = (kg*8 + k_local)*8 + J; one work-group covers 8 column
//   groups for all hc streams and one fixed residue J. Because J is uniform
//   across the work-group, the Q6_K 8-row group window trick (block starts at
//   byte offset 2*J of its 16B-aligned 256B window) needs no divergent branch.
//   Each thread computes one row dot (K = 256), SLM reduces the hc partials in
//   c order (0..hc-1, matching the OpenCL accumulation order) and writes
//   mixed[d].
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + esimd::exp(-x)); }

// ---------------------------------------------------------------- GR up-mix R rows/thread (P1-5 "GR 大核")
// Same arithmetic per row as DenseGrUpMix (Q6_K, K=256) but each thread
// issues R independent weight-block loads up front and then computes the R
// dots: R x more bytes in flight per thread and R x fewer waves of work-groups,
// which is what limited the 1-row kernel to ~100 GB/s on the 1.7 MB up matrix.
template <int J>
static inline float gr_upmix_dot_q6k(esimd::simd<uint8_t, 256>& W, const uint8_t* blk,
                                     const float* lo_t) {
    esimd::simd<float, 32> acc = 0.0f;
    q6k_block<J, 1>(W, blk, lo_t, 0, 1, &acc);
    return reduce32(acc);
}

template <int R>
struct GrUpMixR {
    float* mixed;
    const float* lo;
    const uint8_t* w;
    const float* xn;
    int n, hc;
    uint32_t ty;
    int M, x_stride, y_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<512>();
        const int kgs = (n + 63) / 64;
        const int per = (kgs + R - 1) / R;
        const int wgs = 8 * per;
        const int gt = (int)it.get_group(0);
        const int tok = gt / wgs;
        if (tok >= M) return;
        const int gid = gt - tok * wgs;
        float* mixed_t = mixed + (size_t)tok * (size_t)y_stride;
        const float* lo_t = lo + (size_t)tok * (size_t)x_stride;
        const float* xn_t = xn + (size_t)tok * (size_t)x_stride;
        const int lid = (int)it.get_local_id(0);
        const int J = gid & 7;
        const int kg0 = (gid >> 3) * R;
        const int k_local = lid & 7;
        const int c_lane = lid >> 3;
        float part[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) part[rr] = 0.0f;
        if (ty == 14u) {
            const uint8_t* gb[R];
            bool v[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int kg = kg0 + rr;
                const int d = kg * 64 + k_local * 8 + J;
                const size_t row = (size_t)c_lane * (size_t)n + (size_t)d;
                const size_t boff = ((size_t)c_lane * (size_t)n + (size_t)(kg * 64 + k_local * 8)) * 210u;
                gb[rr] = w + boff + 208u * (size_t)J;
                v[rr] = (kg < kgs) && (d < n) && (c_lane < hc);
            }
            if constexpr (R == 2) {
                esimd::simd<uint8_t, 256> W0, W1;
                if (v[0]) W0 = esimd::block_load<uint8_t, 256>(gb[0], kW16);
                if (v[1]) W1 = esimd::block_load<uint8_t, 256>(gb[1], kW16);
                if (v[0] || v[1]) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kg = kg0 + rr;
                        const int d = kg * 64 + k_local * 8 + J;
                        const size_t row = (size_t)c_lane * (size_t)n + (size_t)d;
                        esimd::simd<uint8_t, 256>& Wr = (rr == 0) ? W0 : W1;
                        if (v[rr]) {
                            const uint8_t* blk = w + ((size_t)c_lane * (size_t)n +
                                (size_t)(kg * 64 + k_local * 8)) * 210u + 210u * (size_t)J;
                            float dot = 0.0f;
                            switch (J) {
                                case 0: dot = gr_upmix_dot_q6k<0>(Wr, blk, lo_t); break;
                                case 1: dot = gr_upmix_dot_q6k<1>(Wr, blk, lo_t); break;
                                case 2: dot = gr_upmix_dot_q6k<2>(Wr, blk, lo_t); break;
                                case 3: dot = gr_upmix_dot_q6k<3>(Wr, blk, lo_t); break;
                                case 4: dot = gr_upmix_dot_q6k<4>(Wr, blk, lo_t); break;
                                case 5: dot = gr_upmix_dot_q6k<5>(Wr, blk, lo_t); break;
                                case 6: dot = gr_upmix_dot_q6k<6>(Wr, blk, lo_t); break;
                                default: dot = gr_upmix_dot_q6k<7>(Wr, blk, lo_t); break;
                            }
                            part[rr] = xn_t[row] * sigmoid_f(dot);
                        }
                    }
                }
            } else {
                esimd::simd<uint8_t, 256> W0, W1, W2, W3;
                if (v[0]) W0 = esimd::block_load<uint8_t, 256>(gb[0], kW16);
                if (v[1]) W1 = esimd::block_load<uint8_t, 256>(gb[1], kW16);
                if (v[2]) W2 = esimd::block_load<uint8_t, 256>(gb[2], kW16);
                if (v[3]) W3 = esimd::block_load<uint8_t, 256>(gb[3], kW16);
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int kg = kg0 + rr;
                    const int d = kg * 64 + k_local * 8 + J;
                    const size_t row = (size_t)c_lane * (size_t)n + (size_t)d;
                    esimd::simd<uint8_t, 256>& Wr =
                        (rr == 0) ? W0 : (rr == 1) ? W1 : (rr == 2) ? W2 : W3;
                    if (v[rr]) {
                        const uint8_t* blk = w + ((size_t)c_lane * (size_t)n +
                            (size_t)(kg * 64 + k_local * 8)) * 210u + 210u * (size_t)J;
                        float dot = 0.0f;
                        switch (J) {
                            case 0: dot = gr_upmix_dot_q6k<0>(Wr, blk, lo_t); break;
                            case 1: dot = gr_upmix_dot_q6k<1>(Wr, blk, lo_t); break;
                            case 2: dot = gr_upmix_dot_q6k<2>(Wr, blk, lo_t); break;
                            case 3: dot = gr_upmix_dot_q6k<3>(Wr, blk, lo_t); break;
                            case 4: dot = gr_upmix_dot_q6k<4>(Wr, blk, lo_t); break;
                            case 5: dot = gr_upmix_dot_q6k<5>(Wr, blk, lo_t); break;
                            case 6: dot = gr_upmix_dot_q6k<6>(Wr, blk, lo_t); break;
                            default: dot = gr_upmix_dot_q6k<7>(Wr, blk, lo_t); break;
                        }
                        part[rr] = xn_t[row] * sigmoid_f(dot);
                    }
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            esimd::slm_scalar_store<float>((uint32_t)((rr * 32 + lid) * 4), part[rr]);
        }
        esimd::barrier();
        if (lid < 8 * R) {
            const int rr = lid >> 3;
            const int kl = lid & 7;
            const int kg = kg0 + rr;
            const int dd = kg * 64 + kl * 8 + J;
            if (kg < kgs && dd < n) {
                float t = esimd::slm_scalar_load<float>((uint32_t)((0 * 32 + rr * 32 + 0 * 8 + kl) * 4));
                for (int cc = 1; cc < hc; cc++) {
                    t += esimd::slm_scalar_load<float>(
                        (uint32_t)((rr * 32 + cc * 8 + kl) * 4));
                }
                mixed_t[dd] = round_bf16_f32(t / (float)hc);
            }
        }
    }
};

struct DenseGrUpMix {
    float* mixed;
    const float* lo;
    const uint8_t* w;
    const float* xn;
    int n, hc;
    uint32_t ty;
    int M, x_stride, y_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<128>();
        const int wgs = 8 * ((n + 63) / 64);
        const int gt = (int)it.get_group(0);
        const int tok = gt / wgs;
        if (tok >= M) return;
        const int gid = gt - tok * wgs;
        float* mixed_t = mixed + (size_t)tok * (size_t)y_stride;
        const float* lo_t = lo + (size_t)tok * (size_t)x_stride;
        const float* xn_t = xn + (size_t)tok * (size_t)x_stride;
        const int lid = (int)it.get_local_id(0);
        const int J = gid & 7;
        const int kg = gid >> 3;
        const int k_local = lid & 7;
        const int c_lane = lid >> 3;
        const int k = kg * 8 + k_local;
        const int d = k * 8 + J;
        const bool valid = (d < n) && (c_lane < hc);
        float part = 0.0f;
        if (valid) {
            const size_t row = (size_t)c_lane * (size_t)n + (size_t)d;
            if (ty == 14u) {
                // Q6_K: 210 B blocks; 8 consecutive rows = 1680 B (16B aligned).
                const uint8_t* gbase =
                    w + ((size_t)c_lane * (size_t)n + (size_t)(k * 8)) * 210u;
                const uint8_t* blk = gbase + (size_t)210 * J;
                esimd::simd<uint8_t, 256> W =
                    esimd::block_load<uint8_t, 256>(gbase + (size_t)(208 * J), kW16);
                esimd::simd<float, 32> acc;
                acc = 0.0f;
                switch (J) {
                    case 0: q6k_block<0, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 1: q6k_block<1, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 2: q6k_block<2, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 3: q6k_block<3, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 4: q6k_block<4, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 5: q6k_block<5, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    case 6: q6k_block<6, 1>(W, blk, lo_t, 0, 1, &acc); break;
                    default: q6k_block<7, 1>(W, blk, lo_t, 0, 1, &acc); break;
                }
                part = xn_t[row] * sigmoid_f(reduce32(acc));
            } else if (ty == 8u) {
                // Q8_0 K = 256: one 272 B group (17*16) per row.
                const uint8_t* rowp = w + row * 272u;
                esimd::simd<float, 32> acc;
                acc = 0.0f;
                q8_groups<1>(rowp, lo_t, 0, 1, 1, &acc);
                part = xn_t[row] * sigmoid_f(reduce32(acc));
            } else {
                // BF16 K = 256: 512 B per row.
                const uint8_t* rowp = w + row * 512u;
                esimd::simd<float, 64> acc;
                acc = 0.0f;
                bf16_chunks<1>(rowp, lo_t, 0, 4, 1, &acc);
                part = xn_t[row] * sigmoid_f(reduce64(acc));
            }
        }
        esimd::slm_scalar_store<float>((uint32_t)(lid * 4), part);
        esimd::barrier();
        if (lid < 8) {
            const int kk = kg * 8 + lid;
            const int dd = kk * 8 + J;
            if (dd < n) {
                float t = esimd::slm_scalar_load<float>((uint32_t)((0 * 8 + lid) * 4));
                for (int cc = 1; cc < hc; cc++)
                    t += esimd::slm_scalar_load<float>((uint32_t)((cc * 8 + lid) * 4));
                mixed_t[dd] = round_bf16_f32(t / (float)hc);
            }
        }
    }
};

// ---------------------------------------------------------------- batch kernel
// Mirrors haomana.cl::hm_gemv_batch descriptor layout (64 bytes):
//   u64 y; u64 x; u64 w; u32 k, n, row_bytes, ty, row_start, flags, aux,
//   y_pos_stride, pad;
// y comes through kernel args y0..y7 (descriptor y is ignored: pointer values
// loaded from a global struct and used as write targets fault on this driver).
// KS = 4 (8 rows x 4 K-splits per work-group) for occupancy on the small-N
// dense projections (hc_down N=256, inject N=4, alpha/beta N=32).
// grid.x = ceil(max_n / 8) * ndesc, 32 threads per work-group.
struct BatchDescDev {
    uint64_t y;
    uint64_t x;
    uint64_t w;
    uint32_t k, n, row_bytes, ty, row_start, flags, aux, y_pos_stride, pad;
};

struct DenseGemvBatch {
    const BatchDescDev* descs;
    uint64_t pack;  // ndesc[0..8) | ks[8..14) | pos[14..34) | max_n[34..64)
    float* y0;
    float* y1;
    float* y2;
    float* y3;
    float* y4;
    float* y5;
    float* y6;
    float* y7;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<128>();
        const uint32_t ndesc = (uint32_t)(pack & 0xffu);
        const int ks = (int)((pack >> 8) & 0x3fu);
        const uint32_t pos = (uint32_t)((pack >> 14) & 0xfffffu);
        const int rows_per_wg = 32 / ks;
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int row_local = lid / ks;
        const int split = (ks <= 1) ? 0 : (lid - row_local * ks);
        // Linear mapping over the concatenated rows of all descriptors (small-N
        // descriptors no longer launch unused work-groups for max_n).
        const int grow = gid * rows_per_wg + row_local;
        uint32_t di = 0u;
        int off = 0;
        while (di < ndesc) {
            const int dn = (int)descs[di].n;
            if (grow < off + dn) break;
            off += dn;
            di++;
        }
        if (di >= ndesc) return;
        const bool valid = grow - off < (int)descs[di].n;
        const BatchDescDev* dp = descs + di;
        const int row = grow - off;
        const int srow = valid ? row : 0;
        const int k = (int)dp->k;
        const uint32_t ty = dp->ty;
        const uint32_t flags = dp->flags;
        const float aux = sycl::bit_cast<float>(dp->aux);
        const uint32_t y_pos_stride = dp->y_pos_stride;
        const uint8_t* wrow = (const uint8_t*)dp->w + (size_t)srow * (size_t)dp->row_bytes;
        const float* x = (const float*)dp->x;
        const int kind = (ty == 8u) ? 0 : (ty == 13u) ? 1 : (ty == 14u) ? 2 : 3;
        int b0, cnt;
        split_range_rt(kind, k, split, ks, b0, cnt);
        float sum = 0.0f;
        if (valid && cnt > 0) {
            if (kind == 0) sum = row_dot_range<0>(wrow, x, b0, cnt);
            else if (kind == 1) sum = row_dot_range<1>(wrow, x, b0, cnt);
            else if (kind == 2) sum = row_dot_range<2>(wrow, x, b0, cnt);
            else sum = row_dot_range<3>(wrow, x, b0, cnt);
        }
        float* ybase = (di == 0) ? y0 : (di == 1) ? y1 : (di == 2) ? y2 : (di == 3) ? y3
                     : (di == 4) ? y4 : (di == 5) ? y5 : (di == 6) ? y6 : y7;
        if (ks <= 1) {
            if (valid) {
                float* y = (float*)((uint8_t*)ybase + (size_t)pos * (size_t)y_pos_stride);
                y[row] = epilogue(sum, flags, aux);
            }
            return;
        }
        esimd::slm_scalar_store<float>((uint32_t)(lid * 4), sum);
        esimd::barrier();
        if (split == 0 && valid) {
            float tot = esimd::slm_scalar_load<float>((uint32_t)(lid * 4));
            for (int t = 1; t < ks; t++)
                tot += esimd::slm_scalar_load<float>((uint32_t)((lid + t) * 4));
            float* y = (float*)((uint8_t*)ybase + (size_t)pos * (size_t)y_pos_stride);
            y[row] = epilogue(tot, flags, aux);
        }
    }
};

// Same batch mapping as DenseGemvBatch, but with the weight kind fixed at
// compile time (one kernel per type). Used when a decode batch's descriptors
// share a type (e.g. attn_qkv + attn_gate are both Q5_K): no per-row runtime
// kind dispatch, so the kernel keeps the single-kernel bandwidth.
template <int KIND>
struct DenseGemvBatchT {
    const BatchDescDev* descs;
    uint64_t pack;
    float* y0;
    float* y1;
    float* y2;
    float* y3;
    float* y4;
    float* y5;
    float* y6;
    float* y7;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<128>();
        const uint32_t ndesc = (uint32_t)(pack & 0xffu);
        const int ks = (int)((pack >> 8) & 0x3fu);
        const uint32_t pos = (uint32_t)((pack >> 14) & 0xfffffu);
        const int rows_per_wg = 32 / ks;
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int row_local = lid / ks;
        const int split = (ks <= 1) ? 0 : (lid - row_local * ks);
        // Linear mapping over the concatenated rows of all descriptors.
        const int grow = gid * rows_per_wg + row_local;
        uint32_t di = 0u;
        int off = 0;
        while (di < ndesc) {
            const int dn = (int)descs[di].n;
            if (grow < off + dn) break;
            off += dn;
            di++;
        }
        if (di >= ndesc) return;
        const BatchDescDev* dp = descs + di;
        const bool valid = grow - off < (int)dp->n;
        const int row = grow - off;
        const int srow = valid ? row : 0;
        const int k = (int)dp->k;
        const uint32_t flags = dp->flags;
        const float aux = sycl::bit_cast<float>(dp->aux);
        const uint32_t y_pos_stride = dp->y_pos_stride;
        const uint8_t* wrow = (const uint8_t*)dp->w + (size_t)srow * (size_t)dp->row_bytes;
        const float* x = (const float*)dp->x;
        int b0, cnt;
        split_range_rt(KIND, k, split, ks, b0, cnt);
        float sum = 0.0f;
        if (valid && cnt > 0) sum = row_dot_range<KIND>(wrow, x, b0, cnt);
        float* ybase = (di == 0) ? y0 : (di == 1) ? y1 : (di == 2) ? y2 : (di == 3) ? y3
                     : (di == 4) ? y4 : (di == 5) ? y5 : (di == 6) ? y6 : y7;
        if (ks <= 1) {
            if (valid) {
                float* y = (float*)((uint8_t*)ybase + (size_t)pos * (size_t)y_pos_stride);
                y[row] = epilogue(sum, flags, aux);
            }
            return;
        }
        esimd::slm_scalar_store<float>((uint32_t)(lid * 4), sum);
        esimd::barrier();
        if (split == 0 && valid) {
            float tot = esimd::slm_scalar_load<float>((uint32_t)(lid * 4));
            for (int t = 1; t < ks; t++)
                tot += esimd::slm_scalar_load<float>((uint32_t)((lid + t) * 4));
            float* y = (float*)((uint8_t*)ybase + (size_t)pos * (size_t)y_pos_stride);
            y[row] = epilogue(tot, flags, aux);
        }
    }
};

// ---------------------------------------------------------------- 2-row batch (Q8_0 / Q5_K)
// Same batch mapping as DenseGemvBatchT but each thread owns a pair of
// consecutive rows of the SAME descriptor, so each decoded x chunk feeds two
// weight rows (measured +11-19% bandwidth on the large decode projections).
template <int B>
static inline void q8_blk_r2b(esimd::simd<uint8_t, 256>& A0, esimd::simd<uint8_t, 32>& C0,
                              esimd::simd<uint8_t, 256>& A1, esimd::simd<uint8_t, 32>& C1,
                              const float* xg,
                              esimd::simd<float, 32>& acc0, esimd::simd<float, 32>& acc1) {
    esimd::simd<uint8_t, 32> qu0, qu1;
    if constexpr (B < 7) {
        qu0 = cut32<2 + 34 * B>(A0);
        qu1 = cut32<2 + 34 * B>(A1);
    } else {
        qu0 = C0;
        qu1 = C1;
    }
    const float d0 = h2f(get_u16<34 * B>(A0));
    const float d1 = h2f(get_u16<34 * B>(A1));
    esimd::simd<int8_t, 32> qi0 = qu0.template bit_cast_view<int8_t>().read();
    esimd::simd<int8_t, 32> qi1 = qu1.template bit_cast_view<int8_t>().read();
    esimd::simd<float, 32> qf0 = esimd::convert<float>(qi0) * d0;
    esimd::simd<float, 32> qf1 = esimd::convert<float>(qi1) * d1;
    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(xg + 32 * B, kX16);
    acc0 += qf0 * xv;
    acc1 += qf1 * xv;
}

static inline void q8_groups_r2(const uint8_t* p0, const uint8_t* p1, const float* x, int ng,
                                esimd::simd<float, 32>& acc0, esimd::simd<float, 32>& acc1) {
    for (int g = 0; g < ng; ++g) {
        const uint8_t* a = p0 + (size_t)g * 272u;
        const uint8_t* b = p1 + (size_t)g * 272u;
        esimd::simd<uint8_t, 256> A0 = esimd::block_load<uint8_t, 256>(a, kW16);
        esimd::simd<uint8_t, 32> C0 = esimd::block_load<uint8_t, 32>(a + 240, kW16);
        esimd::simd<uint8_t, 256> A1 = esimd::block_load<uint8_t, 256>(b, kW16);
        esimd::simd<uint8_t, 32> C1 = esimd::block_load<uint8_t, 32>(b + 240, kW16);
        const float* xg = x + (size_t)g * 256u;
        q8_blk_r2b<0>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<1>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<2>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<3>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<4>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<5>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<6>(A0, C0, A1, C1, xg, acc0, acc1);
        q8_blk_r2b<7>(A0, C0, A1, C1, xg, acc0, acc1);
    }
}

template <int U, int HIGH>
static inline void q5k_half_r2(esimd::simd<uint8_t, 128>& qs0, esimd::simd<uint8_t, 32>& hb0,
                               const Q5KScales& sc0, float d0, float dmin0,
                               esimd::simd<uint8_t, 128>& qs1, esimd::simd<uint8_t, 32>& hb1,
                               const Q5KScales& sc1, float d1, float dmin1, const float* xb,
                               esimd::simd<float, 32>& acc0, esimd::simd<float, 32>& acc1) {
    constexpr int J = 2 * U + HIGH;
    const float dl0 = d0 * (float)sc0.sv[J];
    const float ml0 = dmin0 * (float)sc0.mv[J];
    const float dl1 = d1 * (float)sc1.sv[J];
    const float ml1 = dmin1 * (float)sc1.mv[J];
    esimd::simd<uint8_t, 32> qb0 = qs0.template select<32, 1>(32 * U).read();
    esimd::simd<uint8_t, 32> qb1 = qs1.template select<32, 1>(32 * U).read();
    esimd::simd<uint8_t, 32> low0, low1;
    if constexpr (HIGH) {
        low0 = qb0 >> (uint8_t)4;
        low1 = qb1 >> (uint8_t)4;
    } else {
        low0 = qb0 & (uint8_t)15;
        low1 = qb1 & (uint8_t)15;
    }
    esimd::simd<uint8_t, 32> qv0 = low0 | hbit4<J>(hb0);
    esimd::simd<uint8_t, 32> qv1 = low1 | hbit4<J>(hb1);
    esimd::simd<float, 32> wv0 = esimd::convert<float>(qv0) * dl0 - ml0;
    esimd::simd<float, 32> wv1 = esimd::convert<float>(qv1) * dl1 - ml1;
    const float* xp = xb + 64 * U + 32 * HIGH;
    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(xp, kX16);
    acc0 += wv0 * xv;
    acc1 += wv1 * xv;
}

static inline void q5k_blocks_r2(const uint8_t* b0, const uint8_t* b1, const float* x, int nb,
                                 esimd::simd<float, 32>& acc0, esimd::simd<float, 32>& acc1) {
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk0 = b0 + (size_t)i * 176u;
        const uint8_t* blk1 = b1 + (size_t)i * 176u;
        esimd::simd<uint8_t, 16> H0 = esimd::block_load<uint8_t, 16>(blk0, kW16);
        esimd::simd<uint8_t, 32> hb0 = esimd::block_load<uint8_t, 32>(blk0 + 16, kW16);
        esimd::simd<uint8_t, 128> qs0 = esimd::block_load<uint8_t, 128>(blk0 + 48, kW16);
        esimd::simd<uint8_t, 16> H1 = esimd::block_load<uint8_t, 16>(blk1, kW16);
        esimd::simd<uint8_t, 32> hb1 = esimd::block_load<uint8_t, 32>(blk1 + 16, kW16);
        esimd::simd<uint8_t, 128> qs1 = esimd::block_load<uint8_t, 128>(blk1 + 48, kW16);
        const Q5KScales sc0 = q5k_scales(H0);
        const Q5KScales sc1 = q5k_scales(H1);
        const float d0 = h2f(get_u16<0>(H0));
        const float dm0 = h2f(get_u16<2>(H0));
        const float d1 = h2f(get_u16<0>(H1));
        const float dm1 = h2f(get_u16<2>(H1));
        const float* xb = x + (size_t)i * 256u;
        q5k_half_r2<0, 0>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<0, 1>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<1, 0>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<1, 1>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<2, 0>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<2, 1>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<3, 0>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
        q5k_half_r2<3, 1>(qs0, hb0, sc0, d0, dm0, qs1, hb1, sc1, d1, dm1, xb, acc0, acc1);
    }
}

template <int KIND>
struct DenseGemvBatch2R {
    const BatchDescDev* descs;
    uint64_t pack;
    float* y0;
    float* y1;
    float* y2;
    float* y3;
    float* y4;
    float* y5;
    float* y6;
    float* y7;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const uint32_t ndesc = (uint32_t)(pack & 0xffu);
        const uint32_t pos = (uint32_t)((pack >> 14) & 0xfffffu);
        const int pidx = (int)it.get_group(0) * 32 + (int)it.get_local_id(0);
        uint32_t di = 0u;
        int pair_off = 0;
        while (di < ndesc) {
            const int dn = (int)descs[di].n;
            const int dp = (dn + 1) >> 1;
            if (pidx < pair_off + dp) break;
            pair_off += dp;
            di++;
        }
        if (di >= ndesc) return;
        const BatchDescDev* dp = descs + di;
        const int pair_local = pidx - pair_off;
        const int row0 = pair_local * 2;
        const bool valid0 = row0 < (int)dp->n;
        const bool valid1 = row0 + 1 < (int)dp->n;
        if (!valid0) return;
        const int k = (int)dp->k;
        const uint32_t flags = dp->flags;
        const float aux = sycl::bit_cast<float>(dp->aux);
        const uint32_t y_pos_stride = dp->y_pos_stride;
        const int rb = (int)dp->row_bytes;
        const uint8_t* w0 = (const uint8_t*)dp->w + (size_t)row0 * (size_t)rb;
        const uint8_t* w1 = valid1 ? w0 + rb : w0;
        const float* x = (const float*)dp->x;
        float s0 = 0.0f, s1 = 0.0f;
        int cnt = k >> 5;
        if constexpr (KIND == 0) {
            const bool aligned = ((uintptr_t)w0 & 15u) == 0u && ((uintptr_t)w1 & 15u) == 0u;
            if (aligned && (k & 255) == 0) {
                esimd::simd<float, 32> a0 = 0.0f, a1 = 0.0f;
                q8_groups_r2(w0, w1, x, k >> 8, a0, a1);
                s0 = reduce32(a0);
                s1 = reduce32(a1);
            } else {
                float o0[1], o1[1];
                row_dot_multi<0, 1>(w0, x, 0, 0, cnt, 1, o0);
                row_dot_multi<0, 1>(w1, x, 0, 0, cnt, 1, o1);
                s0 = o0[0];
                s1 = o1[0];
            }
        } else {
            const bool aligned = ((uintptr_t)w0 & 15u) == 0u && ((uintptr_t)w1 & 15u) == 0u;
            if (aligned && (k & 255) == 0) {
                esimd::simd<float, 32> a0 = 0.0f, a1 = 0.0f;
                q5k_blocks_r2(w0, w1, x, k >> 8, a0, a1);
                s0 = reduce32(a0);
                s1 = reduce32(a1);
            } else {
                float o0[1], o1[1];
                row_dot_multi<1, 1>(w0, x, 0, 0, cnt, 1, o0);
                row_dot_multi<1, 1>(w1, x, 0, 0, cnt, 1, o1);
                s0 = o0[0];
                s1 = o1[0];
            }
        }
        float* ybase = (di == 0) ? y0 : (di == 1) ? y1 : (di == 2) ? y2 : (di == 3) ? y3
                     : (di == 4) ? y4 : (di == 5) ? y5 : (di == 6) ? y6 : y7;
        float* y = (float*)((uint8_t*)ybase + (size_t)pos * (size_t)y_pos_stride);
        y[row0] = epilogue(s0, flags, aux);
        if (valid1) y[row0 + 1] = epilogue(s1, flags, aux);
    }
};

// ---------------------------------------------------------------- MoE decode
// Routed gate/up for one token (IQ4_XS, K = hidden, FF rows per expert),
// fused with the SiLU*gate activation. One thread owns row rr of expert e and
// computes both the gate and the up dot product (the same x is reused).
// Expert bases come from the device u64 array `bases` (layout of
// hm_moe_gu_routed_v2: gate at bases[e], up at bases[e] + up_off).
// IQ4_XS block: 136 B (d f16, scales_h u16, scales_l[4], qs[128]); the qs
// payload starts at blk+8 and is 8-aligned when the row base is 16-aligned
// (row_bytes = (n/256)*136, up_off multiple of 16).
// Code lookup uses a 256-entry half2 SLM LUT: each entry b holds the fp16
// pair (kv[b & 15], kv[b >> 4]) of the two 4-bit codes packed in byte b, so
// one slm_gather<uint32_t,16> per 16-byte sub-block decodes 32 weights
// (the IQ4 codes are small integers, exactly representable in fp16).
static constexpr auto kW8 = esimd::properties{
    esimd::alignment<8>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>};
static constexpr uint32_t kLutOff = 0;  // SLM byte offset of the 256x4 B LUT

static inline void lut_init(int lid) {
    // 32 lanes x 8 entries: lane writes b = lid + 32*k.
    for (int k = 0; k < 8; ++k) {
        const int b = lid + 32 * k;
        const int lo = b & 15;
        const int hi = b >> 4;
        // fp16 bit patterns of KVALUES_IQ4NL (-127 .. 113). NOTE: ESIMD
        // convert<uint16_t>(convert<half>(f)) is a numeric conversion, not a
        // bit cast (it produced tiny subnormal fp16 codes -> zero weights);
        // the exact patterns are tabulated here.
        static const uint16_t kv16[16] = {
            0xd7f0u, 0xd680u, 0xd530u, 0xd410u, 0xd220u, 0xd060u, 0xcd80u, 0xc900u,
            0x3c00u, 0x4a80u, 0x4e40u, 0x50c0u, 0x52a0u, 0x5450u, 0x5590u, 0x5710u};
        const uint16_t u0 = kv16[lo];
        const uint16_t u1 = kv16[hi];
        esimd::slm_scalar_store<uint32_t>(
            kLutOff + (uint32_t)(b * 4),
            (uint32_t)u0 | ((uint32_t)u1 << 16));
    }
}

static inline esimd::simd<float, 32> iq4_dec32(esimd::simd<uint8_t, 16> qb) {
    esimd::simd<uint32_t, 16> off = esimd::convert<uint32_t>(qb) * 4u + kLutOff;
    esimd::simd<uint32_t, 16> p = esimd::slm_gather<uint32_t, 16>(off);
    // Each LUT entry packs (kv[lo], kv[hi]) for one qs byte; the half view is
    // interleaved lo0, hi0, lo1, hi1, ... while IQ4_XS stores the low nibbles
    // of the 16 bytes first (elements 0..15) and the high nibbles second
    // (elements 16..31): de-interleave before pairing with x.
    esimd::simd<sycl::half, 32> h = p.template bit_cast_view<sycl::half>().read();
    esimd::simd<sycl::half, 16> lo = h.template select<16, 2>(0).read();
    esimd::simd<sycl::half, 16> hi = h.template select<16, 2>(1).read();
    esimd::simd<sycl::half, 32> out;
    out.template select<16, 1>(0) = lo;
    out.template select<16, 1>(16) = hi;
    return esimd::convert<float>(out);
}

template <int IB>
static inline void iq4_sub2(esimd::simd<uint8_t, 128> qsg,
                            esimd::simd<uint8_t, 128> qsu,
                            esimd::simd<uint8_t, 8> Hg,
                            esimd::simd<uint8_t, 8> Hu,
                            float dg, uint32_t shg, float du, uint32_t shu,
                            const float* xb,
                            esimd::simd<float, 32>& accg, esimd::simd<float, 32>& accu) {
    const uint32_t slg = (uint32_t)Hg[4 + (IB >> 1)];
    const uint32_t slu = (uint32_t)Hu[4 + (IB >> 1)];
    const uint32_t lsg = ((slg >> (4 * (IB & 1))) & 15u) | (((shg >> (2 * IB)) & 3u) << 4);
    const uint32_t lsu = ((slu >> (4 * (IB & 1))) & 15u) | (((shu >> (2 * IB)) & 3u) << 4);
    const float dlg = dg * (float)((int)lsg - 32);
    const float dlu = du * (float)((int)lsu - 32);
    esimd::simd<uint8_t, 16> qg = qsg.template select<16, 1>(16 * IB).read();
    esimd::simd<uint8_t, 16> qu = qsu.template select<16, 1>(16 * IB).read();
    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(xb + 32 * IB, kX16);
    accg += (iq4_dec32(qg) * dlg) * xv;
    accu += (iq4_dec32(qu) * dlu) * xv;
}

// Two-row variant: same x chunk is reused for four dot products (gate/up of
// rows rr and rr+1 of one expert).
template <int IB>
static inline void iq4_sub2x2(esimd::simd<uint8_t, 128> qsg0,
                              esimd::simd<uint8_t, 128> qsu0,
                              esimd::simd<uint8_t, 128> qsg1,
                              esimd::simd<uint8_t, 128> qsu1,
                              esimd::simd<uint8_t, 8> Hg0,
                              esimd::simd<uint8_t, 8> Hu0,
                              esimd::simd<uint8_t, 8> Hg1,
                              esimd::simd<uint8_t, 8> Hu1,
                              float dg0, uint32_t shg0, float du0, uint32_t shu0,
                              float dg1, uint32_t shg1, float du1, uint32_t shu1,
                              const float* xb,
                              esimd::simd<float, 32>& accg0, esimd::simd<float, 32>& accu0,
                              esimd::simd<float, 32>& accg1, esimd::simd<float, 32>& accu1) {
    const uint32_t s0g = (uint32_t)Hg0[4 + (IB >> 1)];
    const uint32_t s0u = (uint32_t)Hu0[4 + (IB >> 1)];
    const uint32_t s1g = (uint32_t)Hg1[4 + (IB >> 1)];
    const uint32_t s1u = (uint32_t)Hu1[4 + (IB >> 1)];
    const uint32_t l0g = ((s0g >> (4 * (IB & 1))) & 15u) | (((shg0 >> (2 * IB)) & 3u) << 4);
    const uint32_t l0u = ((s0u >> (4 * (IB & 1))) & 15u) | (((shu0 >> (2 * IB)) & 3u) << 4);
    const uint32_t l1g = ((s1g >> (4 * (IB & 1))) & 15u) | (((shg1 >> (2 * IB)) & 3u) << 4);
    const uint32_t l1u = ((s1u >> (4 * (IB & 1))) & 15u) | (((shu1 >> (2 * IB)) & 3u) << 4);
    const float d0g = dg0 * (float)((int)l0g - 32);
    const float d0u = du0 * (float)((int)l0u - 32);
    const float d1g = dg1 * (float)((int)l1g - 32);
    const float d1u = du1 * (float)((int)l1u - 32);
    esimd::simd<float, 32> xv = esimd::block_load<float, 32>(xb + 32 * IB, kX16);
    esimd::simd<uint8_t, 16> q;
    q = qsg0.template select<16, 1>(16 * IB).read();
    accg0 += (iq4_dec32(q) * d0g) * xv;
    q = qsu0.template select<16, 1>(16 * IB).read();
    accu0 += (iq4_dec32(q) * d0u) * xv;
    q = qsg1.template select<16, 1>(16 * IB).read();
    accg1 += (iq4_dec32(q) * d1g) * xv;
    q = qsu1.template select<16, 1>(16 * IB).read();
    accu1 += (iq4_dec32(q) * d1u) * xv;
}

struct MoeGuActIq4 {
    float* acts;
    const float* x;
    // Per-expert record bases passed as kernel args (h <= 8), so the host
    // needs no H2D copy / barrier before the kernel.
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    int n, ff, h, up_off, row_bytes;
    // Fused shared-expert tail (2 extra work-groups, see grid in gpu.rs):
    //   wg = (h*ff/2 + 31)/32     -> acts[shared_act_off + j] = bf16(silu(gu[sg_off+j]) *
    //                               gu[sg_off+ff+j])   (shared gate/up from moe1 batch)
    //   wg = (h*ff/2 + 31)/32 + 1 -> g_gate[0] = sigmoid(dot(mixed, gil))
    float* gu;
    const float* gil;
    float* g_gate;
    int sg_off, shared_act_off;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024 + 128>();
        const int lid = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0);
        const int total = h * ff;
        // Two rows per thread; ff is even (checked on the host).
        const int half = total >> 1;
        const int tail_wg = (half + 31) / 32;
        if (gid >= tail_wg) {
            if (gid == tail_wg) {
                for (int j = lid; j < ff; j += 32) {
                    const float g = gu[sg_off + j];
                    const float u = gu[sg_off + ff + j];
                    acts[shared_act_off + j] = round_bf16_f32(silu_f(g) * u);
                }
            } else {
                float acc = 0.0f;
                for (int i = lid; i < n; i += 32) acc += x[i] * gil[i];
                esimd::slm_scalar_store<float>((uint32_t)(1024 + lid * 4), acc);
                esimd::barrier();
                if (lid == 0) {
                    float tot = 0.0f;
                    for (int t = 0; t < 32; ++t) tot += esimd::slm_scalar_load<float>((uint32_t)(1024 + t * 4));
                    g_gate[0] = 1.0f / (1.0f + esimd::exp(-tot));
                }
            }
            return;
        }
        lut_init(lid);
        esimd::barrier();
        const int t = gid * 32 + lid;
        if (t >= half) return;
        const int grow = t * 2;
        const int e = grow / ff;
        const int rr = grow - e * ff;
        uint64_t base = b0;
        switch (e) {
            case 1: base = b1; break;
            case 2: base = b2; break;
            case 3: base = b3; break;
            case 4: base = b4; break;
            case 5: base = b5; break;
            case 6: base = b6; break;
            case 7: base = b7; break;
            default: break;
        }
        const uint8_t* wg0 = (const uint8_t*)(base + (uint64_t)rr * (uint64_t)row_bytes);
        const uint8_t* wg1 = wg0 + row_bytes;
        const uint8_t* wu0 = wg0 + up_off;
        const uint8_t* wu1 = wg1 + up_off;
        esimd::simd<float, 32> ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        const int nb = n >> 8;
        for (int bi = 0; bi < nb; ++bi) {
            const size_t bo = (size_t)bi * 136u;
            esimd::simd<uint8_t, 8> Hg0 = esimd::block_load<uint8_t, 8>(wg0 + bo, kW8);
            esimd::simd<uint8_t, 8> Hu0 = esimd::block_load<uint8_t, 8>(wu0 + bo, kW8);
            esimd::simd<uint8_t, 8> Hg1 = esimd::block_load<uint8_t, 8>(wg1 + bo, kW8);
            esimd::simd<uint8_t, 8> Hu1 = esimd::block_load<uint8_t, 8>(wu1 + bo, kW8);
            const float dg0 = h2f(get_u16<0>(Hg0));
            const float du0 = h2f(get_u16<0>(Hu0));
            const float dg1 = h2f(get_u16<0>(Hg1));
            const float du1 = h2f(get_u16<0>(Hu1));
            const uint32_t shg0 = get_u16<2>(Hg0), shu0 = get_u16<2>(Hu0);
            const uint32_t shg1 = get_u16<2>(Hg1), shu1 = get_u16<2>(Hu1);
            esimd::simd<uint8_t, 128> qsg0 = esimd::block_load<uint8_t, 128>(wg0 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsu0 = esimd::block_load<uint8_t, 128>(wu0 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsg1 = esimd::block_load<uint8_t, 128>(wg1 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsu1 = esimd::block_load<uint8_t, 128>(wu1 + bo + 8, kW8);
            const float* xb = x + (size_t)bi * 256u;
            iq4_sub2x2<0>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<1>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<2>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<3>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<4>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<5>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<6>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<7>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
        }
        acts[grow] = round_bf16_f32(silu_f(reduce32(ag0)) * reduce32(au0));
        acts[grow + 1] = round_bf16_f32(silu_f(reduce32(ag1)) * reduce32(au1));
    }
};

// P1-6: 4 rows per thread (two sequential 2-row pairs) for the routed
// gate/up IQ4_XS decode kernel. h=8 experts x ff=512 rows = 4096 rows ->
// 1024 threads = 32 WGs (one resident wave on the B570) instead of 64 WGs
// (two waves, second wave only 28/36 full). Each thread reuses the same x
// chunk for 4 rows x gate/up (8 dot products); the two pairs are processed
// one after the other to keep register pressure at the 2-row kernel's level.
struct MoeGuActIq4R4 {
    float* acts;
    const float* x;
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    int n, ff, h, up_off, row_bytes;
    float* gu;
    const float* gil;
    float* g_gate;
    int sg_off, shared_act_off;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024 + 128>();
        const int lid = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0);
        const int total = h * ff;
        const int quarter = total >> 2;
        const int tail_wg = (quarter + 31) / 32;
        if (gid >= tail_wg) {
            if (gid == tail_wg) {
                for (int j = lid; j < ff; j += 32) {
                    const float g = gu[sg_off + j];
                    const float u = gu[sg_off + ff + j];
                    acts[shared_act_off + j] = round_bf16_f32(silu_f(g) * u);
                }
            } else {
                float acc = 0.0f;
                for (int i = lid; i < n; i += 32) acc += x[i] * gil[i];
                esimd::slm_scalar_store<float>((uint32_t)(1024 + lid * 4), acc);
                esimd::barrier();
                if (lid == 0) {
                    float tot = 0.0f;
                    for (int t = 0; t < 32; ++t) tot += esimd::slm_scalar_load<float>((uint32_t)(1024 + t * 4));
                    g_gate[0] = 1.0f / (1.0f + esimd::exp(-tot));
                }
            }
            return;
        }
        lut_init(lid);
        esimd::barrier();
        const int t = gid * 32 + lid;
        if (t >= quarter) return;
        const int grow0 = t * 4;
        const int e = grow0 / ff;
        const int rr = grow0 - e * ff;
        uint64_t base = b0;
        switch (e) {
            case 1: base = b1; break;
            case 2: base = b2; break;
            case 3: base = b3; break;
            case 4: base = b4; break;
            case 5: base = b5; break;
            case 6: base = b6; break;
            case 7: base = b7; break;
            default: break;
        }
        const uint8_t* wg = (const uint8_t*)(base + (uint64_t)rr * (uint64_t)row_bytes);
        const int nb = n >> 8;
#pragma unroll 1
        for (int pair = 0; pair < 2; ++pair) {
            const uint8_t* wg0 = wg + (size_t)(pair * 2) * (size_t)row_bytes;
            const uint8_t* wg1 = wg0 + row_bytes;
            const uint8_t* wu0 = wg0 + up_off;
            const uint8_t* wu1 = wg1 + up_off;
            esimd::simd<float, 32> ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                const size_t bo = (size_t)bi * 136u;
                esimd::simd<uint8_t, 8> Hg0 = esimd::block_load<uint8_t, 8>(wg0 + bo, kW8);
                esimd::simd<uint8_t, 8> Hu0 = esimd::block_load<uint8_t, 8>(wu0 + bo, kW8);
                esimd::simd<uint8_t, 8> Hg1 = esimd::block_load<uint8_t, 8>(wg1 + bo, kW8);
                esimd::simd<uint8_t, 8> Hu1 = esimd::block_load<uint8_t, 8>(wu1 + bo, kW8);
                const float dg0 = h2f(get_u16<0>(Hg0));
                const float du0 = h2f(get_u16<0>(Hu0));
                const float dg1 = h2f(get_u16<0>(Hg1));
                const float du1 = h2f(get_u16<0>(Hu1));
                const uint32_t shg0 = get_u16<2>(Hg0), shu0 = get_u16<2>(Hu0);
                const uint32_t shg1 = get_u16<2>(Hg1), shu1 = get_u16<2>(Hu1);
                esimd::simd<uint8_t, 128> qsg0 = esimd::block_load<uint8_t, 128>(wg0 + bo + 8, kW8);
                esimd::simd<uint8_t, 128> qsu0 = esimd::block_load<uint8_t, 128>(wu0 + bo + 8, kW8);
                esimd::simd<uint8_t, 128> qsg1 = esimd::block_load<uint8_t, 128>(wg1 + bo + 8, kW8);
                esimd::simd<uint8_t, 128> qsu1 = esimd::block_load<uint8_t, 128>(wu1 + bo + 8, kW8);
                const float* xb = x + (size_t)bi * 256u;
                iq4_sub2x2<0>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<1>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<2>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<3>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<4>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<5>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<6>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                iq4_sub2x2<7>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                              dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            }
            const int g0 = grow0 + pair * 2;
            acts[g0] = round_bf16_f32(silu_f(reduce32(ag0)) * reduce32(au0));
            acts[g0 + 1] = round_bf16_f32(silu_f(reduce32(ag1)) * reduce32(au1));
        }
    }
};

extern "C" void hm_esimd_launch_moe_gu_act_r4(sycl::queue* q, float* acts, const float* x,
                                              uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3,
                                              uint64_t b4, uint64_t b5, uint64_t b6, uint64_t b7,
                                              int n, int ff, int h, int up_off, int row_bytes,
                                              float* gu, const float* gil, float* g_gate,
                                              int sg_off, int shared_act_off) {
    const size_t wgs = (size_t)((h * ff / 4 + 31) / 32) + 2;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    MoeGuActIq4R4{acts, x, b0, b1, b2, b3, b4, b5, b6, b7, n, ff, h, up_off,
                                  row_bytes, gu, gil, g_gate, sg_off, shared_act_off});
}

// Routed down (Q4_K, K = ff) + shared expert down (Q8_0, K = ff) in one
// launch. Output layout matches hm_moe_down_routed_v2: rows [0, h*n) are the
// routed experts (expert e at e*n), rows [h*n, (h+1)*n) the shared expert.
// Q4_K block: 144 B (d f16, dmin f16, scales[12], qs[128]); header scales use
// the same 6-bit packing as Q5_K (q5k_scales).
template <int U>
static inline void q4k_chunk(esimd::simd<uint8_t, 128> qs, const Q5KScales& sc,
                             float d, float dmin, const float* xb,
                             esimd::simd<float, 32>& acc) {
    const float dl0 = d * (float)sc.sv[2 * U];
    const float ml0 = dmin * (float)sc.mv[2 * U];
    const float dl1 = d * (float)sc.sv[2 * U + 1];
    const float ml1 = dmin * (float)sc.mv[2 * U + 1];
    esimd::simd<uint8_t, 32> qb = qs.template select<32, 1>(32 * U).read();
    esimd::simd<float, 32> fl = esimd::convert<float>(qb & (uint8_t)15) * dl0 - ml0;
    esimd::simd<float, 32> fh = esimd::convert<float>(qb >> (uint8_t)4) * dl1 - ml1;
    esimd::simd<float, 32> xl = esimd::block_load<float, 32>(xb + 64 * U, kX16);
    esimd::simd<float, 32> xh = esimd::block_load<float, 32>(xb + 64 * U + 32, kX16);
    acc += fl * xl + fh * xh;
}

// One Q4_K block (256 elements) for 4 rows, loading each row's 144 B block
// header + qs payload once (the 4 chunks of 64 elements reuse it from
// registers instead of re-reading the block from L1 four times).
static inline void q4k_block4(const uint8_t* blk0, const uint8_t* blk1,
                              const uint8_t* blk2, const uint8_t* blk3,
                              const float* xb,
                              esimd::simd<float, 32>& a0, esimd::simd<float, 32>& a1,
                              esimd::simd<float, 32>& a2, esimd::simd<float, 32>& a3) {
    const uint8_t* blks[4] = {blk0, blk1, blk2, blk3};
    esimd::simd<uint8_t, 128> qs[4];
    Q5KScales sc[4];
    float dv[4], dmv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        esimd::simd<uint8_t, 16> H = esimd::block_load<uint8_t, 16>(blks[r], kW16);
        qs[r] = esimd::block_load<uint8_t, 128>(blks[r] + 16, kW16);
        dv[r] = h2f(get_u16<0>(H));
        dmv[r] = h2f(get_u16<2>(H));
        sc[r] = q5k_scales(H);
    }
    esimd::simd<float, 32>* accs[4] = {&a0, &a1, &a2, &a3};
#pragma unroll
    for (int U = 0; U < 4; ++U) {
        esimd::simd<float, 32> xl = esimd::block_load<float, 32>(xb + 64 * U, kX16);
        esimd::simd<float, 32> xh = esimd::block_load<float, 32>(xb + 64 * U + 32, kX16);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float dl0 = dv[r] * (float)sc[r].sv[2 * U];
            const float ml0 = dmv[r] * (float)sc[r].mv[2 * U];
            const float dl1 = dv[r] * (float)sc[r].sv[2 * U + 1];
            const float ml1 = dmv[r] * (float)sc[r].mv[2 * U + 1];
            esimd::simd<uint8_t, 32> qb = qs[r].template select<32, 1>(32 * U).read();
            esimd::simd<float, 32> fl = esimd::convert<float>(qb & (uint8_t)15) * dl0 - ml0;
            esimd::simd<float, 32> fh = esimd::convert<float>(qb >> (uint8_t)4) * dl1 - ml1;
            *accs[r] += fl * xl + fh * xh;
        }
    }
}

struct MoeDownQ4K {
    float* y;
    const float* x;
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    const uint8_t* shared_w;
    int down_off, shared_row_bytes, ff, n, h, row_bytes_down;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int routed = h * n;
        const int total = routed + n;
        // Four rows per thread (n % 4 == 0): rows of one expert share x.
        const int row0 = ((int)it.get_group(0) * 32 + (int)it.get_local_id(0)) * 4;
        if (row0 >= total) return;
        if (row0 < routed) {
            // routed region: [0, routed), routed % 4 == 0 (n % 4 == 0)
            const int e = row0 / n;
            const int rr = row0 - e * n;
            uint64_t bex = b0;
            switch (e) {
                case 1: bex = b1; break;
                case 2: bex = b2; break;
                case 3: bex = b3; break;
                case 4: bex = b4; break;
                case 5: bex = b5; break;
                case 6: bex = b6; break;
                case 7: bex = b7; break;
                default: break;
            }
            const uint8_t* base = (const uint8_t*)(bex + (uint64_t)down_off);
            const size_t rs = (size_t)rr * (size_t)row_bytes_down;
            const uint8_t* w0 = base + rs;
            const uint8_t* w1 = w0 + row_bytes_down;
            const uint8_t* w2 = w1 + row_bytes_down;
            const uint8_t* w3 = w2 + row_bytes_down;
            const float* xb = x + (size_t)e * (size_t)ff;
            esimd::simd<float, 32> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const int nb = ff >> 8;
            for (int bi = 0; bi < nb; ++bi) {
                const size_t bo = (size_t)bi * 144u;
                q4k_block4(w0 + bo, w1 + bo, w2 + bo, w3 + bo, xb + (size_t)bi * 256u,
                           a0, a1, a2, a3);
            }
            y[row0] = reduce32(a0);
            y[row0 + 1] = reduce32(a1);
            y[row0 + 2] = reduce32(a2);
            y[row0 + 3] = reduce32(a3);
        } else {
            // shared expert: rows [routed, routed+n), n % 4 == 0
            const int s0 = row0 - routed;
            const float* xb = x + (size_t)h * (size_t)ff;
            const int ng = ff >> 8;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* wrow = shared_w + (size_t)(s0 + r) * (size_t)shared_row_bytes;
                esimd::simd<float, 32> acc = 0.0f;
                q8_groups<1>(wrow, xb, 0, ng, 1, &acc);
                y[row0 + r] = reduce32(acc);
            }
        }
    }
};

// ------------------------------------------------------------------ multi-token MoE (verify window)
// Tokens of a speculative verify window share one launch: token b uses the
// workspace slot at `base + b*stride` (floats), its routed expert bases live in
// device memory at `bases[b*8 + e]` and its hit count at `hs[b]` (the host
// uploads both once per layer). Work-groups are laid out in fixed per-token
// blocks sized for the maximum h = 8; idle blocks return immediately.
struct MoeGuActIq4Mt {
    float* acts;
    const float* x;
    const uint64_t* bases;
    const uint32_t* hs;
    int n, ff, up_off, row_bytes;
    float* gu;
    const float* gil;
    float* g_gate;
    int sg_off, wg_per_tok, stride, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024 + 128>();
        const int lid = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0);
        const int b = gid / wg_per_tok;
        if (b >= m) return;
        const int g = gid - b * wg_per_tok;
        const int h = (int)hs[b];
        const size_t off = (size_t)b * (size_t)stride;
        const float* xb_tok = x + off;
        float* acts_tok = acts + off;
        float* gu_tok = gu + off;
        float* gg_tok = g_gate + off;
        const int total = h * ff;
        const int half = total >> 1;
        const int tail_wg = (half + 31) / 32;
        if (g >= tail_wg) {
            if (g == tail_wg) {
                for (int j = lid; j < ff; j += 32) {
                    const float gv = gu_tok[sg_off + j];
                    const float uv = gu_tok[sg_off + ff + j];
                    acts_tok[total + j] = round_bf16_f32(silu_f(gv) * uv);
                }
            } else if (g == tail_wg + 1) {
                float acc = 0.0f;
                for (int i = lid; i < n; i += 32) acc += xb_tok[i] * gil[i];
                esimd::slm_scalar_store<float>((uint32_t)(1024 + lid * 4), acc);
                esimd::barrier();
                if (lid == 0) {
                    float tot = 0.0f;
                    for (int t = 0; t < 32; ++t) tot += esimd::slm_scalar_load<float>((uint32_t)(1024 + t * 4));
                    gg_tok[0] = 1.0f / (1.0f + esimd::exp(-tot));
                }
            }
            return;
        }
        lut_init(lid);
        esimd::barrier();
        const int t = g * 32 + lid;
        if (t >= half) return;
        const int grow = t * 2;
        const int e = grow / ff;
        const int rr = grow - e * ff;
        const uint64_t base = bases[b * 8 + e];
        const uint8_t* wg0 = (const uint8_t*)(base + (uint64_t)rr * (uint64_t)row_bytes);
        const uint8_t* wg1 = wg0 + row_bytes;
        const uint8_t* wu0 = wg0 + up_off;
        const uint8_t* wu1 = wg1 + up_off;
        esimd::simd<float, 32> ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        const int nb = n >> 8;
        for (int bi = 0; bi < nb; ++bi) {
            const size_t bo = (size_t)bi * 136u;
            esimd::simd<uint8_t, 8> Hg0 = esimd::block_load<uint8_t, 8>(wg0 + bo, kW8);
            esimd::simd<uint8_t, 8> Hu0 = esimd::block_load<uint8_t, 8>(wu0 + bo, kW8);
            esimd::simd<uint8_t, 8> Hg1 = esimd::block_load<uint8_t, 8>(wg1 + bo, kW8);
            esimd::simd<uint8_t, 8> Hu1 = esimd::block_load<uint8_t, 8>(wu1 + bo, kW8);
            const float dg0 = h2f(get_u16<0>(Hg0));
            const float du0 = h2f(get_u16<0>(Hu0));
            const float dg1 = h2f(get_u16<0>(Hg1));
            const float du1 = h2f(get_u16<0>(Hu1));
            const uint32_t shg0 = get_u16<2>(Hg0), shu0 = get_u16<2>(Hu0);
            const uint32_t shg1 = get_u16<2>(Hg1), shu1 = get_u16<2>(Hu1);
            esimd::simd<uint8_t, 128> qsg0 = esimd::block_load<uint8_t, 128>(wg0 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsu0 = esimd::block_load<uint8_t, 128>(wu0 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsg1 = esimd::block_load<uint8_t, 128>(wg1 + bo + 8, kW8);
            esimd::simd<uint8_t, 128> qsu1 = esimd::block_load<uint8_t, 128>(wu1 + bo + 8, kW8);
            const float* xb = xb_tok + (size_t)bi * 256u;
            iq4_sub2x2<0>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<1>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<2>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<3>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<4>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<5>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<6>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
            iq4_sub2x2<7>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0,
                          dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
        }
        acts_tok[grow] = round_bf16_f32(silu_f(reduce32(ag0)) * reduce32(au0));
        acts_tok[grow + 1] = round_bf16_f32(silu_f(reduce32(ag1)) * reduce32(au1));
    }
};

struct MoeDownQ4KMt {
    float* y;
    const float* x;
    const uint64_t* bases;
    const uint32_t* hs;
    const uint8_t* shared_w;
    int down_off, shared_row_bytes, ff, n, row_bytes_down, wg_per_tok, stride, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int b = gid / wg_per_tok;
        if (b >= m) return;
        const int g = gid - b * wg_per_tok;
        const int h = (int)hs[b];
        const size_t off = (size_t)b * (size_t)stride;
        const float* xb_tok = x + off;
        float* y_tok = y + off;
        const int routed = h * n;
        const int total = routed + n;
        const int row0 = (g * 32 + (int)it.get_local_id(0)) * 4;
        if (row0 >= total) return;
        if (row0 < routed) {
            const int e = row0 / n;
            const int rr = row0 - e * n;
            const uint64_t bex = bases[b * 8 + e];
            const uint8_t* base = (const uint8_t*)(bex + (uint64_t)down_off);
            const size_t rs = (size_t)rr * (size_t)row_bytes_down;
            const uint8_t* w0 = base + rs;
            const uint8_t* w1 = w0 + row_bytes_down;
            const uint8_t* w2 = w1 + row_bytes_down;
            const uint8_t* w3 = w2 + row_bytes_down;
            const float* xb = xb_tok + (size_t)e * (size_t)ff;
            esimd::simd<float, 32> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const int nb = ff >> 8;
            for (int bi = 0; bi < nb; ++bi) {
                const size_t bo = (size_t)bi * 144u;
                q4k_block4(w0 + bo, w1 + bo, w2 + bo, w3 + bo, xb + (size_t)bi * 256u,
                           a0, a1, a2, a3);
            }
            y_tok[row0] = reduce32(a0);
            y_tok[row0 + 1] = reduce32(a1);
            y_tok[row0 + 2] = reduce32(a2);
            y_tok[row0 + 3] = reduce32(a3);
        } else {
            const int s0 = row0 - routed;
            const float* xb = xb_tok + (size_t)h * (size_t)ff;
            const int ng = ff >> 8;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* wrow = shared_w + (size_t)(s0 + r) * (size_t)shared_row_bytes;
                esimd::simd<float, 32> acc = 0.0f;
                q8_groups<1>(wrow, xb, 0, ng, 1, &acc);
                y_tok[row0 + r] = reduce32(acc);
            }
        }
    }
};

// ---------------------------------------------------------------- launchers
// Host-side launchers only exist so the SYCL compiler emits the device kernels
// into the AOT image; the HaoMana Rust host launches them directly via L0.
#define HM_DEFINE_SINGLE(NAME, KIND)                                                        \
    extern "C" void hm_esimd_launch_##NAME(sycl::queue* q, const float* x,                  \
                                           const uint8_t* w, float* y, uint64_t nk,         \
                                           uint32_t flags_ks, float aux) {                  \
        const int N = (int)(uint32_t)nk;                                                    \
        const int ks = (int)((flags_ks >> 8) & 0xffu);                                      \
        const size_t rows = (size_t)(32 / ks);                                              \
        const size_t wgs = (size_t)((N + (int)rows - 1) / (int)rows);                       \
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),    \
                        DenseGemv<KIND>{y, x, w, nk, flags_ks, aux});                       \
    }

HM_DEFINE_SINGLE(q8, 0)
HM_DEFINE_SINGLE(q5k, 1)
HM_DEFINE_SINGLE(q6k, 2)
HM_DEFINE_SINGLE(bf16, 3)

extern "C" void hm_esimd_launch_q8_r2(sycl::queue* q, const float* x, const uint8_t* w,
                                      float* y, uint64_t nk, uint32_t flags, float aux) {
    const int N = (int)(uint32_t)nk;
    const size_t wgs = (size_t)((N + 63) / 64);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    DenseGemvQ8R2{y, x, w, nk, flags, aux});
}

#define HM_DEFINE_MT(NAME, KIND)                                                            \
    extern "C" void hm_esimd_launch_mt_##NAME(sycl::queue* q, const float* x,               \
                                              const uint8_t* w, float* y, uint64_t nk,      \
                                              uint32_t flags_ks, float aux, int M,          \
                                              int x_stride, int y_stride) {                 \
        const int N = (int)(uint32_t)nk;                                                    \
        const int ks = (int)((flags_ks >> 8) & 0xffu);                                      \
        const size_t rows = (size_t)(32 / ks);                                              \
        const size_t wgs = (size_t)((N + (int)rows - 1) / (int)rows);                       \
        const size_t gy = (size_t)((M + 3) / 4);                                            \
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * gy * 32),                    \
                                          sycl::range<1>(32)),                              \
                        DenseGemvMt<KIND>{y, x, w, nk, flags_ks, aux, M, x_stride, y_stride}); \
    }

HM_DEFINE_MT(q8, 0)
HM_DEFINE_MT(q5k, 1)
HM_DEFINE_MT(q6k, 2)
HM_DEFINE_MT(bf16, 3)

extern "C" void hm_esimd_launch_batch(sycl::queue* q, const BatchDescDev* descs,
                                      uint64_t pack, float* y0, float* y1, float* y2, float* y3,
                                      float* y4, float* y5, float* y6, float* y7) {
    const int total_n = (int)(pack >> 34);
    const int ks = (int)((pack >> 8) & 0x3fu);
    const size_t rows = (size_t)(32 / ks);
    const size_t wgs = (size_t)((total_n + (int)rows - 1) / (int)rows);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    DenseGemvBatch{descs, pack, y0, y1, y2, y3, y4, y5, y6, y7});
}

extern "C" void hm_esimd_launch_gr_up_mix2(sycl::queue* q, float* mixed, const float* lo,
                                               const uint8_t* w, const float* xn, int n, int hc,
                                               uint32_t ty, int M, int xs, int ys) {
    const int kgs = (n + 63) / 64;
    const int per = (kgs + 1) / 2;
    const size_t grid = (size_t)8 * (size_t)per * (size_t)M;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(grid * 32), sycl::range<1>(32)),
                    GrUpMixR<2>{mixed, lo, w, xn, n, hc, ty, M, xs, ys});
}

extern "C" void hm_esimd_launch_gr_up_mix4(sycl::queue* q, float* mixed, const float* lo,
                                               const uint8_t* w, const float* xn, int n, int hc,
                                               uint32_t ty, int M, int xs, int ys) {
    const int kgs = (n + 63) / 64;
    const int per = (kgs + 3) / 4;
    const size_t grid = (size_t)8 * (size_t)per * (size_t)M;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(grid * 32), sycl::range<1>(32)),
                    GrUpMixR<4>{mixed, lo, w, xn, n, hc, ty, M, xs, ys});
}

extern "C" void hm_esimd_launch_gr_up_mix(sycl::queue* q, float* mixed, const float* lo,
                                          const uint8_t* w, const float* xn, int n, int hc,
                                          uint32_t ty, int M, int x_stride, int y_stride) {
    const size_t wgs = (size_t)(8 * ((n + 63) / 64));
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * (size_t)M * 32),
                                      sycl::range<1>(32)),
                    DenseGrUpMix{mixed, lo, w, xn, n, hc, ty, M, x_stride, y_stride});
}

#define HM_DEFINE_BATCH_T(NAME, KIND)                                                       \
    extern "C" void hm_esimd_launch_batch_##NAME(sycl::queue* q, const BatchDescDev* descs, \
                                                 uint64_t pack, float* y0, float* y1,       \
                                                 float* y2, float* y3, float* y4, float* y5, \
                                                 float* y6, float* y7) {                    \
        const int total_n = (int)(pack >> 34);                                              \
        const int ks = (int)((pack >> 8) & 0x3fu);                                          \
        const size_t rows = (size_t)(32 / ks);                                              \
        const size_t wgs = (size_t)((total_n + (int)rows - 1) / (int)rows);                 \
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32),                         \
                                          sycl::range<1>(32)),                              \
                        DenseGemvBatchT<KIND>{descs, pack, y0, y1, y2, y3, y4, y5, y6, y7}); \
    }

HM_DEFINE_BATCH_T(q8, 0)
HM_DEFINE_BATCH_T(q5k, 1)
HM_DEFINE_BATCH_T(q6k, 2)
HM_DEFINE_BATCH_T(bf16, 3)

#define HM_DEFINE_BATCH2R(NAME, KIND)                                                      \
    extern "C" void hm_esimd_launch_batch2r_##NAME(                                        \
        sycl::queue* q, const BatchDescDev* descs, uint64_t pack, float* y0, float* y1,    \
        float* y2, float* y3, float* y4, float* y5, float* y6, float* y7) {                \
        const uint32_t ndesc = (uint32_t)(pack & 0xffu);                                   \
        int pairs = 0;                                                                     \
        for (uint32_t i = 0; i < ndesc; ++i) pairs += ((int)descs[i].n + 1) >> 1;          \
        const size_t wgs = (size_t)((pairs + 31) / 32);                                    \
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32),                        \
                                          sycl::range<1>(32)),                             \
                        DenseGemvBatch2R<KIND>{descs, pack, y0, y1, y2, y3, y4, y5, y6,    \
                                               y7});                                      \
    }

HM_DEFINE_BATCH2R(q8, 0)
HM_DEFINE_BATCH2R(q5k, 1)

extern "C" void hm_esimd_launch_moe_gu_act(sycl::queue* q, float* acts, const float* x,
                                           const uint64_t* bases, int n, int ff, int h,
                                           int up_off, int row_bytes) {
    (void)bases;
    const size_t wgs = (size_t)((h * ff + 31) / 32);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    MoeGuActIq4{acts, x, 0, 0, 0, 0, 0, 0, 0, 0, n, ff, h, up_off, row_bytes,
                                0, 0, 0, 0, 0});
}

extern "C" void hm_esimd_launch_moe_down(sycl::queue* q, float* y, const float* x,
                                         const uint64_t* bases, const uint8_t* shared_w,
                                         int down_off, int shared_row_bytes, int ff, int n,
                                         int h, int row_bytes_down) {
    (void)bases;
    const size_t wgs = (size_t)(((h + 1) * n + 31) / 32);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    MoeDownQ4K{y, x, 0, 0, 0, 0, 0, 0, 0, 0, shared_w, down_off, shared_row_bytes,
                               ff, n, h, row_bytes_down});
}


extern "C" void hm_esimd_launch_moe_gu_act_mt(sycl::queue* q, float* acts, const float* x,
                                              const uint64_t* bases, const uint32_t* hs, int n,
                                              int ff, int up_off, int row_bytes, float* gu,
                                              const float* gil, float* g_gate, int sg_off,
                                              int wg_per_tok, int stride, int m) {
    const size_t wgs = (size_t)m * (size_t)wg_per_tok;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    MoeGuActIq4Mt{acts, x, bases, hs, n, ff, up_off, row_bytes, gu, gil, g_gate,
                                  sg_off, wg_per_tok, stride, m});
}

extern "C" void hm_esimd_launch_moe_down_mt(sycl::queue* q, float* y, const float* x,
                                            const uint64_t* bases, const uint32_t* hs,
                                            const uint8_t* shared_w, int down_off,
                                            int shared_row_bytes, int ff, int n,
                                            int row_bytes_down, int wg_per_tok, int stride,
                                            int m) {
    const size_t wgs = (size_t)m * (size_t)wg_per_tok;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    MoeDownQ4KMt{y, x, bases, hs, shared_w, down_off, shared_row_bytes, ff, n,
                                 row_bytes_down, wg_per_tok, stride, m});
}


extern "C" void hm_esimd_launch_gemv_mt4(sycl::queue* q, const float* x, float* y0, float* y1,
                                         float* y2, float* y3, const uint8_t* w0,
                                         const uint8_t* w1, const uint8_t* w2,
                                         const uint8_t* w3, int n0, int n1, int n2, int n3,
                                         int k0, int k1, int k2, int k3, int ks0, int ks1,
                                         int ks2, int ks3, int M, int x_stride, int y_stride) {
    const int rg = (n0 + (32 / ks0) - 1) / (32 / ks0) + (n1 + (32 / ks1) - 1) / (32 / ks1) +
                   (n2 + (32 / ks2) - 1) / (32 / ks2) + (n3 + (32 / ks3) - 1) / (32 / ks3);
    const size_t wgs = (size_t)rg * (size_t)((M + 3) / 4);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    DenseGemvMt4{x, y0, y1, y2, y3, w0, w1, w2, w3, n0, n1, n2, n3, k0, k1, k2, k3,
                                 ks0, ks1, ks2, ks3, M, x_stride, y_stride});
}

extern "C" void hm_esimd_launch_gemv_mt2(sycl::queue* q, const float* x, float* y0, float* y1,
                                         const uint8_t* w0, const uint8_t* w1, int n0, int n1,
                                         int k0, int k1, int ks0, int ks1, uint32_t flags0,
                                         float aux0, uint32_t flags1, float aux1, int M,
                                         int x_stride, int y_stride) {
    const int rg = (n0 + (32 / ks0) - 1) / (32 / ks0) + (n1 + (32 / ks1) - 1) / (32 / ks1);
    const size_t wgs = (size_t)rg * (size_t)((M + 3) / 4);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    DenseGemvMt2{x, y0, y1, w0, w1, n0, n1, k0, k1, ks0, ks1, flags0, aux0, flags1,
                                 aux1, M, x_stride, y_stride});
}


// ---------------------------------------------------------------- grid barrier diagnostics
template <esimd::fence_flush_op Op = esimd::fence_flush_op::evict>
static inline void hm_grid_fence() {
    esimd::fence<esimd::memory_kind::global, Op, esimd::fence_scope::gpu>();
}

// Software device-wide barrier over a persistent grid (all work-groups must be
// co-resident). `target` is the cumulative arrival count to reach on `bar`.
// Returns false on spin timeout (probe only; production kernels use a safe grid).
static inline bool hm_grid_bar_wait(uint32_t* bar, uint32_t target, uint32_t max_spins) {
    esimd::simd<uint32_t, 1> one(1u);
    esimd::simd_mask<1> m = 1;
    (void)esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(bar, 0u, one, m);
    for (uint32_t s = 0; s < max_spins; ++s) {
        auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar, 0u, m);
        if (r[0] >= target) return true;
    }
    return false;
}


struct GridAtomicProbe {
    uint32_t* out;   // [grid*4 + 8]
    uint32_t* bar;   // [8]
    uint32_t mode;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        if (lid != 0) return;
        esimd::simd_mask<1> m = 1;
        if (mode == 0u) {
            esimd::simd<uint32_t, 1> one(1u);
            auto old = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(bar, 0u, one, m);
            out[gid * 4] = old[0];
            out[gid * 4 + 1] = gid;
        } else if (mode == 1u) {
            auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar, 0u, m);
            out[gid * 4] = r[0];
        } else if (mode == 2u) {
            uint32_t v = 0;
            for (uint32_t s = 0; s < 1000u; ++s) {
                auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar, 4u, m);
                v = r[0];
                if (v >= 12345u) break;
            }
            out[gid * 4] = v;
        }
    }
};

static inline void hm_grid_fence_sel(uint32_t mode) {
    if (mode == 1u) {
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::evict,
                     esimd::fence_scope::gpu>();
    } else if (mode == 2u) {
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none,
                     esimd::fence_scope::gpu>();
    } else if (mode == 3u) {
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::invalidate,
                     esimd::fence_scope::gpu>();
    } else if (mode == 4u) {
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::clean,
                     esimd::fence_scope::gpu>();
    }
}

struct GridSyncTest {
    uint32_t* out;
    uint32_t* bar;
    uint32_t base;
    uint32_t grid;
    uint32_t iters;
    uint32_t max_spins;
    uint32_t opts;   // bits0-7 poll backoff loops
    uint32_t pre_mode;   // 0 off, 1 evict, 2 none, 3 invalidate, 4 clean
    uint32_t post_mode;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int gtid = gid * 32 + lid;
        const uint32_t delay = opts & 0xffu;
        out[gtid] = base + 7u + (uint32_t)gid;
        uint32_t ok = 1u;
        uint32_t target = base + grid;
        uint32_t acc = 1u;
        for (uint32_t b = 0; b < iters; ++b) {
            hm_grid_fence_sel(pre_mode);
            if (lid == 0) {
                esimd::simd<uint32_t, 1> one(1u);
                esimd::simd_mask<1> m = 1;
                (void)esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(bar, 0u, one, m);
                bool done = false;
                for (uint32_t s = 0; s < max_spins; ++s) {
                    auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar, 0u, m);
                    if (r[0] >= target) {
                        done = true;
                        break;
                    }
                    for (uint32_t d = 0; d < delay; ++d) {
                        acc = acc * 1664525u + 1013904223u;
                    }
                }
                if (!done) ok = 2u;
            }
            __esimd_barrier();
            hm_grid_fence_sel(post_mode);
            target += grid;
        }
        if (iters > 0) {
            const int ngid = (gid + 1) % (int)grid;
            const int nlid = (lid + 1) & 31;
            const uint32_t nv = out[ngid * 32 + nlid];
            if (nv != base + 7u + (uint32_t)ngid) ok = 3u;
        }
        if (lid == 0) {
            out[grid * 32 + gid] = ok;
            out[grid * 32 + grid] = acc;
        }
    }
};

// Hierarchical barrier probe: per-group counters (8 WGs/group) -> one global
// counter -> release word. bar layout: [0..64) group counters (stride 16 u32),
// [64] global arrival, [80] release.
struct GridFastTest {
    uint32_t* out;
    uint32_t* bar;
    uint32_t base;
    uint32_t grid;
    uint32_t iters;
    uint32_t max_spins;
    uint32_t pre_mode;
    uint32_t post_mode;
    uint32_t mode;  // 0 tree-release, 1 add-only (no wait)
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<64>();
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int gtid = gid * 32 + lid;
        out[gtid] = base + 7u + (uint32_t)gid;
        uint32_t ok = 1u;
        uint32_t target = base + grid;
        const uint32_t ng = grid / 8u;
        // bar layout (u32): [0..128) group counters stride 16; [128] global;
        // [256..) release flags stride 4.
        uint32_t* global = bar + 128;
        uint32_t* rel = bar + 256;
        for (uint32_t b = 0; b < iters; ++b) {
            if (mode == 2u) {
                __esimd_barrier();
                hm_grid_fence_sel(post_mode);
                target += grid;
                continue;
            }
            if (mode == 3u) {
                if (lid == 0) {
                    esimd::simd<uint32_t, 1> one(1u);
                    esimd::simd_mask<1> m = 1;
                    (void)esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(bar + gid * 16u, 0u, one, m);
                }
                __esimd_barrier();
                hm_grid_fence_sel(post_mode);
                target += grid;
                continue;
            }
            hm_grid_fence_sel(pre_mode);
            if (lid == 0) {
                esimd::simd<uint32_t, 1> one(1u);
                esimd::simd_mask<1> m = 1;
                const uint32_t g = (uint32_t)gid >> 3;
                uint32_t* gc = bar + g * 16u;
                auto old = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(gc, 0u, one, m);
                uint32_t is_last = 0u;
                if (((old[0] + 1u) & 7u) == 0u) {
                    auto og = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(global, 0u, one, m);
                    if (((og[0] + 1u) % ng) == 0u) is_last = 1u;
                }
                esimd::slm_scalar_store<uint32_t>((uint32_t)0, is_last);
            }
            __esimd_barrier();
            const uint32_t is_last = esimd::slm_scalar_load<uint32_t>((uint32_t)0);
            if (is_last != 0u && mode == 0u) {
                if ((uint32_t)lid < grid) {
                    rel[lid * 4u] = target;
                }
            }
            if (mode == 0u && lid == 0) {
                bool done = false;
                esimd::simd_mask<1> m = 1;
                for (uint32_t s = 0; s < max_spins; ++s) {
                    auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(rel + gid * 4u, 0u, m);
                    if (r[0] >= target) { done = true; break; }
                }
                if (!done) ok = 2u;
            }
            __esimd_barrier();
            hm_grid_fence_sel(post_mode);
            target += grid;
        }
        if (iters > 0) {
            const int ngid = (gid + 1) % (int)grid;
            const int nlid = (lid + 1) & 31;
            const uint32_t nv = out[ngid * 32 + nlid];
            if (nv != base + 7u + (uint32_t)ngid) ok = 3u;
        }
        if (lid == 0) out[grid * 32 + gid] = ok;
    }
};

struct GridTreeTest {
    uint32_t* out;
    uint32_t* bar;
    uint32_t base;
    uint32_t grid;
    uint32_t iters;
    uint32_t max_spins;
    uint32_t pre_mode;
    uint32_t post_mode;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int gtid = gid * 32 + lid;
        out[gtid] = base + 7u + (uint32_t)gid;
        uint32_t ok = 1u;
        uint32_t target = base + grid;
        const uint32_t ng = grid / 8u;
        for (uint32_t b = 0; b < iters; ++b) {
            hm_grid_fence_sel(pre_mode);
            if (lid == 0) {
                esimd::simd<uint32_t, 1> one(1u);
                esimd::simd_mask<1> m = 1;
                const uint32_t g = (uint32_t)gid >> 3;
                uint32_t* gc = bar + g * 16u;
                auto old = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(gc, 0u, one, m);
                if (((old[0] + 1u) & 7u) == 0u) {
                    auto og = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(bar + 64, 0u, one, m);
                    if (((og[0] + 1u) % ng) == 0u) {
                        esimd::simd<uint32_t, 1> tv(target);
                        (void)esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(bar + 80, 0u, tv, m);
                    }
                }
                bool done = false;
                for (uint32_t s = 0; s < max_spins; ++s) {
                    auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar + 80, 0u, m);
                    if (r[0] >= target) {
                        done = true;
                        break;
                    }
                }
                if (!done) ok = 2u;
            }
            esimd::barrier();
            hm_grid_fence_sel(post_mode);
            target += grid;
        }
        if (iters > 0) {
            const int ngid = (gid + 1) % (int)grid;
            const int nlid = (lid + 1) & 31;
            const uint32_t nv = out[ngid * 32 + nlid];
            if (nv != base + 7u + (uint32_t)ngid) ok = 3u;
        }
        if (lid == 0) out[grid * 32 + gid] = ok;
    }
};

extern "C" void hm_esimd_launch_grid_sync_test(sycl::queue* q, uint32_t* out, uint32_t* bar,
                                               uint32_t base, uint32_t grid, uint32_t iters,
                                               uint32_t max_spins, uint32_t opts,
                                               uint32_t pre_mode, uint32_t post_mode) {
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)grid * 32), sycl::range<1>(32)),
                    GridSyncTest{out, bar, base, grid, iters, max_spins, opts, pre_mode,
                                 post_mode});
}

extern "C" void hm_esimd_launch_grid_tree_test(sycl::queue* q, uint32_t* out, uint32_t* bar,
                                               uint32_t base, uint32_t grid, uint32_t iters,
                                               uint32_t max_spins, uint32_t pre_mode,
                                               uint32_t post_mode) {
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)grid * 32), sycl::range<1>(32)),
                    GridTreeTest{out, bar, base, grid, iters, max_spins, pre_mode, post_mode});
}


extern "C" void hm_esimd_launch_grid_atomic_probe(sycl::queue* q, uint32_t* out, uint32_t* bar,
                                                  uint32_t mode, uint32_t grid) {
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)grid * 32), sycl::range<1>(32)),
                    GridAtomicProbe{out, bar, mode});
}


// ---------------------------------------------------------------- fused MoE mega-kernel
// One persistent launch per MoE layer: routed/shared gate+up+act (phase 0),
// routed/shared down (phase 1) and combine (phase 2), separated by software
// grid barriers over the co-resident persistent grid. Arithmetic per element
// matches the separate esimd_moe_gu_act / esimd_moe_down /
// hm_moe_combine_v2_args kernels exactly.
static inline bool hm_mega_wait(uint32_t* ctr, uint32_t target, uint32_t max_spins) {
    esimd::simd<uint32_t, 1> one(1u);
    esimd::simd_mask<1> m = 1;
    (void)esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(ctr, 0u, one, m);
    for (uint32_t s = 0; s < max_spins; ++s) {
        auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(ctr, 0u, m);
        if (r[0] >= target) return true;
    }
    return false;
}

struct MoeMega {
    float* acts;
    const float* x;
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    int n, ff, h, up_off, row_bytes;
    float* gu;
    const float* gil;
    float* g_gate;
    int sg_off, shared_act_off;
    float* downs;
    const uint8_t* shared_w;
    int down_off, shared_row_bytes, row_bytes_down;
    float* y;
    const float* cpu_partial;
    int use_cpu;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    uint32_t* bar;
    uint32_t gen, grid, max_spins;
    uint32_t* flag;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024 + 128>();
        const int gid = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int tid = gid * 32 + lid;
        const uint32_t stride = grid * 32u;
        const uint32_t target = gen * grid;
        uint32_t ok = 1u;

        lut_init(lid);
        esimd::barrier();

        // Shared-expert gate scalar: sigmoid(dot(mixed, gil)) (WG 0, same
        // reduction order as the tail work-group of esimd_moe_gu_act).
        if (gid == 0) {
            float acc = 0.0f;
            for (int i = lid; i < n; i += 32) acc += x[i] * gil[i];
            esimd::slm_scalar_store<float>((uint32_t)(1024 + lid * 4), acc);
            esimd::barrier();
            if (lid == 0) {
                float tot = 0.0f;
                for (int t = 0; t < 32; ++t) tot += esimd::slm_scalar_load<float>((uint32_t)(1024 + t * 4));
                g_gate[0] = 1.0f / (1.0f + esimd::exp(-tot));
            }
        }

        // Phase 0: routed gate/up + SiLU*up (2 rows per work item), shared act.
        {
            const int half = (h * ff) >> 1;
            for (int t = tid; t < half + ff; t += (int)stride) {
                if (t < half) {
                    const int grow = t * 2;
                    const int e = grow / ff;
                    const int rr = grow - e * ff;
                    uint64_t base = b0;
                    switch (e) {
                        case 1: base = b1; break;
                        case 2: base = b2; break;
                        case 3: base = b3; break;
                        case 4: base = b4; break;
                        case 5: base = b5; break;
                        case 6: base = b6; break;
                        case 7: base = b7; break;
                        default: break;
                    }
                    const uint8_t* wg0 = (const uint8_t*)(base + (uint64_t)rr * (uint64_t)row_bytes);
                    const uint8_t* wg1 = wg0 + row_bytes;
                    const uint8_t* wu0 = wg0 + up_off;
                    const uint8_t* wu1 = wg1 + up_off;
                    esimd::simd<float, 32> ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                    const int nb = n >> 8;
                    for (int bi = 0; bi < nb; ++bi) {
                        const size_t bo = (size_t)bi * 136u;
                        esimd::simd<uint8_t, 8> Hg0 = esimd::block_load<uint8_t, 8>(wg0 + bo, kW8);
                        esimd::simd<uint8_t, 8> Hu0 = esimd::block_load<uint8_t, 8>(wu0 + bo, kW8);
                        esimd::simd<uint8_t, 8> Hg1 = esimd::block_load<uint8_t, 8>(wg1 + bo, kW8);
                        esimd::simd<uint8_t, 8> Hu1 = esimd::block_load<uint8_t, 8>(wu1 + bo, kW8);
                        const float dg0 = h2f(get_u16<0>(Hg0));
                        const float du0 = h2f(get_u16<0>(Hu0));
                        const float dg1 = h2f(get_u16<0>(Hg1));
                        const float du1 = h2f(get_u16<0>(Hu1));
                        const uint32_t shg0 = get_u16<2>(Hg0), shu0 = get_u16<2>(Hu0);
                        const uint32_t shg1 = get_u16<2>(Hg1), shu1 = get_u16<2>(Hu1);
                        esimd::simd<uint8_t, 128> qsg0 = esimd::block_load<uint8_t, 128>(wg0 + bo + 8, kW8);
                        esimd::simd<uint8_t, 128> qsu0 = esimd::block_load<uint8_t, 128>(wu0 + bo + 8, kW8);
                        esimd::simd<uint8_t, 128> qsg1 = esimd::block_load<uint8_t, 128>(wg1 + bo + 8, kW8);
                        esimd::simd<uint8_t, 128> qsu1 = esimd::block_load<uint8_t, 128>(wu1 + bo + 8, kW8);
                        const float* xb = x + (size_t)bi * 256u;
                        iq4_sub2x2<0>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<1>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<2>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<3>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<4>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<5>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<6>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                        iq4_sub2x2<7>(qsg0, qsu0, qsg1, qsu1, Hg0, Hu0, Hg1, Hu1, dg0, shg0, du0, shu0, dg1, shg1, du1, shu1, xb, ag0, au0, ag1, au1);
                    }
                    acts[grow] = round_bf16_f32(silu_f(reduce32(ag0)) * reduce32(au0));
                    acts[grow + 1] = round_bf16_f32(silu_f(reduce32(ag1)) * reduce32(au1));
                } else {
                    const int j = t - half;
                    const float g = gu[sg_off + j];
                    const float u = gu[sg_off + ff + j];
                    acts[shared_act_off + j] = round_bf16_f32(silu_f(g) * u);
                }
            }
        }

        hm_grid_fence_sel(1);
        if (lid == 0) {
            if (!hm_mega_wait(bar, target, max_spins)) ok = 0u;
        }
        __esimd_barrier();
        hm_grid_fence_sel(2);

        // Phase 1: routed (Q4_K, 4 rows/item) + shared (Q8_0) down.
        {
            const int routed = h * n;
            const int total = routed + n;
            const int items = total >> 2;
            for (int item = tid; item < items; item += (int)stride) {
                const int row0 = item * 4;
                if (row0 < routed) {
                    const int e = row0 / n;
                    const int rr = row0 - e * n;
                    uint64_t bex = b0;
                    switch (e) {
                        case 1: bex = b1; break;
                        case 2: bex = b2; break;
                        case 3: bex = b3; break;
                        case 4: bex = b4; break;
                        case 5: bex = b5; break;
                        case 6: bex = b6; break;
                        case 7: bex = b7; break;
                        default: break;
                    }
                    const uint8_t* base = (const uint8_t*)(bex + (uint64_t)down_off);
                    const size_t rs = (size_t)rr * (size_t)row_bytes_down;
                    const uint8_t* w0 = base + rs;
                    const uint8_t* w1 = w0 + row_bytes_down;
                    const uint8_t* w2 = w1 + row_bytes_down;
                    const uint8_t* w3 = w2 + row_bytes_down;
                    const float* xb = acts + (size_t)e * (size_t)ff;
                    esimd::simd<float, 32> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    const int nb = ff >> 8;
                    for (int bi = 0; bi < nb; ++bi) {
                        const size_t bo = (size_t)bi * 144u;
                        q4k_block4(w0 + bo, w1 + bo, w2 + bo, w3 + bo, xb + (size_t)bi * 256u,
                                   a0, a1, a2, a3);
                    }
                    downs[row0] = reduce32(a0);
                    downs[row0 + 1] = reduce32(a1);
                    downs[row0 + 2] = reduce32(a2);
                    downs[row0 + 3] = reduce32(a3);
                } else {
                    const int s0 = row0 - routed;
                    const float* xb = acts + (size_t)h * (size_t)ff;
                    const int ng = ff >> 8;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* wrow = shared_w + (size_t)(s0 + r) * (size_t)shared_row_bytes;
                        esimd::simd<float, 32> acc = 0.0f;
                        q8_groups<1>(wrow, xb, 0, ng, 1, &acc);
                        downs[row0 + r] = reduce32(acc);
                    }
                }
            }
        }

        hm_grid_fence_sel(1);
        if (lid == 0) {
            if (!hm_mega_wait(bar + 16, target, max_spins)) ok = 0u;
        }
        __esimd_barrier();
        hm_grid_fence_sel(2);

        // Phase 2: if CPU contributed a partial, wait until the host has
        // written it into pinned host memory and raised the host-pinned flag.
        // Only WG 0 polls the (slow PCIe) host flag; it then releases the
        // other work-groups through a device release word polled in L2.
        if (use_cpu) {
            if (lid == 0) {
                esimd::simd_mask<1> m = 1;
                uint32_t acc = 7u;
                if (gid == 0) {
                    const uint32_t cap = max_spins < 2000000u ? max_spins : 2000000u;
                    bool done = false;
                    static constexpr auto kUnc = esimd::properties{
                        esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                        esimd::cache_hint_L2<esimd::cache_hint::uncached>};
                    esimd::simd<uint32_t, 1> zero_off(0u);
                    for (uint32_t s = 0; s < cap; ++s) {
                        auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(
                            flag, zero_off, m, kUnc);
                        if (r[0] >= gen) {
                            done = true;
                            break;
                        }
                        for (int d = 0; d < 256; ++d) acc = acc * 1664525u + 1013904223u;
                    }
                    if (!done) ok = 0u;
                    esimd::simd<uint32_t, 1> tv(gen);
                    (void)esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(bar + 36, 0u, tv, m);
                    bar[40] = acc;
                } else {
                    bool done = false;
                    for (uint32_t s = 0; s < max_spins; ++s) {
                        auto r = esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(bar + 36, 0u, m);
                        if (r[0] >= gen) {
                            done = true;
                            break;
                        }
                    }
                    if (!done) ok = 0u;
                }
            }
            __esimd_barrier();
            hm_grid_fence_sel(3);
        }
        // Phase 2: combine (same order as hm_moe_combine_v2_args).
        {
            for (int j = tid; j < n; j += (int)stride) {
                float v = downs[(size_t)h * n + j] * g_gate[0];
                if (h > 0) v += w0 * downs[j];
                if (h > 1) v += w1 * downs[(size_t)n + j];
                if (h > 2) v += w2 * downs[(size_t)2 * n + j];
                if (h > 3) v += w3 * downs[(size_t)3 * n + j];
                if (h > 4) v += w4 * downs[(size_t)4 * n + j];
                if (h > 5) v += w5 * downs[(size_t)5 * n + j];
                if (h > 6) v += w6 * downs[(size_t)6 * n + j];
                if (h > 7) v += w7 * downs[(size_t)7 * n + j];
                if (use_cpu) v += cpu_partial[j];
                y[j] = round_bf16_f32(v);
            }
        }
        if (lid == 0 && ok == 0u) bar[32] = 1u;
    }
};

extern "C" void hm_esimd_launch_moe_mega(
    sycl::queue* q, float* acts, const float* x, uint64_t b0, uint64_t b1, uint64_t b2,
    uint64_t b3, uint64_t b4, uint64_t b5, uint64_t b6, uint64_t b7, int n, int ff, int h,
    int up_off, int row_bytes, float* gu, const float* gil, float* g_gate, int sg_off,
    int shared_act_off, float* downs, const uint8_t* shared_w, int down_off,
    int shared_row_bytes, int row_bytes_down, float* y, const float* cpu_partial, int use_cpu,
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
    uint32_t* bar, uint32_t gen, uint32_t grid, uint32_t max_spins, uint32_t* flag) {
    if (grid == 0u || grid > 36u) grid = 32u;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)grid * 32), sycl::range<1>(32)),
                    MoeMega{acts, x, b0, b1, b2, b3, b4, b5, b6, b7, n, ff, h, up_off,
                            row_bytes, gu, gil, g_gate, sg_off, shared_act_off, downs, shared_w,
                            down_off, shared_row_bytes, row_bytes_down, y, cpu_partial, use_cpu,
                            w0, w1, w2, w3, w4, w5, w6, w7, bar, gen, grid, max_spins, flag});
}

extern "C" void hm_esimd_launch_grid_fast_test(sycl::queue* q, uint32_t* out, uint32_t* bar,
                                              uint32_t base, uint32_t grid, uint32_t iters,
                                              uint32_t max_spins, uint32_t pre_mode,
                                              uint32_t post_mode, uint32_t mode) {
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)grid * 32), sycl::range<1>(32)),
                    GridFastTest{out, bar, base, grid, iters, max_spins, pre_mode, post_mode, mode});
}

}  // namespace hmesimd
