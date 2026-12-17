// SYCL/ESIMD XMX (DPAS) dense GEMM kernels for HaoMana.
//
// Compiled by kernels/build_xmx.bat with icx-cl -fsycl targeting bmg_g21 (Arc
// B570/B580); the device ELF is extracted into prebuilt/haomana_xmx_bmg.bin and
// loaded by haomana-kernels-l0 as a second Level Zero module.
//
// Layout follows Aurex's Battlemage Xe2 probe: xmx::dpas<8,8> takes
//   A = 8 rows x 16 k bf16 row-major
//   B = 16 k x 16 cols bf16 VNNI (k pairs adjacent)
//   C = 8 rows x 16 cols float row-major
// Weight matrices are transposed [N][K] and dequantised to bf16 on the fly.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/math.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cstdint>

namespace hmxmx {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kRows = 8;
constexpr int kCols = 16;
constexpr int kKStep = 16;
constexpr int kWg = 8;
// One 8-row DPAS tile per work-item. For the prefill batch (<=16 tokens) the
// doubled work-item count and lower register pressure (better occupancy) win
// over reusing each weight tile across 16 rows: measured 2x faster than
// kRowTiles=2 even though the weight tile is read twice for M=16.
constexpr int kRowTiles = 1;
constexpr int kAElems = kRows * kKStep;   // 128
constexpr int kBElems = kKStep * kCols;   // 256
constexpr int kCElems = kRows * kCols;    // 128

static inline float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x3ffu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign << 31;
        } else {
            // Subnormal fp16: value = mant * 2^-24. Normalize until the
            // implicit bit (0x400) is set, decrementing the exponent.
            uint32_t e = 113u;  // 127 - 14
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3ffu;
            f = (sign << 31) | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    for (int i = 0; i < 4; i++) reinterpret_cast<uint8_t*>(&out)[i] = (uint8_t)(f >> (8 * i));
    return out;
}

static inline uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// Q8_0 XMX-packed weight layout:
//   quants: ceil(N/16) * (K/16) tiles of 16 k x 16 cols int8, already in the
//           DPAS B VNNI order (index (k/2)*32 + col*2 + (k%2)), 256 bytes each;
//           tile for (col_tile nt, k step kt) is at (nt*(K/16) + kt) * 256.
//   scales: ceil(N/16) * (K/32) tiles of 16 fp16 column scales (32 bytes), at
//           quants_base + npad*K + (nt*(K/32) + kt/2) * 32.
// Each work-item walks its column tile's quants sequentially with 256-byte
// vector loads; the integer quants fit exactly in bf16, so DPAS runs on the
// unscaled quants and the fp16 scale is applied to the 8x16 accumulator after
// each 16-k step (all 16 k values lie inside one 32-element Q8_0 block).

static inline void q5k_scale_min(int j, const uint8_t* sc, uint32_t* sv, uint32_t* mv) {
    if (j < 4) {
        *sv = (uint32_t)(sc[j] & 63u);
        *mv = (uint32_t)(sc[j + 4] & 63u);
    } else {
        *sv = (uint32_t)(sc[j + 4] & 15u) | ((uint32_t)(sc[j - 4] >> 6) << 4);
        *mv = (uint32_t)(sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4);
    }
}

// Q5_K weight row segment: 16 elements starting at k0 (K multiple of 256).
static inline esimd::simd<bf16, kKStep> load_q5k_16(const uint8_t* wrow, int k0) {
    int blk_i = k0 >> 8;
    int e = k0 & 255;
    int u = e >> 6;
    int s = e & 63;
    const uint8_t* blk = wrow + (size_t)blk_i * 176;
    float d = h2f(rd16(blk));
    float dmin = h2f(rd16(blk + 2));
    const uint8_t* sc = blk + 4;
    bool high = s >= 32;
    uint32_t sv, mv;
    q5k_scale_min(2 * u + (high ? 1 : 0), sc, &sv, &mv);
    float dl = d * (float)sv;
    float ml = dmin * (float)mv;
    const uint8_t* qs = blk + 48 + 32 * u + ((s & 16) ? 16 : 0);
    const uint8_t* qh = blk + 16 + ((s & 16) ? 16 : 0);
    int bit = 2 * u + (high ? 1 : 0);
    esimd::simd<uint8_t, kKStep> qb = esimd::block_load<uint8_t, kKStep>(qs);
    esimd::simd<uint8_t, kKStep> hb = esimd::block_load<uint8_t, kKStep>(qh);
    esimd::simd<uint8_t, kKStep> low = high ? (qb >> 4) : (qb & (uint8_t)15);
    esimd::simd<uint8_t, kKStep> hbit = (hb >> (uint8_t)bit) & (uint8_t)1;
    esimd::simd<uint8_t, kKStep> qv = low | (hbit << 4);
    esimd::simd<float, kKStep> out = esimd::convert<float>(qv) * dl - ml;
    return esimd::convert<bf16>(out);
}

// Shared dpas tile loop: X is [M][x_stride] float (already bf16-representable),
// Y is [M][y_stride] float.
template <int RT, typename LoadRow>
SYCL_ESIMD_FUNCTION inline void run_gemm(
    const float* X, const uint8_t* W, float* Y,
    int M, int N, int K, int x_stride, int y_stride, uint32_t flags, float aux,
    LoadRow load_row, sycl::nd_item<1> it) {
    // One work-item owns an (8*RT)-row x 16-col output tile. Launching one
    // work-item per work-group (local size 1) spreads the tiles across all Xe
    // cores instead of packing 8 tiles into one core, and lets the scheduler
    // overlap several tiles' memory latency on each core. RT=4 reuses each
    // decoded weight tile across 32 rows (M=64 chunks read weights twice
    // instead of eight times).
    int grid_x = (N + kCols - 1) / kCols;
    int gid = (int)it.get_group(0);
    int row_block = (gid / grid_x) * (kRows * RT);
    int n0 = (gid % grid_x) * kCols;
    if (row_block >= M || n0 >= N) return;

    esimd::simd<float, kCElems> acc[RT];
#pragma unroll
    for (int q = 0; q < RT; q++) acc[q] = 0.0f;

    int kfull = K / kKStep;
    for (int kt = 0; kt < kfull; kt++) {
        int k0 = kt * kKStep;
        esimd::simd<bf16, kBElems> b(0.0f);
#pragma unroll
        for (int c = 0; c < kCols; c++) {
            if (n0 + c < N) {
                esimd::simd<bf16, kKStep> w = load_row.row(W, n0 + c, k0);
#pragma unroll
                for (int p = 0; p < 8; p++) {
                    b[p * (kCols * 2) + c * 2] = w[2 * p];
                    b[p * (kCols * 2) + c * 2 + 1] = w[2 * p + 1];
                }
            }
        }
#pragma unroll
        for (int q = 0; q < RT; q++) {
            int m0 = row_block + q * kRows;
            if (m0 >= M) break;
            esimd::simd<bf16, kAElems> a(0.0f);
#pragma unroll
            for (int r = 0; r < kRows; r++) {
                if (m0 + r < M) {
                    esimd::simd<float, kKStep> xf =
                        esimd::block_load<float, kKStep>(X + (size_t)(m0 + r) * (size_t)x_stride + k0);
                    a.template select<kKStep, 1>(r * kKStep) = esimd::convert<bf16>(xf);
                }
            }
            acc[q] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[q], b, a);
        }
    }

#pragma unroll
    for (int q = 0; q < RT; q++) {
        int m0 = row_block + q * kRows;
        if (m0 >= M) break;
#pragma unroll
        for (int r = 0; r < kRows; r++) {
            if (m0 + r >= M) break;
            esimd::simd<float, kCols> row = acc[q].template select<kCols, 1>(r * kCols);
            if (flags & 2u) {
                row = row * aux;
                row = row / (1.0f + esimd::exp(-row));
            }
            if (flags & 3u) {
                row = esimd::convert<float>(esimd::convert<bf16>(row));
            }
            float* dst = Y + (size_t)(m0 + r) * (size_t)y_stride + n0;
            int valid = N - n0;
            if (valid >= kCols) {
                esimd::block_store<float, kCols>(dst, row);
            } else {
                for (int c = 0; c < valid; c++) dst[c] = row[c];
            }
        }
    }
}

struct Q5KRow {
    int K;
    SYCL_ESIMD_FUNCTION esimd::simd<bf16, kKStep> row(const uint8_t* base, int n, int k0) const {
        return load_q5k_16(base + (size_t)n * (size_t)(K / 256 * 176), k0);
    }
};

template <int RT>
SYCL_ESIMD_FUNCTION inline void q8xmx_body(
    const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, uint32_t flags, float aux,
    sycl::nd_item<1> it) {
    int grid_x = (N + kCols - 1) / kCols;
    int gid = (int)it.get_group(0);
    int row_block = (gid / grid_x) * (kRows * RT);
    int n0 = (gid % grid_x) * kCols;
    if (row_block >= M || n0 >= N) return;

    int nt = n0 / kCols;
    int ntiles = (N + kCols - 1) / kCols;
    int npad = ntiles * kCols;
    int ksteps = K / kKStep;
    const int8_t* qbase = reinterpret_cast<const int8_t*>(w);
    const sycl::half* sbase =
        reinterpret_cast<const sycl::half*>(w + (size_t)npad * (size_t)K);

    esimd::simd<float, kCElems> acc[RT];
#pragma unroll
    for (int q = 0; q < RT; q++) acc[q] = 0.0f;

    for (int kt = 0; kt < ksteps; kt++) {
        int k0 = kt * kKStep;
        const int8_t* tp =
            qbase + ((size_t)nt * (size_t)ksteps + (size_t)kt) * 256;
        esimd::simd<int8_t, kBElems> qi =
            esimd::block_load<int8_t, kBElems>(tp);
        esimd::simd<bf16, kBElems> b =
            esimd::convert<bf16>(esimd::convert<float>(qi));

        const sycl::half* sp =
            sbase + ((size_t)nt * (size_t)(K / 32) + (size_t)(kt >> 1)) * kCols;
        esimd::simd<sycl::half, kCols> sh =
            esimd::block_load<sycl::half, kCols>(sp);
        esimd::simd<float, kCols> scf = esimd::convert<float>(sh);
        esimd::simd<float, kCElems> scv;
#pragma unroll
        for (int r = 0; r < kRows; r++) {
            scv.template select<kCols, 1>(r * kCols) = scf;
        }

#pragma unroll
        for (int q = 0; q < RT; q++) {
            int m0 = row_block + q * kRows;
            if (m0 >= M) break;
            esimd::simd<bf16, kAElems> a(0.0f);
#pragma unroll
            for (int r = 0; r < kRows; r++) {
                if (m0 + r < M) {
                    esimd::simd<float, kKStep> xf = esimd::block_load<float, kKStep>(
                        x + (size_t)(m0 + r) * (size_t)x_stride + k0);
                    a.template select<kKStep, 1>(r * kKStep) =
                        esimd::convert<bf16>(xf);
                }
            }
            esimd::simd<float, kCElems> z(0.0f);
            esimd::simd<float, kCElems> t =
                xmx::dpas<8, 8, float, float, bf16, bf16>(z, b, a);
            acc[q] += t * scv;
        }
    }

#pragma unroll
    for (int q = 0; q < RT; q++) {
        int m0 = row_block + q * kRows;
        if (m0 >= M) break;
#pragma unroll
        for (int r = 0; r < kRows; r++) {
            if (m0 + r >= M) break;
            esimd::simd<float, kCols> row =
                acc[q].template select<kCols, 1>(r * kCols);
            if (flags & 2u) {
                row = row * aux;
                row = row / (1.0f + esimd::exp(-row));
            }
            if (flags & 3u) {
                row = esimd::convert<float>(esimd::convert<bf16>(row));
            }
            float* dst = y + (size_t)(m0 + r) * (size_t)y_stride + n0;
            int valid = N - n0;
            if (valid >= kCols) {
                esimd::block_store<float, kCols>(dst, row);
            } else {
                for (int c = 0; c < valid; c++) dst[c] = row[c];
            }
        }
    }
}

struct HmGemmQ8Xmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q8xmx_body<1>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, it);
    }
};

struct HmGemmQ8Xmx4 {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q8xmx_body<4>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, it);
    }
};

struct HmGemmQ5KXmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        Q5KRow ld{K};
        run_gemm<1>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, ld, it);
    }
};

struct HmGemmQ5KXmx4 {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        Q5KRow ld{K};
        run_gemm<4>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, ld, it);
    }
};

// Host-side launchers only exist so the SYCL compiler emits the device kernels
// into the AOT image; the HaoMana Rust host launches them directly via L0.
extern "C" void hm_xmx_launch_q8(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * kRowTiles - 1) / (kRows * kRowTiles);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmGemmQ8Xmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

extern "C" void hm_xmx_launch_q5k(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * kRowTiles - 1) / (kRows * kRowTiles);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmGemmQ5KXmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

extern "C" void hm_xmx_launch_q8_m32(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * 4 - 1) / (kRows * 4);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmGemmQ8Xmx4{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

extern "C" void hm_xmx_launch_q5k_m32(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * 4 - 1) / (kRows * 4);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmGemmQ5KXmx4{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

}  // namespace hmxmx
