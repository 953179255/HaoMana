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
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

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
    sycl::nd_item<1> it, size_t scale_off = 0, const int* tile_ids = nullptr) {
    int grid_x = (N + kCols - 1) / kCols;
    int gid = (int)it.get_group(0);
    int row_block = (gid / grid_x) * (kRows * RT);
    int n0 = (gid % grid_x) * kCols;
    if (row_block >= M || n0 >= N) return;

    int nt = n0 / kCols;
    // Tile-map variant: column tile `nt` of the output reads source tile
    // `tile_ids[nt]` of the packed matrix (draft-head short table: only the
    // kept 16-row tiles are touched, without copying them out of the packed
    // head). nullptr = identity.
    int snt = tile_ids ? tile_ids[nt] : nt;
    int ntiles = (N + kCols - 1) / kCols;
    int npad = ntiles * kCols;
    int ksteps = K / kKStep;
    const int8_t* qbase = reinterpret_cast<const int8_t*>(w);
    const sycl::half* sbase =
        reinterpret_cast<const sycl::half*>(w + (scale_off != 0 ? scale_off : (size_t)npad * (size_t)K));

    esimd::simd<float, kCElems> acc[RT];
#pragma unroll
    for (int q = 0; q < RT; q++) acc[q] = 0.0f;

    for (int kt = 0; kt < ksteps; kt++) {
        int k0 = kt * kKStep;
        const int8_t* tp =
            qbase + ((size_t)snt * (size_t)ksteps + (size_t)kt) * 256;
        esimd::simd<int8_t, kBElems> qi =
            esimd::block_load<int8_t, kBElems>(tp);
        esimd::simd<bf16, kBElems> b =
            esimd::convert<bf16>(esimd::convert<float>(qi));

        const sycl::half* sp =
            sbase + ((size_t)snt * (size_t)(K / 32) + (size_t)(kt >> 1)) * kCols;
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

// Screen-head Q8 GEMM over the first N (<= total packed cols) output tokens:
// column tiles 0..N/16 are a contiguous prefix of the packed Q8 weights, but
// the fp16 scale table starts at scale_off (the FULL matrix's scale offset).
struct HmQ8ScreenXmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    unsigned long long scale_off;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q8xmx_body<1>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, it, (size_t)scale_off);
    }
};

// Tile-mapped Q8 GEMM: like HmQ8ScreenXmx (scales at `scale_off`, the FULL
// matrix's scale offset) but output column tile `nt` reads source tile
// `tile_ids[nt]` of the packed weights. The draft-head short table uses it to
// score only the kept 16-row tiles of the packed head (~37% of the rows) with
// no second copy in VRAM; row `nt*16 + c` of the output is original row
// `tile_ids[nt]*16 + c`.
struct HmQ8TilemapXmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    unsigned long long scale_off;
    const int* tile_ids;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q8xmx_body<1>(x, w, y, M, N, K, x_stride, y_stride, (uint32_t)flags, aux, it,
                      (size_t)scale_off, tile_ids);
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

// ---------------------------------------------------------------- SLM tiled dense GEMM
// Cooperative SLM-tiled DPAS GEMM for prefill chunks: BM=64 token rows x
// BN=256 output cols x BK=32, 32-thread work-group. A (64x32 bf16, split in
// two 16-k halves) and B (256x32 bf16, VNNI layout) are decoded straight from
// the raw GGUF weights into shared local memory, read back cooperatively by
// all 32 lanes and fed to 8x8 DPAS tiles. Each weight is decoded once per WG
// and reused for all 64 token rows (and each DPAS B tile is shared by the 4
// row bands).
// 32-byte load from a 4-byte-aligned address (2-mod-4 addresses overshoot by
// reading 64 bytes from addr-2 and shifting the window; weight buffers carry
// 64 bytes of padding on both sides).
static inline esimd::simd<uint8_t, 32> load32u(const uint8_t* p) {
    uintptr_t a = (uintptr_t)p;
    if (a & 2u) {
        esimd::simd<uint8_t, 64> raw = esimd::block_load<uint8_t, 64>((const uint8_t*)(a - 2));
        return raw.template select<32, 1>(2);
    }
    return esimd::block_load<uint8_t, 32>(p);
}

template <int TYPE>  // 0 = Q5_K, 1 = Q8_0, 2 = Q6_K (raw GGUF rows)
static inline esimd::simd<bf16, 32> slm_decode32(const uint8_t* wrow, int k0) {
    if constexpr (TYPE == 0) {
        int bi = k0 >> 8;
        int e = k0 & 255;
        int u = e >> 6;
        int high = (e >> 5) & 1;
        const uint8_t* blk = wrow + (size_t)bi * 176u;
        float d = h2f(rd16(blk));
        float dmin = h2f(rd16(blk + 2));
        const uint8_t* sc = blk + 4;
        uint32_t sv, mv;
        q5k_scale_min(2 * u + high, sc, &sv, &mv);
        float dl = d * (float)sv;
        float ml = dmin * (float)mv;
        int bit = 2 * u + high;
        esimd::simd<uint8_t, 32> qb = esimd::block_load<uint8_t, 32>(blk + 48 + 32 * u);
        esimd::simd<uint8_t, 32> hb = esimd::block_load<uint8_t, 32>(blk + 16);
        esimd::simd<uint8_t, 32> low = high ? (qb >> (uint8_t)4) : (qb & (uint8_t)15);
        esimd::simd<uint8_t, 32> hbit = (hb >> (uint8_t)bit) & (uint8_t)1;
        esimd::simd<uint8_t, 32> qv = low | (hbit << (uint8_t)4);
        esimd::simd<float, 32> f = esimd::convert<float>(qv) * dl - ml;
        return esimd::convert<bf16>(f);
    } else if constexpr (TYPE == 1) {
        const uint8_t* blk = wrow + (size_t)(k0 >> 5) * 34u;
        float d = h2f(rd16(blk));
        esimd::simd<uint8_t, 32> qu = load32u(blk + 2);
        esimd::simd<int8_t, 32> q = qu.template bit_cast_view<int8_t>().read();
        esimd::simd<float, 32> f = esimd::convert<float>(q) * d;
        return esimd::convert<bf16>(f);
    } else {
        // Q6_K: 256 values / 210 bytes: ql[128], qh[64], sc[16] i8, d f16.
        int bi = k0 >> 8;
        int e = k0 & 255;
        int half = e >> 7;
        int g = (e >> 5) & 3;
        const uint8_t* blk = wrow + (size_t)bi * 210u;
        float d = h2f(rd16(blk + 208));
        esimd::simd<uint8_t, 32> qh = load32u(blk + 128 + 32 * half);
        esimd::simd<uint8_t, 32> ql = load32u(blk + 64 * half + (g & 1) * 32);
        esimd::simd<uint8_t, 32> nib =
            (g < 2) ? (ql & (uint8_t)15) : (ql >> (uint8_t)4);
        esimd::simd<uint8_t, 32> hb = (qh >> (uint8_t)(2 * g)) & (uint8_t)3;
        esimd::simd<float, 32> qf =
            esimd::convert<float>(nib | (hb << (uint8_t)4)) - 32.0f;
        const uint8_t* scp = blk + 192 + 8 * half + 2 * g;
        float dsc0 = d * (float)(int)(int8_t)scp[0];
        float dsc1 = d * (float)(int)(int8_t)scp[1];
        esimd::simd<float, 32> scv = dsc0;
        scv[16] = dsc1;
        scv[17] = dsc1;
        scv[18] = dsc1;
        scv[19] = dsc1;
        scv[20] = dsc1;
        scv[21] = dsc1;
        scv[22] = dsc1;
        scv[23] = dsc1;
        scv[24] = dsc1;
        scv[25] = dsc1;
        scv[26] = dsc1;
        scv[27] = dsc1;
        scv[28] = dsc1;
        scv[29] = dsc1;
        scv[30] = dsc1;
        scv[31] = dsc1;
        return esimd::convert<bf16>(qf * scv);
    }
}

template <int TYPE>
static inline void slm_stage(const float* x, const uint8_t* w, int M, int K,
                             int x_stride, int row_bytes, int m0, int n0, int k0,
                             int bank_base, int tid) {
    const int a0_base = bank_base;
    const int a1_base = bank_base + 64 * 16 * 2;
    const int b_base = bank_base + 4096;
    // A: 64 rows, two rows per lane; store as two k-halves of 8x16-friendly
    // row-major blocks.
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int lr = tid * 2 + r;
        int grow = m0 + lr;
        esimd::simd<bf16, 32> av(0.0f);
        if (grow < M) {
            esimd::simd<float, 32> xf =
                esimd::block_load<float, 32>(x + (size_t)grow * (size_t)x_stride + k0);
            av = esimd::convert<bf16>(xf);
        }
        esimd::slm_block_store<bf16, 16>(a0_base + lr * 32,
                                         av.template select<16, 1>(0));
        esimd::slm_block_store<bf16, 16>(a1_base + lr * 32,
                                         av.template select<16, 1>(16));
    }
    // B: two lanes share one 16-column tile (8 columns each).
    const int tile = tid >> 1;
    const int half8 = tid & 1;
    const int col_base = n0 + tile * 16 + half8 * 8;
    esimd::simd<uint32_t, 16> wc[8];
#pragma unroll
    for (int c = 0; c < 8; c++) {
        const uint8_t* wrow = w + (size_t)(col_base + c) * (size_t)row_bytes;
        esimd::simd<bf16, 32> bv = slm_decode32<TYPE>(wrow, k0);
        wc[c] = bv.template bit_cast_view<uint32_t>().read();
    }
    const int bbase = b_base + tile * 512 + half8 * 32;
#pragma unroll
    for (int kp = 0; kp < 16; kp++) {
        esimd::simd<uint32_t, 8> pk;
#pragma unroll
        for (int c = 0; c < 8; c++) pk[c] = wc[c][kp];
        const int h = kp >> 3;
        const int kpr = kp & 7;
        esimd::slm_block_store<uint32_t, 8>(bbase + h * 8192 + kpr * 64, pk);
    }
}

template <int TYPE>
static inline void slm_gemm_body(const float* x, const uint8_t* w, float* y,
                                 int gid, int tid, int M, int N, int K,
                                 int row_bytes, int k_begin, int k_end,
                                 int x_stride, int y_stride, int flags, float aux) {
    constexpr int kStage = 4096 + 16384;  // A 4 KiB + B 16 KiB
    esimd::slm_init<2 * kStage>();
    const int grid_n = N / 256;
    const int mtile = gid / grid_n;
    const int n0 = (gid % grid_n) * 256;
    const int m0 = mtile * 64;
    if (m0 >= M) return;

    const int rb = tid >> 3;         // 0..3 row band (16 rows)
    const int cb = tid & 7;          // 0..7 column band (32 cols)
    esimd::simd<float, 128> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) acc[i][j] = 0.0f;

    slm_stage<TYPE>(x, w, M, K, x_stride, row_bytes, m0, n0, k_begin, 0, tid);
    esimd::barrier();
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        const int cur = ((k0 - k_begin) >> 5) & 1;
        if (k0 + 32 < k_end) {
            slm_stage<TYPE>(x, w, M, K, x_stride, row_bytes, m0, n0, k0 + 32,
                            (cur ^ 1) * kStage, tid);
        }
        const int base = cur * kStage;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esimd::simd<bf16, 256> b[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int tile = cb * 2 + j;
                const int addr = base + 4096 + h * 8192 + tile * 512;
                b[j].template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
                b[j].template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
            }
            esimd::simd<bf16, 128> a[2];
#pragma unroll
            for (int i = 0; i < 2; i++)
                a[i] = esimd::slm_block_load<bf16, 128>(
                    base + h * 2048 + (rb * 16 + i * 8) * 32);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 2; j++)
                    acc[i][j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(
                        acc[i][j], b[j], a[i]);
        }
        if (k0 + 32 < k_end) esimd::barrier();
    }

#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int col = n0 + cb * 32 + j * 16;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const int row = m0 + rb * 16 + i * 8 + r;
                if (row >= M) continue;
                esimd::simd<float, 16> v = acc[i][j].template select<16, 1>(r * 16);
                if (flags & 2) {
                    v = v * aux;
                    v = v / (1.0f + esimd::exp(-v));
                }
                if (flags & 3) {
                    v = esimd::convert<float>(esimd::convert<bf16>(v));
                }
                float* dst = y + (size_t)row * (size_t)y_stride + col;
                esimd::block_store<float, 16>(dst, v);
            }
        }
    }
}

struct HmTileQ5KXmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_gemm_body<0>(x, w, y, (int)it.get_group(0),
            (int)it.get_local_id(0), M, N, K, (K / 256) * 176, 0, K, x_stride,
            y_stride, flags, aux);
    }
};

struct HmTileQ8Xmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_gemm_body<1>(x, w, y, (int)it.get_group(0),
            (int)it.get_local_id(0), M, N, K, (K / 32) * 34, 0, K, x_stride,
            y_stride, flags, aux);
    }
};

struct HmTileQ6KXmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_gemm_body<2>(x, w, y, (int)it.get_group(0),
            (int)it.get_local_id(0), M, N, K, (K / 256) * 210, 0, K, x_stride,
            y_stride, flags, aux);
    }
};

// ---------------------------------------------------------------- SLM tiled MoE grouped GEMM
// Per expert job (up to 8 token rows), gate/up (IQ4_XS) and down (Q4_K) run as
// 8-row x 512-col x 32-k DPAS tiles: 32 lanes each own one 16-column B tile,
// decode the raw GGUF blocks once into SLM and share them with the 8 rows.
static inline esimd::simd<bf16, 32> decode_iq4_32(
    const uint8_t* wrow, int k0, esimd::simd<float, 16> kv) {
    int bi = k0 >> 8;
    int e = k0 & 255;
    int ib = e >> 5;
    const uint8_t* blk = wrow + (size_t)bi * 136u;
    float d = h2f(rd16(blk));
    uint32_t sh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8);
    uint32_t slb = (uint32_t)blk[4 + (ib >> 1)];
    uint32_t ls = ((slb >> (4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
    float dl = d * (float)((int)ls - 32);
    esimd::simd<uint8_t, 16> qb = esimd::block_load<uint8_t, 16>(blk + 8 + 16 * ib);
    esimd::simd<uint8_t, 16> lo = qb & (uint8_t)15;
    esimd::simd<uint8_t, 16> hi = qb >> (uint8_t)4;
    esimd::simd<uint16_t, 16> il = esimd::convert<uint16_t>(lo);
    esimd::simd<uint16_t, 16> ih = esimd::convert<uint16_t>(hi);
    esimd::simd<float, 16> fl = kv.iselect(il);
    esimd::simd<float, 16> fh = kv.iselect(ih);
    esimd::simd<float, 32> f;
    f.template select<16, 1>(0) = fl;
    f.template select<16, 1>(16) = fh;
    return esimd::convert<bf16>(f * dl);
}

static inline esimd::simd<bf16, 32> decode_q4k_32(const uint8_t* wrow, int k0) {
    int bi = k0 >> 8;
    int e = k0 & 255;
    int g = e >> 6;
    int hf = (e >> 5) & 1;
    const uint8_t* blk = wrow + (size_t)bi * 144u;
    float d = h2f(rd16(blk));
    float dmin = h2f(rd16(blk + 2));
    const uint8_t* sc = blk + 4;
    uint32_t sv, mv;
    q5k_scale_min(2 * g + hf, sc, &sv, &mv);
    float dl = d * (float)sv;
    float ml = dmin * (float)mv;
    esimd::simd<uint8_t, 32> qb = esimd::block_load<uint8_t, 32>(blk + 16 + 32 * g);
    esimd::simd<uint8_t, 32> nib = hf ? (qb >> (uint8_t)4) : (qb & (uint8_t)15);
    esimd::simd<float, 32> f = esimd::convert<float>(nib) * dl - ml;
    return esimd::convert<bf16>(f);
}

template <int TYPE>  // 3 = IQ4_XS gate/up, 4 = Q4_K down
static inline void moe_tile_body(const uint64_t* x_ptrs, const uint64_t* y0_ptrs,
                                 const uint64_t* y1_ptrs, const uint64_t* base_arr,
                                 const uint64_t* up_bases, const uint32_t* job_m,
                                 int K, int n_tiles, int w_off,
                                 int row_bytes, int flags, sycl::nd_item<1> it) {
    constexpr int kABytes = 1024;         // 2 k-halves x 16 rows x 16 bf16
    constexpr int kBBytes = 32 * 2 * 512; // 32 col-tiles x 2 halves x 512 B
    esimd::slm_init<kABytes + kBBytes>();
    const int gid = (int)it.get_group(0);
    const int tid = (int)it.get_local_id(0);
    const int jid = gid / n_tiles;
    const int nt = gid % n_tiles;
    int M = (int)job_m[jid];
    if (M > 16) M = 16;
    const int split = flags & 1;
    uint64_t base;
    if (TYPE == 3 && split && nt && up_bases != nullptr) {
        base = up_bases[jid];
    } else {
        base = base_arr[jid] + (uint64_t)(split ? (nt ? w_off : 0) : w_off);
    }
    const int row0 = split ? 0 : nt * 512;
    esimd::simd<float, 16> kv;
    if constexpr (TYPE == 3) {
        kv[0] = -127.0f; kv[1] = -104.0f; kv[2] = -83.0f; kv[3] = -65.0f;
        kv[4] = -49.0f;  kv[5] = -35.0f;  kv[6] = -22.0f; kv[7] = -10.0f;
        kv[8] = 1.0f;    kv[9] = 13.0f;   kv[10] = 25.0f; kv[11] = 38.0f;
        kv[12] = 53.0f;  kv[13] = 69.0f;  kv[14] = 89.0f; kv[15] = 113.0f;
    } else {
        kv = 0.0f;
    }
    esimd::simd<float, 128> acc[2];
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 16) {
            esimd::simd<bf16, 32> av(0.0f);
            if (tid < M) {
                const float* xp = (const float*)x_ptrs[jid * 16 + tid];
                esimd::simd<float, 32> xf = esimd::block_load<float, 32>(xp + k0);
                av = esimd::convert<bf16>(xf);
            }
            esimd::slm_block_store<bf16, 16>(tid * 32, av.template select<16, 1>(0));
            esimd::slm_block_store<bf16, 16>(512 + tid * 32, av.template select<16, 1>(16));
        }
        esimd::simd<uint32_t, 16> wc[16];
#pragma unroll
        for (int c = 0; c < 16; c++) {
            const uint8_t* wrow = (const uint8_t*)base +
                (size_t)(row0 + tid * 16 + c) * (size_t)row_bytes;
            esimd::simd<bf16, 32> bv;
            if constexpr (TYPE == 3) {
                bv = decode_iq4_32(wrow, k0, kv);
            } else {
                bv = decode_q4k_32(wrow, k0);
            }
            wc[c] = bv.template bit_cast_view<uint32_t>().read();
        }
        const int bbase = kABytes + tid * 512;
#pragma unroll
        for (int kp = 0; kp < 16; kp++) {
            esimd::simd<uint32_t, 16> pk;
#pragma unroll
            for (int c = 0; c < 16; c++) pk[c] = wc[c][kp];
            const int h = kp >> 3;
            const int kpr = kp & 7;
            esimd::slm_block_store<uint32_t, 16>(bbase + h * 16384 + kpr * 64, pk);
        }
        esimd::barrier();
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esimd::simd<bf16, 128> a0 = esimd::slm_block_load<bf16, 128>(h * 512);
            esimd::simd<bf16, 128> a1 = esimd::slm_block_load<bf16, 128>(h * 512 + 256);
            esimd::simd<bf16, 256> b;
            const int addr = kABytes + h * 16384 + tid * 512;
            b.template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
            b.template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
            acc[0] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[0], b, a0);
            acc[1] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[1], b, a1);
        }
        esimd::barrier();
    }
    const int out_col = split ? tid * 16 : nt * 512 + tid * 16;
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const int row = rr * 8 + r;
            if (row >= M) break;
            const uint64_t yp = (split && nt) ? y1_ptrs[jid * 16 + row]
                                              : y0_ptrs[jid * 16 + row];
            esimd::simd<float, 16> v = acc[rr].template select<16, 1>(r * 16);
            esimd::block_store<float, 16>((float*)yp + out_col, v);
        }
    }
}

struct HmMoeGuIq4Xmx {
    const uint64_t* x_ptrs;
    const uint64_t* y0_ptrs;
    const uint64_t* y1_ptrs;
    const uint64_t* base_arr;
    const uint64_t* up_bases;
    const uint32_t* job_m;
    int K, n_tiles, w_off, row_bytes, flags;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        moe_tile_body<3>(x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, n_tiles,
                         w_off, row_bytes, flags, it);
    }
};

struct HmMoeDownQ4KXmx {
    const uint64_t* x_ptrs;
    const uint64_t* y0_ptrs;
    const uint64_t* y1_ptrs;
    const uint64_t* base_arr;
    const uint64_t* up_bases;
    const uint32_t* job_m;
    int K, n_tiles, w_off, row_bytes, flags;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        moe_tile_body<4>(x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, n_tiles,
                         w_off, row_bytes, flags, it);
    }
};

extern "C" void hm_xmx_launch_moe_gu(
    sycl::queue* q, const uint64_t* x_ptrs, const uint64_t* y0_ptrs,
    const uint64_t* y1_ptrs, const uint64_t* base_arr, const uint64_t* up_bases,
    const uint32_t* job_m, int K, int n_tiles, int w_off, int row_bytes, int flags,
    int n_jobs) {
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * n_jobs), sycl::range<1>(32)),
        HmMoeGuIq4Xmx{x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, n_tiles,
                      w_off, row_bytes, flags});
}

extern "C" void hm_xmx_launch_moe_down(
    sycl::queue* q, const uint64_t* x_ptrs, const uint64_t* y0_ptrs,
    const uint64_t* y1_ptrs, const uint64_t* base_arr, const uint64_t* up_bases,
    const uint32_t* job_m, int K, int n_tiles, int w_off, int row_bytes, int flags,
    int n_jobs) {
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)n_tiles * n_jobs), sycl::range<1>(32)),
        HmMoeDownQ4KXmx{x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, n_tiles,
                        w_off, row_bytes, flags});
}

// -------------------------------------------- SLM double-buffered quantized MoE GEMM
// One expert job per BM token rows (16, 32, 64 or 128, picked on the host to
// fit the layer's row counts): each work-group owns one (M tile, 256-column
// tile, matrix half) and steps K in 16-wide chunks through two SLM banks
// (A: BM x 16 bf16, B: 256 x 16 bf16), so staging the next chunk overlaps the
// DPAS of the current one and each weight block is decoded once per BM rows.
// A raw GGUF block holds 32 K values, so every other step decodes 8 columns
// per thread into registers and both steps store one 16-K half of them. The
// k-accumulation order (16 K per DPAS, ascending) is the per-token path's, so
// results are bitwise equal to the 16-row jobs.
template <int BM, int TYPE>  // 3 = IQ4_XS gate/up, 4 = Q4_K down
static inline void moe_tq_body(const uint64_t* x_ptrs, const uint64_t* y0_ptrs,
                               const uint64_t* y1_ptrs, const uint64_t* base_arr,
                               const uint64_t* up_bases, const uint32_t* job_m,
                               int K, int tiles_per_mat, int grid_m, int row_bytes,
                               int flags, sycl::nd_item<1> it) {
    constexpr int BN = 256, BK = 16;
    constexpr int ABytes = BM * BK * 2;
    constexpr int StageBytes = ABytes + BN * BK * 2;
    // Rows x columns per thread, built from 8 x 16 DPAS tiles: thread t owns
    // row block (t / CG) and column block (t % CG) of the BM x 256 tile.
    constexpr int RB = (BM >= 64) ? 4 : 1;                // 8-row blocks per thread
    constexpr int CB = (BM == 32 || BM == 128) ? 2 : 1;   // 16-column blocks
    constexpr int CG = 16 / CB;                           // column blocks per row block
    static_assert((BM / (RB * 8)) * CG == 32, "thread grid must cover the tile");
    esimd::slm_init<2 * StageBytes>();
    const int gid = (int)it.get_group(0);
    const int tid = (int)it.get_local_id(0);
    // Read `flags` for both types so the down kernels keep the (unused)
    // up/y1/flags arguments in their payload: Level Zero sets arguments by
    // position and the compiler drops unused ones.
    const int split = flags & 1;
    const int nt_total = tiles_per_mat * (split ? 2 : 1);
    const int jid = gid / (grid_m * nt_total);
    const int rem = gid % (grid_m * nt_total);
    const int mt = rem / nt_total;
    const int nt = rem % nt_total;
    // job_m holds (rows, pointer-table offset in rows) per job
    const int M = (int)job_m[2 * jid];
    const int toff = (int)job_m[2 * jid + 1];
    const int m0 = mt * BM;
    if (m0 >= M) return;
    const int mend = (M - m0 < BM) ? M : m0 + BM;
    const int mat = split ? (nt / tiles_per_mat) : 0;
    const int ct = split ? (nt % tiles_per_mat) : nt;
    const uint64_t base = (mat && up_bases != nullptr) ? up_bases[jid] : base_arr[jid];
    const int n0 = ct * BN;
    const uint64_t* xp = x_ptrs + toff + m0;
    const uint64_t* yp = ((mat && up_bases != nullptr) ? y1_ptrs : y0_ptrs) + toff + m0;
    const uint8_t* wb = (const uint8_t*)base + (size_t)(n0 + tid * 8) * (size_t)row_bytes;
    esimd::simd<float, 16> kv;
    if constexpr (TYPE == 3) {
        kv[0] = -127.0f; kv[1] = -104.0f; kv[2] = -83.0f; kv[3] = -65.0f;
        kv[4] = -49.0f;  kv[5] = -35.0f;  kv[6] = -22.0f; kv[7] = -10.0f;
        kv[8] = 1.0f;    kv[9] = 13.0f;   kv[10] = 25.0f; kv[11] = 38.0f;
        kv[12] = 53.0f;  kv[13] = 69.0f;  kv[14] = 89.0f; kv[15] = 113.0f;
    } else {
        kv = 0.0f;
    }
    // B tile: 16 blocks of [8 k-pairs][16 cols] x 32 B (the DPAS src1 layout:
    // for each k-pair the 16 columns contiguous). A thread pair fills one
    // block: 8 columns each, repacked from the decoded column words.
    const int bbase = (tid / 2) * 512 + (tid % 2) * 32;
    esimd::simd<uint32_t, 16> wc[8];
    auto stage = [&](int bank, int k0) SYCL_ESIMD_FUNCTION {
        const int base = bank * StageBytes;
#pragma unroll
        for (int r = 0; r < (BM < 32 ? 1 : BM / 32); ++r) {
            const int row = r * 32 + tid;
            if (row >= BM) continue;
            esimd::simd<bf16, BK> av(0.0f);
            if (m0 + row < mend) {
                const float* ap = (const float*)xp[row];
                av = esimd::convert<bf16>(esimd::block_load<float, BK>(ap + k0));
            }
            esimd::slm_block_store<bf16, BK>(base + row * BK * 2, av);
        }
        const bool lo = (k0 & 31) == 0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (lo) {
                esimd::simd<bf16, 32> dv;
                if constexpr (TYPE == 3)
                    dv = decode_iq4_32(wb + (size_t)c * (size_t)row_bytes, k0, kv);
                else
                    dv = decode_q4k_32(wb + (size_t)c * (size_t)row_bytes, k0);
                wc[c] = dv.template bit_cast_view<uint32_t>().read();
            }
        }
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            esimd::simd<uint32_t, 8> pk;
#pragma unroll
            for (int c = 0; c < 8; ++c)
                pk[c] = lo ? wc[c][kp] : wc[c][kp + 8];
            esimd::slm_block_store<uint32_t, 8>(base + ABytes + bbase + kp * 64, pk);
        }
    };
    const int tm = (tid / CG) * (RB * 8);
    const int tn = (tid % CG) * (CB * 16);
    esimd::simd<float, 128> acc[RB][CB];
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int j = 0; j < CB; ++j) acc[i][j] = 0.0f;
    }
    stage(0, 0);
    esimd::barrier();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int base = ((k0 / BK) & 1) * StageBytes;
        if (k0 + BK < K) stage(base == 0 ? 1 : 0, k0 + BK);
        esimd::simd<bf16, 256> b[CB];
#pragma unroll
        for (int j = 0; j < CB; ++j) {
            const int addr = base + ABytes + (tn / 16 + j) * 512;
            b[j].template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
            b[j].template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
        }
#pragma unroll
        for (int i = 0; i < RB; ++i) {
            auto a = esimd::slm_block_load<bf16, 128>(base + (tm + i * 8) * BK * 2);
#pragma unroll
            for (int j = 0; j < CB; ++j) {
                acc[i][j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i][j], b[j], a);
            }
        }
        if (k0 + BK < K) esimd::barrier();
    }
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = tm + i * 8 + r;
            if (m0 + row >= mend) continue;
#pragma unroll
            for (int j = 0; j < CB; ++j) {
                esimd::simd<float, 16> v = acc[i][j].template select<16, 1>(r * 16);
                esimd::block_store<float, 16>((float*)yp[row] + n0 + tn + j * 16, v);
            }
        }
    }
}

#define HM_MOE_TQ_KERNEL(NAME, BM, TYPE)                                                 \
    struct NAME {                                                                        \
        const uint64_t* x_ptrs;                                                          \
        const uint64_t* y0_ptrs;                                                         \
        const uint64_t* y1_ptrs;                                                         \
        const uint64_t* base_arr;                                                        \
        const uint64_t* up_bases;                                                        \
        const uint32_t* job_m;                                                           \
        int K, tiles_per_mat, grid_m, row_bytes, flags;                                  \
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {               \
            return sycl::ext::oneapi::experimental::properties{                         \
                sycl::ext::intel::experimental::grf_size<256>};                         \
        }                                                                                \
        void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {                  \
            moe_tq_body<BM, TYPE>(x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m,  \
                                  K, tiles_per_mat, grid_m, row_bytes, flags, it);      \
        }                                                                                \
    };                                                                                   \
    extern "C" void hm_xmx_launch_##NAME(                                                \
        sycl::queue* q, const uint64_t* x_ptrs, const uint64_t* y0_ptrs,                 \
        const uint64_t* y1_ptrs, const uint64_t* base_arr, const uint64_t* up_bases,     \
        const uint32_t* job_m, int K, int tiles_per_mat, int grid_m, int row_bytes,      \
        int flags, int n_jobs) {                                                         \
        q->parallel_for(                                                                 \
            sycl::nd_range<1>(sycl::range<1>((size_t)n_jobs * (size_t)grid_m *           \
                                            (size_t)tiles_per_mat * 2),                   \
                              sycl::range<1>(32)),                                       \
            NAME{x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, tiles_per_mat,  \
                 grid_m, row_bytes, flags});                                             \
    }

HM_MOE_TQ_KERNEL(HmMoeT16GuIq4Xmx, 16, 3)
HM_MOE_TQ_KERNEL(HmMoeT32GuIq4Xmx, 32, 3)
HM_MOE_TQ_KERNEL(HmMoeT64GuIq4Xmx, 64, 3)
HM_MOE_TQ_KERNEL(HmMoeT128GuIq4Xmx, 128, 3)
HM_MOE_TQ_KERNEL(HmMoeT16DownQ4KXmx, 16, 4)
HM_MOE_TQ_KERNEL(HmMoeT32DownQ4KXmx, 32, 4)
HM_MOE_TQ_KERNEL(HmMoeT64DownQ4KXmx, 64, 4)
HM_MOE_TQ_KERNEL(HmMoeT128DownQ4KXmx, 128, 4)

// BK=32 variant of moe_tq_body: one k-iteration covers 32 k (two DPAS k-steps)
// with a single barrier and a single A load per row, halving the staging /
// barrier overhead that dominates the BM=128 tiled MoE kernel.
template <int BM, int TYPE>  // 3 = IQ4_XS gate/up, 4 = Q4_K down
static inline void moe_tq_body32(const uint64_t* x_ptrs, const uint64_t* y0_ptrs,
                                 const uint64_t* y1_ptrs, const uint64_t* base_arr,
                                 const uint64_t* up_bases, const uint32_t* job_m,
                                 int K, int tiles_per_mat, int grid_m, int row_bytes,
                                 int flags, sycl::nd_item<1> it) {
    constexpr int BN = 256, BK = 32;
    constexpr int ABytes = BM * BK * 2;
    constexpr int BBytes = BN * BK * 2;
    constexpr int StageBytes = ABytes + BBytes;
    constexpr int RB = (BM >= 64) ? 4 : 1;
    constexpr int CB = (BM == 32 || BM == 128) ? 2 : 1;
    constexpr int CG = 16 / CB;
    static_assert((BM / (RB * 8)) * CG == 32, "thread grid must cover the tile");
    esimd::slm_init<2 * StageBytes>();
    const int gid = (int)it.get_group(0);
    const int tid = (int)it.get_local_id(0);
    const int split = flags & 1;
    const int nt_total = tiles_per_mat * (split ? 2 : 1);
    const int jid = gid / (grid_m * nt_total);
    const int rem = gid % (grid_m * nt_total);
    const int mt = rem / nt_total;
    const int nt = rem % nt_total;
    const int M = (int)job_m[2 * jid];
    const int toff = (int)job_m[2 * jid + 1];
    const int m0 = mt * BM;
    if (m0 >= M) return;
    const int mend = (M - m0 < BM) ? M : m0 + BM;
    const int mat = split ? (nt / tiles_per_mat) : 0;
    const int ct = split ? (nt % tiles_per_mat) : nt;
    const uint64_t base = (mat && up_bases != nullptr) ? up_bases[jid] : base_arr[jid];
    const int n0 = ct * BN;
    const uint64_t* xp = x_ptrs + toff + m0;
    const uint64_t* yp = ((mat && up_bases != nullptr) ? y1_ptrs : y0_ptrs) + toff + m0;
    const uint8_t* wb = (const uint8_t*)base + (size_t)(n0 + tid * 8) * (size_t)row_bytes;
    esimd::simd<float, 16> kv;
    if constexpr (TYPE == 3) {
        kv[0] = -127.0f; kv[1] = -104.0f; kv[2] = -83.0f; kv[3] = -65.0f;
        kv[4] = -49.0f;  kv[5] = -35.0f;  kv[6] = -22.0f; kv[7] = -10.0f;
        kv[8] = 1.0f;    kv[9] = 13.0f;   kv[10] = 25.0f; kv[11] = 38.0f;
        kv[12] = 53.0f;  kv[13] = 69.0f;  kv[14] = 89.0f; kv[15] = 113.0f;
    } else {
        kv = 0.0f;
    }
    const int bbase = (tid / 2) * 1024 + (tid % 2) * 32;
    auto stage = [&](int bank, int k0) SYCL_ESIMD_FUNCTION {
        const int base = bank * StageBytes;
        // A: two k-halves of [BM rows][16 bf16], each row 32 B.
#pragma unroll
        for (int r = 0; r < (BM < 32 ? 1 : BM / 32); ++r) {
            const int row = r * 32 + tid;
            if (row >= BM) continue;
            esimd::simd<bf16, BK> av(0.0f);
            if (m0 + row < mend) {
                const float* ap = (const float*)xp[row];
                av = esimd::convert<bf16>(esimd::block_load<float, BK>(ap + k0));
            }
            esimd::simd<bf16, 16> lo = av.template select<16, 1>(0);
            esimd::simd<bf16, 16> hi = av.template select<16, 1>(16);
            esimd::slm_block_store<bf16, 16>(base + row * 32, lo);
            esimd::slm_block_store<bf16, 16>(base + BM * 32 + row * 32, hi);
        }
        // B: 8 columns per thread, decoded 32 k at a time into VNNI order.
        esimd::simd<uint32_t, 16> wc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            esimd::simd<bf16, 32> dv;
            if constexpr (TYPE == 3)
                dv = decode_iq4_32(wb + (size_t)c * (size_t)row_bytes, k0, kv);
            else
                dv = decode_q4k_32(wb + (size_t)c * (size_t)row_bytes, k0);
            wc[c] = dv.template bit_cast_view<uint32_t>().read();
        }
#pragma unroll
        for (int kp = 0; kp < 16; ++kp) {
            esimd::simd<uint32_t, 8> pk;
#pragma unroll
            for (int c = 0; c < 8; ++c) pk[c] = wc[c][kp];
            esimd::slm_block_store<uint32_t, 8>(base + ABytes + bbase + kp * 64, pk);
        }
    };
    const int tm = (tid / CG) * (RB * 8);
    const int tn = (tid % CG) * (CB * 16);
    esimd::simd<float, 128> acc[RB][CB];
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int j = 0; j < CB; ++j) acc[i][j] = 0.0f;
    }
    stage(0, 0);
    esimd::barrier();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int cur = ((k0 / BK) & 1) * StageBytes;
        if (k0 + BK < K) stage(cur == 0 ? 1 : 0, k0 + BK);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            esimd::simd<bf16, 256> b[CB];
#pragma unroll
            for (int j = 0; j < CB; ++j) {
                const int addr = cur + ABytes + (tn / 16 + j) * 1024 + h * 512;
                b[j].template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
                b[j].template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
            }
            esimd::simd<bf16, 128> a[RB];
#pragma unroll
            for (int i = 0; i < RB; ++i)
                a[i] = esimd::slm_block_load<bf16, 128>(cur + h * (BM * 32) + (tm + i * 8) * 32);
#pragma unroll
            for (int i = 0; i < RB; ++i) {
#pragma unroll
                for (int j = 0; j < CB; ++j)
                    acc[i][j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i][j], b[j], a[i]);
            }
        }
        if (k0 + BK < K) esimd::barrier();
    }
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = tm + i * 8 + r;
            if (m0 + row >= mend) continue;
#pragma unroll
            for (int j = 0; j < CB; ++j) {
                esimd::simd<float, 16> v = acc[i][j].template select<16, 1>(r * 16);
                esimd::block_store<float, 16>((float*)yp[row] + n0 + tn + j * 16, v);
            }
        }
    }
}

#define HM_MOE_TQ32_KERNEL(NAME, BM, TYPE)                                               \
    struct NAME {                                                                        \
        const uint64_t* x_ptrs;                                                          \
        const uint64_t* y0_ptrs;                                                         \
        const uint64_t* y1_ptrs;                                                         \
        const uint64_t* base_arr;                                                        \
        const uint64_t* up_bases;                                                        \
        const uint32_t* job_m;                                                           \
        int K, tiles_per_mat, grid_m, row_bytes, flags;                                  \
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {               \
            return sycl::ext::oneapi::experimental::properties{                         \
                sycl::ext::intel::experimental::grf_size<256>};                         \
        }                                                                                \
        void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {                  \
            moe_tq_body32<BM, TYPE>(x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m,\
                                    K, tiles_per_mat, grid_m, row_bytes, flags, it);     \
        }                                                                                \
    };                                                                                   \
    extern "C" void hm_xmx_launch_##NAME(                                                \
        sycl::queue* q, const uint64_t* x_ptrs, const uint64_t* y0_ptrs,                 \
        const uint64_t* y1_ptrs, const uint64_t* base_arr, const uint64_t* up_bases,     \
        const uint32_t* job_m, int K, int tiles_per_mat, int grid_m, int row_bytes,      \
        int flags, int n_jobs) {                                                         \
        q->parallel_for(                                                                 \
            sycl::nd_range<1>(sycl::range<1>((size_t)n_jobs * (size_t)grid_m *           \
                                            (size_t)tiles_per_mat * 2),                   \
                              sycl::range<1>(32)),                                       \
            NAME{x_ptrs, y0_ptrs, y1_ptrs, base_arr, up_bases, job_m, K, tiles_per_mat,  \
                 grid_m, row_bytes, flags});                                             \
    }

HM_MOE_TQ32_KERNEL(HmMoeT16GuIq4Xmx32, 16, 3)
HM_MOE_TQ32_KERNEL(HmMoeT32GuIq4Xmx32, 32, 3)
HM_MOE_TQ32_KERNEL(HmMoeT64GuIq4Xmx32, 64, 3)
HM_MOE_TQ32_KERNEL(HmMoeT128GuIq4Xmx32, 128, 3)
HM_MOE_TQ32_KERNEL(HmMoeT16DownQ4KXmx32, 16, 4)
HM_MOE_TQ32_KERNEL(HmMoeT32DownQ4KXmx32, 32, 4)
HM_MOE_TQ32_KERNEL(HmMoeT64DownQ4KXmx32, 64, 4)
HM_MOE_TQ32_KERNEL(HmMoeT128DownQ4KXmx32, 128, 4)

// 32-row x 256-col Q8_0 tile for medium/small-N projections (N <= 2048):
// doubles the work-group count of the 64-row tile at M=64 (e.g. ssm_out
// N=2048: 16 instead of 8 WGs on an 18-core GPU).
static inline void slm_gemm32_q8_body(const float* x, const uint8_t* w, float* y,
                                      int gid, int tid, int M, int N, int K,
                                      int x_stride, int y_stride, int flags, float aux) {
    constexpr int kStage = 2048 + 16384;  // A 2 KiB + B 16 KiB
    esimd::slm_init<2 * kStage>();
    const int grid_n = N / 256;
    const int mtile = gid / grid_n;
    const int n0 = (gid % grid_n) * 256;
    const int m0 = mtile * 32;
    if (m0 >= M) return;
    const int row_bytes = (K / 32) * 34;
    const int rb = tid >> 3;  // 0..3 (8 rows)
    const int cb = tid & 7;   // 0..7 (32 cols)

    auto stage = [&](int base, int k0) SYCL_ESIMD_FUNCTION {
        {
            int grow = m0 + tid;
            esimd::simd<bf16, 32> av(0.0f);
            if (grow < M) {
                esimd::simd<float, 32> xf =
                    esimd::block_load<float, 32>(x + (size_t)grow * (size_t)x_stride + k0);
                av = esimd::convert<bf16>(xf);
            }
            esimd::slm_block_store<bf16, 16>(base + tid * 32, av.template select<16, 1>(0));
            esimd::slm_block_store<bf16, 16>(base + 1024 + tid * 32, av.template select<16, 1>(16));
        }
        const int tile = tid >> 1;
        const int half8 = tid & 1;
        const int col_base = n0 + tile * 16 + half8 * 8;
        esimd::simd<uint32_t, 16> wc[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            const uint8_t* wrow = w + (size_t)(col_base + c) * (size_t)row_bytes;
            esimd::simd<bf16, 32> bv = slm_decode32<1>(wrow, k0);
            wc[c] = bv.template bit_cast_view<uint32_t>().read();
        }
        const int bbase = base + 2048 + tile * 512 + half8 * 32;
#pragma unroll
        for (int kp = 0; kp < 16; kp++) {
            esimd::simd<uint32_t, 8> pk;
#pragma unroll
            for (int c = 0; c < 8; c++) pk[c] = wc[c][kp];
            const int h = kp >> 3;
            const int kpr = kp & 7;
            esimd::slm_block_store<uint32_t, 8>(bbase + h * 8192 + kpr * 64, pk);
        }
    };

    esimd::simd<float, 128> acc[2];
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    stage(0, 0);
    esimd::barrier();
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int cur = (k0 >> 5) & 1;
        if (k0 + 32 < K) stage((cur ^ 1) * kStage, k0 + 32);
        const int base = cur * kStage;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esimd::simd<bf16, 128> a = esimd::slm_block_load<bf16, 128>(base + h * 1024 + rb * 256);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int tile = cb * 2 + j;
                const int addr = base + 2048 + h * 8192 + tile * 512;
                esimd::simd<bf16, 256> b;
                b.template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
                b.template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
                acc[j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[j], b, a);
            }
        }
        if (k0 + 32 < K) esimd::barrier();
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int col = n0 + cb * 32 + j * 16;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const int row = m0 + rb * 8 + r;
            if (row >= M) continue;
            esimd::simd<float, 16> v = acc[j].template select<16, 1>(r * 16);
            if (flags & 2) {
                v = v * aux;
                v = v / (1.0f + esimd::exp(-v));
            }
            if (flags & 3) {
                v = esimd::convert<float>(esimd::convert<bf16>(v));
            }
            float* dst = y + (size_t)row * (size_t)y_stride + col;
            esimd::block_store<float, 16>(dst, v);
        }
    }
}

struct HmTile32Q8Xmx {
    const float* x;
    const uint8_t* w;
    float* y;
    int M, N, K, x_stride, y_stride, flags;
    float aux;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_gemm32_q8_body(x, w, y, (int)it.get_group(0), (int)it.get_local_id(0),
                           M, N, K, x_stride, y_stride, flags, aux);
    }
};

extern "C" void hm_xmx_launch_tile32_q8(
    sycl::queue* q, const float* x, const uint8_t* w, float* y, int M, int N,
    int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = N / 256;
    int grid_m = (M + 31) / 32;
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_m), sycl::range<1>(32)),
        HmTile32Q8Xmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

// Split-K Q8_0 tile for small-N / long-K dense matrices (hc down: N=256,
// K=8192): `splits` WGs each accumulate K/splits into a private [M][N] slice.
struct HmSplitQ8Xmx {
    const float* x;
    const uint8_t* w;
    float* partial;
    int M, N, K, x_stride, splits;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int grid_n = N / 256;
        const int grid_m = (M + 63) / 64;
        const int tiles = grid_n * grid_m;
        const int split = gid / tiles;
        const int tgid = gid % tiles;
        const int kc = K / splits;
        const int kb = split * kc;
        float* y = partial + (size_t)split * (size_t)M * (size_t)N;
        slm_gemm_body<1>(x, w, y, tgid, (int)it.get_local_id(0), M, N, K,
                         (K / 32) * 34, kb, kb + kc, x_stride, N, 0, 0.0f);
    }
};

// Host-side launchers only exist so the SYCL compiler emits the device kernels
// into the AOT image; the HaoMana Rust host launches them directly via L0.
extern "C" void hm_xmx_launch_split_q8(
    sycl::queue* q, const float* x, const uint8_t* w, float* partial, int M,
    int N, int K, int x_stride, int splits) {
    int tiles = (N / 256) * ((M + 63) / 64);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)tiles * splits), sycl::range<1>(32)),
        HmSplitQ8Xmx{x, w, partial, M, N, K, x_stride, splits});
}

extern "C" void hm_xmx_launch_tile_q6k(
    sycl::queue* q, const float* x, const uint8_t* w, float* y, int M, int N,
    int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = N / 256;
    int grid_m = (M + 63) / 64;
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_m), sycl::range<1>(32)),
        HmTileQ6KXmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

extern "C" void hm_xmx_launch_tile_q5k(
    sycl::queue* q, const float* x, const uint8_t* w, float* y, int M, int N,
    int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = N / 256;
    int grid_m = (M + 63) / 64;
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_m), sycl::range<1>(32)),
        HmTileQ5KXmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

extern "C" void hm_xmx_launch_tile_q8(
    sycl::queue* q, const float* x, const uint8_t* w, float* y, int M, int N,
    int K, int x_stride, int y_stride, int flags, float aux) {
    int grid_n = N / 256;
    int grid_m = (M + 63) / 64;
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_m), sycl::range<1>(32)),
        HmTileQ8Xmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux});
}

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

extern "C" void hm_xmx_launch_q8_screen(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux,
    unsigned long long scale_off) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * kRowTiles - 1) / (kRows * kRowTiles);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmQ8ScreenXmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux, scale_off});
}

extern "C" void hm_xmx_launch_q8_tilemap(
    sycl::queue* q, const float* x, const uint8_t* w, float* y,
    int M, int N, int K, int x_stride, int y_stride, int flags, float aux,
    unsigned long long scale_off, const int* tile_ids) {
    int grid_n = (N + kCols - 1) / kCols;
    int grid_y = (M + kRows * kRowTiles - 1) / (kRows * kRowTiles);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)grid_n * grid_y), sycl::range<1>(1)),
        HmQ8TilemapXmx{x, w, y, M, N, K, x_stride, y_stride, flags, aux, scale_off, tile_ids});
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


// ---------------------------------------------------------------- sparse QSA attention (bf16 KV, DPAS)
// Long-context prefill sparse attention for Qwen4 (hd = 256, group = 8 heads
// per kv head), one 32-thread work-group per (token, kv head). Scores use DPAS
// with K rows as A (8 cells x 16 k) and Q^T as the VNNI B operand (16 k x 8
// heads, packed once per work-group into SLM); softmax is online per 256-cell
// round; V is accumulated with SIMD f32 math (each thread owns 8 of the 256
// dims for all 8 heads, so every V row load is a coalesced 512 B warp access).
// K/V come from the bf16 copies (k16/v16), halving the gathered traffic.
struct HmQsaSparse16Xmx {
    float* attn;
    const uint32_t* ids;
    const float* qn;
    const float* q_full;
    const uint16_t* k16;
    const uint16_t* v16;
    int pos0, nkv, hd, group, id_stride;
    float scale;
    int stride;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // SLM: [0, 8192) Q^T VNNI (16 k-steps x 16 cols x 16 k bf16; cols 0..7
        // are the 8 heads, 8..15 zero padding for the 8x16 DPAS shape);
        // [8192, 16384) P [256 cells][8 heads] f32; [16384, 17408) reduction
        // scratch [32][8] f32.
        esimd::slm_init<20480>();
        const int gid = (int)it.get_group(0);
        const int kv = gid % nkv;
        const int b = gid / nkv;
        const int tid = (int)it.get_local_id(0);
        const int n_kv = pos0 + b + 1;
        const int n_sel = n_kv < id_stride ? n_kv : id_stride;
        const int h0 = kv * group;
        const float* qn_b = qn + (size_t)b * (size_t)stride;
        const float* qf_b = q_full + (size_t)b * (size_t)stride;
        float* attn_b = attn + (size_t)b * (size_t)stride;
        const uint32_t* idb = ids + (size_t)b * (size_t)id_stride;
        const size_t ctx_stride = (size_t)nkv * (size_t)hd;
        const uint16_t* kbase = k16 + (size_t)kv * (size_t)hd;
        const uint16_t* vbase = v16 + (size_t)kv * (size_t)hd;

        // 1. Pack Q^T into SLM VNNI layout: thread tid owns head tid/4, dims
        //    (tid%4)*64 .. +64. Element (ks, kpair p, head h, kbit) sits at
        //    bf16 index ks*128 + p*16 + h*2 + kbit.
        {
            // Zero the whole Q VNNI area first (pads the 8 unused columns).
            esimd::simd<uint32_t, 16> z(0u);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                esimd::slm_block_store<uint32_t, 16>((uint32_t)(tid * 64 + j * 2048), z);
            esimd::barrier();
            const int h = tid >> 2;
            const int d0 = (tid & 3) * 64;
            const float* qrow = qn_b + (size_t)(h0 + h) * (size_t)hd;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = d0 + j * 16;
                esimd::simd<float, 16> qf = esimd::block_load<float, 16>(qrow + d);
                esimd::simd<bf16, 16> qbf = esimd::convert<bf16>(qf);
                esimd::simd<uint16_t, 16> qb = qbf.template bit_cast_view<uint16_t>().read();
                const int ks = d >> 4;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int p = i >> 1;
                    const int kb = i & 1;
                    const uint32_t off = (uint32_t)((ks * 256 + p * 32 + h * 2 + kb) * 2);
                    esimd::slm_scalar_store<uint16_t>(off, qb[i]);
                }
            }
        }
        esimd::barrier();

        // 2. Online softmax state, replicated per thread (same values).
        esimd::simd<float, 8> mrun(-3.402823466e+38f);
        esimd::simd<float, 8> lrun(0.0f);
        esimd::simd<float, 8> O[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) O[h] = 0.0f;
        const int dout = tid * 8;
        const uint32_t off_p = 8192;
        const uint32_t off_red = 16384;

        const int rounds = (n_sel + 255) / 256;
        for (int rd = 0; rd < rounds; ++rd) {
            const int t0 = rd * 256;
            const int ns = (n_sel - t0 < 256) ? (n_sel - t0) : 256;
            int cell_id[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = t0 + tid * 8 + r;
                cell_id[r] = (c < n_sel) ? (int)idb[c] : 0;
            }
            // 3. Scores S^T[cell r][head h] = K(cell r) . Q(head h) * scale
            //    (8x16 DPAS tile: columns 0..7 are the heads, 8..15 padding).
            esimd::simd<float, 128> acc(0.0f);
            for (int ks = 0; ks < hd / 32; ++ks) {
                esimd::simd<bf16, 32> chunk[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const bf16* krow =
                        (const bf16*)(kbase + (size_t)cell_id[r] * ctx_stride + ks * 32);
                    chunk[r] = esimd::block_load<bf16, 32>(krow);
                }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    esimd::simd<bf16, 128> a;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        esimd::simd<bf16, 16> tmp = chunk[r].template select<16, 1>(half * 16);
                        a.template select<16, 1>(r * 16) = tmp;
                    }
                    esimd::simd<bf16, 256> bb;
                    const uint32_t boff = (uint32_t)((ks * 2 + half) * 512);
                    bb.template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(boff);
                    bb.template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(boff + 256);
                    acc = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc, bb, a);
                }
            }
            // 4. Scale, mask padding cells, per-thread max over its 8 cells.
            esimd::simd<float, 8> tmax(-3.402823466e+38f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> row = acc.template select<8, 1>(r * 16);
                const float bias = (t0 + tid * 8 + r >= n_sel) ? -1.0e30f : 0.0f;
                row = row * scale + bias;
                acc.template select<8, 1>(r * 16) = row;
                tmax = esimd::max(tmax, row);
            }
            // Reduce max across the warp (8 heads at once).
            esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), tmax);
            esimd::barrier();
            for (int s = 16; s > 0; s >>= 1) {
                if (tid < s) {
                    esimd::simd<float, 8> va =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)(tid * 32));
                    esimd::simd<float, 8> vb =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)((tid + s) * 32));
                    esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32),
                                                     esimd::max(va, vb));
                }
                esimd::barrier();
            }
            esimd::simd<float, 8> rmax = esimd::slm_block_load<float, 8>(off_red);
            // Every thread has read the reduced max before thread 0's sum store
            // below reuses this scratch (a fast thread 0 would otherwise
            // overwrite it and late readers would get a wrong running max).
            esimd::barrier();
            // Online update: rescale the running output and sum.
            esimd::simd<float, 8> mnew = esimd::max(mrun, rmax);
            esimd::simd<float, 8> alpha = esimd::exp(mrun - mnew);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float ah = alpha[h];
                O[h] = O[h] * ah;
            }
            lrun = lrun * alpha;
            // 5. exp(s - mnew) and per-thread sum.
            esimd::simd<float, 8> tsum(0.0f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> row = acc.template select<8, 1>(r * 16);
                row = esimd::exp(row - mnew);
                acc.template select<8, 1>(r * 16) = row;
                tsum += row;
            }
            esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), tsum);
            esimd::barrier();
            for (int s = 16; s > 0; s >>= 1) {
                if (tid < s) {
                    esimd::simd<float, 8> va =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)(tid * 32));
                    esimd::simd<float, 8> vb =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)((tid + s) * 32));
                    esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), va + vb);
                }
                esimd::barrier();
            }
            esimd::simd<float, 8> rsum = esimd::slm_block_load<float, 8>(off_red);
            lrun += rsum;
            mrun = mnew;
            // 6. Publish P (unnormalized exp weights) to SLM for the V pass.
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> prow = acc.template select<8, 1>(r * 16);
                esimd::slm_block_store<float, 8>(off_p + (uint32_t)((tid * 8 + r) * 32), prow);
            }
            esimd::barrier();
            // 7. V pass: each thread owns 8 dims (tid*8 .. +8) for all 8 heads.
            //    8-cell unrolled loads keep ~16 KB in flight per core.
            int c = 0;
            for (; c + 8 <= ns; c += 8) {
                esimd::simd<bf16, 8> vb[8];
                esimd::simd<float, 8> pv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int id = (int)idb[t0 + c + j];
                    vb[j] = esimd::block_load<bf16, 8>(
                        (const bf16*)(vbase + (size_t)id * ctx_stride + dout));
                    pv[j] = esimd::slm_block_load<float, 8>(off_p + (uint32_t)((c + j) * 32));
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    esimd::simd<float, 8> vv = esimd::convert<float>(vb[j]);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const float p = pv[j][h];
                        O[h] += p * vv;
                    }
                }
            }
            for (; c < ns; ++c) {
                const int id = (int)idb[t0 + c];
                esimd::simd<bf16, 8> vb = esimd::block_load<bf16, 8>(
                    (const bf16*)(vbase + (size_t)id * ctx_stride + dout));
                esimd::simd<float, 8> vv = esimd::convert<float>(vb);
                esimd::simd<float, 8> pv = esimd::slm_block_load<float, 8>(off_p + (uint32_t)(c * 32));
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float p = pv[h];
                    O[h] += p * vv;
                }
            }
            esimd::barrier();
        }

        // 8. Normalize, gate and write the bf16-rounded attention output.
        esimd::simd<float, 8> invl = 1.0f / lrun;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float* gate = qf_b + (size_t)(h0 + h) * 2u * (size_t)hd + hd + dout;
            esimd::simd<float, 8> g = esimd::block_load<float, 8>(gate);
            esimd::simd<float, 8> sig = 1.0f / (1.0f + esimd::exp(-g));
            const float il = invl[h];
            esimd::simd<float, 8> out = O[h] * il * sig;
            out = esimd::convert<float>(esimd::convert<bf16>(out));
            esimd::block_store<float, 8>(attn_b + (size_t)(h0 + h) * (size_t)hd + dout, out);
        }
    }
};

extern "C" void hm_xmx_launch_qsa_sparse16(sycl::queue* q, float* attn, const uint32_t* ids,
                                           const float* qn, const float* q_full,
                                           const uint16_t* k16, const uint16_t* v16, int pos0,
                                           int nkv, int hd, int group, int id_stride, float scale,
                                           int stride, int m) {
    const size_t wgs = (size_t)nkv * (size_t)m;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    HmQsaSparse16Xmx{attn, ids, qn, q_full, k16, v16, pos0, nkv, hd, group,
                                     id_stride, scale, stride});
}

// ---------------------------------------------------------------- rk4v4 sparse QSA attention
// Same shape as HmQsaSparse16Xmx (one 32-thread work-group per (kv, token),
// DPAS Q.K over 256-cell rounds, online softmax, SIMD-f32 V pass), but K/V are
// decoded in place from the packed rk4v4 cache, so no bf16 copies are needed:
//   cell = id * nkv + kv; K row = k_q + cell*128 (256 nibbles; dim d is the low
//   (even d) / high (odd d) nibble of byte d>>1), 4 fp16 scales at k_s + cell*4
//   (one per 64 dims); value = sign(c&8) * level(c&7) * scale.
//   V row = v_q + cell*128 (same nibble order), 8 fp16 scales at v_s + cell*8
//   (one per 32 dims); value = (nib - 7) * scale.
// A 256-entry dword LUT per table in device memory (argument `lut`: 256 K
// entries, then 256 V entries; entry = the two dims of a packed byte as fp16)
// maps a packed byte straight to its two dims, so one 16 B K load plus one
// dword gather yields 32 consecutive dims in natural order (no nibble
// de-interleave); the packed V words of 8 cells go through two gathers.
// (An earlier version kept the LUT in SLM: SLM gathers are not native here and
// it ran 1.9x slower per layer than the bf16-copy kernel.)
// K's fp16 group scale is applied to the DPAS accumulator after every 64-dim
// group (f32, as the OpenCL kernel does); V's scale is folded into the softmax
// probability. Q and the K levels are rounded to fp16 for DPAS (2^-11 relative;
// bf16 would give up to 0.37%).
struct HmQsaSparseRk4Xmx {
    float* attn;
    const uint32_t* ids;
    const float* qn;
    const float* q_full;
    const uint8_t* k_q;
    const uint16_t* k_s;
    const uint8_t* v_q;
    const uint16_t* v_s;
    int pos0, nkv, hd, group, id_stride;
    float scale;
    int stride;
    const uint32_t* lut;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // SLM: [0, 8192) Q^T VNNI; [8192, 16384) P [256 cells][8 heads] f32;
        // [16384, 17408) reduction scratch [32][8] f32.
        esimd::slm_init<20480>();
        const int gid = (int)it.get_group(0);
        const int kv = gid % nkv;
        const int b = gid / nkv;
        const int tid = (int)it.get_local_id(0);
        const int n_kv = pos0 + b + 1;
        const int n_sel = n_kv < id_stride ? n_kv : id_stride;
        const int h0 = kv * group;
        const float* qn_b = qn + (size_t)b * (size_t)stride;
        const float* qf_b = q_full + (size_t)b * (size_t)stride;
        float* attn_b = attn + (size_t)b * (size_t)stride;
        const uint32_t* idb = ids + (size_t)b * (size_t)id_stride;
        const size_t row_stride = (size_t)nkv * 128u;  // packed bytes per cell row
        const uint8_t* kbase = k_q + (size_t)kv * 128u;
        const uint16_t* ksbase = k_s + (size_t)kv * 4u;
        const uint8_t* vbase = v_q + (size_t)kv * 128u;
        const uint16_t* vsbase = v_s + (size_t)kv * 8u;
        const uint32_t* lut_k = lut;
        const uint32_t* lut_v = lut + 256;

        // 1. Pack Q^T into SLM VNNI layout: thread tid owns head tid/4, dims
        //    (tid%4)*64 .. +64. Element (ks, kpair p, head h, kbit) sits at
        //    fp16 index ks*256 + p*32 + h*2 + kbit.
        {
            // Zero the whole Q VNNI area first (pads the 8 unused columns).
            esimd::simd<uint32_t, 16> z(0u);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                esimd::slm_block_store<uint32_t, 16>((uint32_t)(tid * 64 + j * 2048), z);
            esimd::barrier();
            const int h = tid >> 2;
            const int d0 = (tid & 3) * 64;
            const float* qrow = qn_b + (size_t)(h0 + h) * (size_t)hd;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = d0 + j * 16;
                esimd::simd<float, 16> qf = esimd::block_load<float, 16>(qrow + d);
                // fp16 cannot overflow on a clamped query.
                esimd::simd<float, 16> qhi(60000.0f), qlo(-60000.0f);
                qf = esimd::max(esimd::min(qf, qhi), qlo);
                esimd::simd<sycl::half, 16> qh = esimd::convert<sycl::half>(qf);
                esimd::simd<uint16_t, 16> qb = qh.template bit_cast_view<uint16_t>().read();
                const int ks = d >> 4;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int p = i >> 1;
                    const int kb = i & 1;
                    const uint32_t off = (uint32_t)((ks * 256 + p * 32 + h * 2 + kb) * 2);
                    esimd::slm_scalar_store<uint16_t>(off, qb[i]);
                }
            }
        }
        esimd::barrier();

        // 2. Online softmax state, replicated per thread (same values).
        esimd::simd<float, 8> mrun(-3.402823466e+38f);
        esimd::simd<float, 8> lrun(0.0f);
        esimd::simd<float, 8> O[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) O[h] = 0.0f;
        const int dout = tid * 8;
        const uint32_t off_p = 8192;
        const uint32_t off_red = 16384;
        // V scale group of this thread's 8 dims, and the dword of v_s holding
        // it (two fp16 per dword).
        const int vgroup = dout >> 5;
        const uint32_t vs_pair = (uint32_t)((vgroup & ~1) * 2);

        const int rounds = (n_sel + 255) / 256;
        for (int rd = 0; rd < rounds; ++rd) {
            const int t0 = rd * 256;
            const int ns = (n_sel - t0 < 256) ? (n_sel - t0) : 256;
            int cell_id[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = t0 + tid * 8 + r;
                cell_id[r] = (c < n_sel) ? (int)idb[c] : 0;
            }
            // 3. Scores S^T[cell r][head h] = K(cell r) . Q(head h) * scale.
            //    (8x16 DPAS tile: columns 0..7 are the heads, 8..15 padding.)
            //    Each 32-dim step of a row is one packed load + one LUT gather.
            // The rows' fp16 group scales: s01 lane 2r / 2r+1 = scale 0 / 1 of
            // row r, s23 likewise for scales 2 / 3.
            esimd::simd<uint32_t, 8> roffs;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                roffs.template select<1, 1>(r) = esimd::simd<uint32_t, 1>(
                    (uint32_t)((size_t)cell_id[r] * ((size_t)nkv * 8)));
            esimd::simd<uint32_t, 8> pa = esimd::gather<uint32_t, 8>((const uint32_t*)ksbase, roffs);
            esimd::simd<uint32_t, 8> pb = esimd::gather<uint32_t, 8>((const uint32_t*)ksbase, roffs + 4u);
            esimd::simd<sycl::half, 16> ha = pa.template bit_cast_view<sycl::half>().read();
            esimd::simd<sycl::half, 16> hb = pb.template bit_cast_view<sycl::half>().read();
            esimd::simd<float, 16> s01 = esimd::convert<float>(ha);
            esimd::simd<float, 16> s23 = esimd::convert<float>(hb);
            esimd::simd<float, 128> acc(0.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {  // 64-dim scale groups
                esimd::simd<float, 128> accg(0.0f);
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {  // two 32-dim steps per group
                    const int ks = g * 2 + h2;
                    esimd::simd<sycl::half, 32> chunk[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint8_t* krow = kbase + (size_t)cell_id[r] * row_stride + ks * 16;
                        esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(krow);
                        esimd::simd<uint32_t, 16> ent = esimd::gather<uint32_t, 16>(
                            lut_k, esimd::convert<uint32_t>(pk) * 4u);
                        chunk[r] = ent.template bit_cast_view<sycl::half>().read();
                    }
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        esimd::simd<sycl::half, 128> a;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<sycl::half, 16> tmp = chunk[r].template select<16, 1>(half * 16);
                            a.template select<16, 1>(r * 16) = tmp;
                        }
                        esimd::simd<sycl::half, 256> bb;
                        const uint32_t boff = (uint32_t)((ks * 2 + half) * 512);
                        bb.template select<128, 1>(0) = esimd::slm_block_load<sycl::half, 128>(boff);
                        bb.template select<128, 1>(128) = esimd::slm_block_load<sycl::half, 128>(boff + 256);
                        accg = esimd::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(accg, bb, a);
                    }
                }
                // Apply the rows' fp16 scale of this group in f32.
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float s = (g < 2) ? s01[2 * r + g] : s23[2 * r + g - 2];
                    const esimd::simd<float, 16> sv(s);
                    esimd::simd<float, 16> t = accg.template select<16, 1>(r * 16);
                    esimd::simd<float, 16> a16 = acc.template select<16, 1>(r * 16);
                    a16 = a16 + t * sv;
                    acc.template select<16, 1>(r * 16) = a16;
                }
            }
            // 4. Scale, mask padding cells, per-thread max over its 8 cells.
            esimd::simd<float, 8> tmax(-3.402823466e+38f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> row = acc.template select<8, 1>(r * 16);
                const float bias = (t0 + tid * 8 + r >= n_sel) ? -1.0e30f : 0.0f;
                row = row * scale + bias;
                acc.template select<8, 1>(r * 16) = row;
                tmax = esimd::max(tmax, row);
            }
            // Reduce max across the warp (8 heads at once).
            esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), tmax);
            esimd::barrier();
            for (int s = 16; s > 0; s >>= 1) {
                if (tid < s) {
                    esimd::simd<float, 8> va =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)(tid * 32));
                    esimd::simd<float, 8> vb =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)((tid + s) * 32));
                    esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32),
                                                     esimd::max(va, vb));
                }
                esimd::barrier();
            }
            esimd::simd<float, 8> rmax = esimd::slm_block_load<float, 8>(off_red);
            // Every thread has read the reduced max before thread 0's sum store
            // below reuses this scratch (a fast thread 0 would otherwise
            // overwrite it and late readers would get a wrong running max).
            esimd::barrier();
            // Online update: rescale the running output and sum.
            esimd::simd<float, 8> mnew = esimd::max(mrun, rmax);
            esimd::simd<float, 8> alpha = esimd::exp(mrun - mnew);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float ah = alpha[h];
                O[h] = O[h] * ah;
            }
            lrun = lrun * alpha;
            // 5. exp(s - mnew) and per-thread sum.
            esimd::simd<float, 8> tsum(0.0f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> row = acc.template select<8, 1>(r * 16);
                row = esimd::exp(row - mnew);
                acc.template select<8, 1>(r * 16) = row;
                tsum += row;
            }
            esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), tsum);
            esimd::barrier();
            for (int s = 16; s > 0; s >>= 1) {
                if (tid < s) {
                    esimd::simd<float, 8> va =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)(tid * 32));
                    esimd::simd<float, 8> vb =
                        esimd::slm_block_load<float, 8>(off_red + (uint32_t)((tid + s) * 32));
                    esimd::slm_block_store<float, 8>(off_red + (uint32_t)(tid * 32), va + vb);
                }
                esimd::barrier();
            }
            esimd::simd<float, 8> rsum = esimd::slm_block_load<float, 8>(off_red);
            lrun += rsum;
            mrun = mnew;
            // 6. Publish P (unnormalized exp weights) to SLM for the V pass.
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, 8> prow = acc.template select<8, 1>(r * 16);
                esimd::slm_block_store<float, 8>(off_p + (uint32_t)((tid * 8 + r) * 32), prow);
            }
            esimd::barrier();
            // 7. V pass: each thread owns 8 dims (dout .. dout+8) for all 8
            //    heads. The V LUT gives (nib - 7), exact in fp16; the cell's fp16
            //    scale of dim group vgroup is folded into the probability.
            int c = 0;
            for (; c + 8 <= ns; c += 8) {
                esimd::simd<float, 8> pv[8];
                esimd::simd<float, 8> vv[8];
                // The 8 cells' packed V words holding this thread's 8 dims (4 B
                // each), then their LUT entries: 64 fp16 = dims dout .. dout+7.
                esimd::simd<uint32_t, 8> idv = esimd::block_load<uint32_t, 8>(idb + t0 + c);
                esimd::simd<uint32_t, 8> w8 = esimd::gather<uint32_t, 8>(
                    (const uint32_t*)vbase,
                    idv * (uint32_t)(nkv * 128) + (uint32_t)(dout >> 1));
                esimd::simd<uint8_t, 32> bytes = w8.template bit_cast_view<uint8_t>().read();
                esimd::simd<uint32_t, 32> ent = esimd::gather<uint32_t, 32>(
                    lut_v, esimd::convert<uint32_t>(bytes) * 4u);
                esimd::simd<sycl::half, 64> vh = ent.template bit_cast_view<sycl::half>().read();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    esimd::simd<sycl::half, 8> v8 = vh.template select<8, 1>(j * 8);
                    vv[j] = esimd::convert<float>(v8);
                    pv[j] = esimd::slm_block_load<float, 8>(off_p + (uint32_t)((c + j) * 32));
                }
                // fp16 scales of these 8 cells for dim group vgroup.
                esimd::simd<uint32_t, 8> pair = esimd::gather<uint32_t, 8>(
                    (const uint32_t*)vsbase, idv * (uint32_t)(nkv * 16) + vs_pair);
                esimd::simd<uint16_t, 16> pu = pair.template bit_cast_view<uint16_t>().read();
                esimd::simd<uint16_t, 8> su;
                if (vgroup & 1)
                    su = pu.template select<8, 2>(1);
                else
                    su = pu.template select<8, 2>(0);
                esimd::simd<sycl::half, 8> sh = su.template bit_cast_view<sycl::half>().read();
                esimd::simd<float, 8> sc8 = esimd::convert<float>(sh);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sj = sc8[j];
                    esimd::simd<float, 8> ps = pv[j] * sj;
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const float pj = ps[h];
                        O[h] += pj * vv[j];
                    }
                }
            }
            for (; c < ns; ++c) {
                const int id = (int)idb[t0 + c];
                const size_t cell = (size_t)id * (size_t)nkv;
                esimd::simd<uint8_t, 4> bytes = esimd::block_load<uint8_t, 4>(vbase + cell * 128u + (dout >> 1));
                esimd::simd<uint32_t, 4> ent = esimd::gather<uint32_t, 4>(
                    lut_v, esimd::convert<uint32_t>(bytes) * 4u);
                esimd::simd<sycl::half, 8> v8 = ent.template bit_cast_view<sycl::half>().read();
                esimd::simd<float, 8> vv = esimd::convert<float>(v8);
                const float sc = h2f(vsbase[cell * 8 + vgroup]);
                esimd::simd<float, 8> pv = esimd::slm_block_load<float, 8>(off_p + (uint32_t)(c * 32));
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float pj = pv[h];
                    O[h] += (pj * sc) * vv;
                }
            }
            esimd::barrier();
        }

        // 8. Normalize, gate and write the bf16-rounded attention output.
        esimd::simd<float, 8> invl = 1.0f / lrun;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float* gate = qf_b + (size_t)(h0 + h) * 2u * (size_t)hd + hd + dout;
            esimd::simd<float, 8> g = esimd::block_load<float, 8>(gate);
            esimd::simd<float, 8> sig = 1.0f / (1.0f + esimd::exp(-g));
            const float il = invl[h];
            esimd::simd<float, 8> out = O[h] * il * sig;
            out = esimd::convert<float>(esimd::convert<bf16>(out));
            esimd::block_store<float, 8>(attn_b + (size_t)(h0 + h) * (size_t)hd + dout, out);
        }
    }
};

extern "C" void hm_xmx_launch_qsa_sparse_rk4(sycl::queue* q, float* attn, const uint32_t* ids,
                                             const float* qn, const float* q_full,
                                             const uint8_t* k_q, const uint16_t* k_s,
                                             const uint8_t* v_q, const uint16_t* v_s, int pos0,
                                             int nkv, int hd, int group, int id_stride, float scale,
                                             int stride, const uint32_t* lut, int m) {
    const size_t wgs = (size_t)nkv * (size_t)m;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    HmQsaSparseRk4Xmx{attn, ids, qn, q_full, k_q, k_s, v_q, v_s, pos0, nkv, hd, group,
                                      id_stride, scale, stride, lut});
}

// ---------------------------------------------------------------- BF16 grouped GEMM (Aila/Aurex port)
// Ported from Aurex's GroupedGemmBf16Xe2SlmKernel (MIT license, Copyright
// (c) 2026 Blackwood416). BM=128 x BN=256 x BK=16, 32-thread work-group,
// two 12 KiB SLM stages (24 KiB total -> 2 work-groups per Xe core on
// Battlemage). One launch resolves each expert's row range from the device
// offsets array; W is pre-dequantised bf16 [experts][N][K]. Inputs are f32
// rows (round-to-bf16 on load, matching the GEMV path) with an explicit row
// stride; output is f32 with its own row stride and the same optional
// silu(aux*x) / bf16-round epilogue flags as the SLM tile kernels.
struct HmGgBf16Xmx {
    const float* A;
    const bf16* W;
    const int32_t* offsets;
    float* C;
    int num_experts, total_tokens, N, K, x_stride, y_stride, grid_n, flags;
    float aux;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int BM = 128, BN = 256, BK = 16;
        constexpr int ABytes = BM * BK * 2;
        constexpr int BTileBytes = BK * 16 * 2;
        constexpr int StageBytes = ABytes + BN * BK * 2;
        esimd::slm_init<2 * StageBytes>();
        const int gid = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        int mt = gid / grid_n;
        const int n0 = (gid % grid_n) * BN;
        int expert = 0, m0 = 0, end = 0;
        for (; expert < num_experts; ++expert) {
            const int s = offsets[expert], e = offsets[expert + 1];
            if (s < 0 || e > total_tokens || e <= s) continue;
            const int tiles = (e - s - 1) / BM + 1;
            if (mt < tiles) { m0 = s + mt * BM; end = e; break; }
            mt -= tiles;
        }
        if (expert == num_experts) return;
        const bf16* w = W + (size_t)expert * (size_t)N * (size_t)K;
        auto stage = [&](int bank, int k0) SYCL_ESIMD_FUNCTION {
            const int base = bank * StageBytes;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = m0 + tid * 4 + r;
                esimd::simd<bf16, BK> av(0.0f);
                if (row < end) {
                    esimd::simd<float, BK> xf = esimd::block_load<float, BK>(
                        A + (size_t)row * (size_t)x_stride + k0);
                    av = esimd::convert<bf16>(xf);
                }
                esimd::slm_block_store<bf16, BK>(base + (tid * 4 + r) * BK * 2, av);
            }
            const int col = n0 + tid * 8;
            esimd::simd<uint32_t, 8> wcol[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wcol[c] = 0u;
                if (col + c < N) {
                    const auto* p = w + (size_t)(col + c) * (size_t)K + k0;
                    esimd::simd<bf16, BK> v = esimd::block_load<bf16, BK>(p);
                    wcol[c] = v.template bit_cast_view<uint32_t>().read();
                }
            }
            const int bbase = base + ABytes + (tid / 2) * BTileBytes + (tid % 2) * 32;
#pragma unroll
            for (int kp = 0; kp < BK / 2; ++kp) {
                esimd::simd<uint32_t, 8> packed;
#pragma unroll
                for (int c = 0; c < 8; ++c) packed[c] = wcol[c][kp];
                esimd::slm_block_store<uint32_t, 8>(bbase + kp * 64, packed);
            }
        };
        const int tm = (tid / 8) * 32;
        const int tn = (tid % 8) * 32;
        esimd::simd<float, 128> acc[4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        stage(0, 0);
        esimd::barrier();
        for (int k0 = 0; k0 < K; k0 += BK) {
            const int bank = (k0 / BK) & 1;
            const int base = bank * StageBytes;
            if (k0 + BK < K) stage(bank ^ 1, k0 + BK);
            esimd::simd<bf16, 256> b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int addr = base + ABytes + (tn / 16 + j) * BTileBytes;
                b[j].template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
                b[j].template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                auto a = esimd::slm_block_load<bf16, 128>(base + (tm + i * 8) * BK * 2);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i][j], b[j], a);
            }
            if (k0 + BK < K) esimd::barrier();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m0 + tm + i * 8 + r;
                if (row >= end) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + tn + j * 16;
                    if (col >= N) continue;
                    esimd::simd<float, 16> v = acc[i][j].template select<16, 1>(r * 16);
                    if (flags & 2) {
                        v = v * aux;
                        v = v / (1.0f + esimd::exp(-v));
                    }
                    if (flags & 3) {
                        v = esimd::convert<float>(esimd::convert<bf16>(v));
                    }
                    float* dst = C + (size_t)row * (size_t)y_stride + col;
                    if (N - col >= 16 && (col & 15) == 0 && ((y_stride & 3) == 0))
                        esimd::block_store<float, 16>(dst, v);
                    else
                        for (int c = 0; c < 16 && col + c < N; ++c) dst[c] = v[c];
                }
            }
        }
    }
};

// BK=32 variant of HmGgBf16Xmx (same tiles and arithmetic, one staging
// barrier per 32 k instead of two, A stored as two 16-k halves per row).
struct HmGgBf16Xmx32 {
    const float* A;
    const bf16* W;
    const int32_t* offsets;
    float* C;
    int num_experts, total_tokens, N, K, x_stride, y_stride, grid_n, flags;
    float aux;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int BM = 128, BN = 256, BK = 32;
        constexpr int ABytes = BM * BK * 2;
        constexpr int BBytes = BN * BK * 2;
        constexpr int StageBytes = ABytes + BBytes;
        esimd::slm_init<2 * StageBytes>();
        const int gid = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        int mt = gid / grid_n;
        const int n0 = (gid % grid_n) * BN;
        int expert = 0, m0 = 0, end = 0;
        for (; expert < num_experts; ++expert) {
            const int s = offsets[expert], e = offsets[expert + 1];
            if (s < 0 || e > total_tokens || e <= s) continue;
            const int tiles = (e - s - 1) / BM + 1;
            if (mt < tiles) { m0 = s + mt * BM; end = e; break; }
            mt -= tiles;
        }
        if (expert == num_experts) return;
        const bf16* w = W + (size_t)expert * (size_t)N * (size_t)K;
        const int bbase = (tid / 2) * 1024 + (tid % 2) * 32;
        auto stage = [&](int bank, int k0) SYCL_ESIMD_FUNCTION {
            const int base = bank * StageBytes;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = m0 + tid * 4 + r;
                esimd::simd<bf16, BK> av(0.0f);
                if (row < end) {
                    esimd::simd<float, BK> xf = esimd::block_load<float, BK>(
                        A + (size_t)row * (size_t)x_stride + k0);
                    av = esimd::convert<bf16>(xf);
                }
                esimd::simd<bf16, 16> lo = av.template select<16, 1>(0);
                esimd::simd<bf16, 16> hi = av.template select<16, 1>(16);
                esimd::slm_block_store<bf16, 16>(base + (tid * 4 + r) * 32, lo);
                esimd::slm_block_store<bf16, 16>(base + BM * 32 + (tid * 4 + r) * 32, hi);
            }
            const int col = n0 + tid * 8;
            esimd::simd<uint32_t, 16> wcol[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wcol[c] = 0u;
                if (col + c < N) {
                    const auto* p = w + (size_t)(col + c) * (size_t)K + k0;
                    esimd::simd<bf16, BK> v = esimd::block_load<bf16, BK>(p);
                    wcol[c] = v.template bit_cast_view<uint32_t>().read();
                }
            }
#pragma unroll
            for (int kp = 0; kp < 16; ++kp) {
                esimd::simd<uint32_t, 8> packed;
#pragma unroll
                for (int c = 0; c < 8; ++c) packed[c] = wcol[c][kp];
                esimd::slm_block_store<uint32_t, 8>(base + ABytes + bbase + kp * 64, packed);
            }
        };
        const int tm = (tid / 8) * 32;
        const int tn = (tid % 8) * 32;
        esimd::simd<float, 128> acc[4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        stage(0, 0);
        esimd::barrier();
        for (int k0 = 0; k0 < K; k0 += BK) {
            const int cur = ((k0 / BK) & 1) * StageBytes;
            if (k0 + BK < K) stage(cur == 0 ? 1 : 0, k0 + BK);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                esimd::simd<bf16, 256> b[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int addr = cur + ABytes + (tn / 16 + j) * 1024 + h * 512;
                    b[j].template select<128, 1>(0) = esimd::slm_block_load<bf16, 128>(addr);
                    b[j].template select<128, 1>(128) = esimd::slm_block_load<bf16, 128>(addr + 256);
                }
                esimd::simd<bf16, 128> a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    a[i] = esimd::slm_block_load<bf16, 128>(cur + h * (BM * 32) + (tm + i * 8) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i][j], b[j], a[i]);
                }
            }
            if (k0 + BK < K) esimd::barrier();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m0 + tm + i * 8 + r;
                if (row >= end) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + tn + j * 16;
                    if (col >= N) continue;
                    esimd::simd<float, 16> v = acc[i][j].template select<16, 1>(r * 16);
                    if (flags & 2) {
                        v = v * aux;
                        v = v / (1.0f + esimd::exp(-v));
                    }
                    if (flags & 3) {
                        v = esimd::convert<float>(esimd::convert<bf16>(v));
                    }
                    float* dst = C + (size_t)row * (size_t)y_stride + col;
                    if (N - col >= 16 && (col & 15) == 0 && ((y_stride & 3) == 0))
                        esimd::block_store<float, 16>(dst, v);
                    else
                        for (int c = 0; c < 16 && col + c < N; ++c) dst[c] = v[c];
                }
            }
        }
    }
};

extern "C" void hm_xmx_launch_gg_bf16_32(sycl::queue* q, const float* A, const bf16* W,
                                         const int32_t* offsets, float* C, int num_experts,
                                         int total_tokens, int N, int K, int x_stride,
                                         int y_stride, int grid_n, int flags, float aux) {
    const size_t wgs = (size_t)grid_n * (size_t)((total_tokens + 127) / 128);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
                    HmGgBf16Xmx32{A, W, offsets, C, num_experts, total_tokens, N, K, x_stride,
                                  y_stride, grid_n, flags, aux});
}

// Dequantise one GGUF-quantised matrix (raw row blocks) into a contiguous
// bf16 [rows][K] buffer. One work-item handles 32 consecutive K values (the
// natural block granularity of every supported format).
struct HmDequantXmx {
    const uint8_t* src;
    bf16* dst;
    int n_rows, chunks_per_row, row_bytes, ty;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const long cid = (long)gid * 32 + tid;
        const long total = (long)n_rows * chunks_per_row;
        if (cid >= total) return;
        const int row = (int)(cid / chunks_per_row);
        const int kb = (int)(cid % chunks_per_row);
        const int k0 = kb * 32;
        const uint8_t* wrow = src + (size_t)row * (size_t)row_bytes;
        esimd::simd<bf16, 32> bv;
        if (ty == 13) {
            bv = slm_decode32<0>(wrow, k0);
        } else if (ty == 8) {
            bv = slm_decode32<1>(wrow, k0);
        } else if (ty == 14) {
            bv = slm_decode32<2>(wrow, k0);
        } else if (ty == 23) {
            esimd::simd<float, 16> kv;
            kv[0] = -127.0f; kv[1] = -104.0f; kv[2] = -83.0f; kv[3] = -65.0f;
            kv[4] = -49.0f;  kv[5] = -35.0f;  kv[6] = -22.0f; kv[7] = -10.0f;
            kv[8] = 1.0f;    kv[9] = 13.0f;   kv[10] = 25.0f; kv[11] = 38.0f;
            kv[12] = 53.0f;  kv[13] = 69.0f;  kv[14] = 89.0f; kv[15] = 113.0f;
            bv = decode_iq4_32(wrow, k0, kv);
        } else {
            bv = decode_q4k_32(wrow, k0);
        }
        esimd::block_store<bf16, 32>((dst + cid * 32), bv);
    }
};

extern "C" void hm_xmx_launch_gg_bf16(
    sycl::queue* q, const float* A, const bf16* W, const int32_t* offsets, float* C,
    int num_experts, int total_tokens, int N, int K, int x_stride, int y_stride,
    int flags, float aux) {
    const int grid_n = (N + 255) / 256;
    const size_t grid_m = (size_t)(total_tokens / 128) + (size_t)num_experts;
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid_m * (size_t)grid_n * 32), sycl::range<1>(32)),
        HmGgBf16Xmx{A, W, offsets, C, num_experts, total_tokens, N, K, x_stride, y_stride,
                    grid_n, flags, aux});
}

extern "C" void hm_xmx_launch_dequant(
    sycl::queue* q, const uint8_t* src, void* dst, int n_rows, int chunks_per_row,
    int row_bytes, int ty) {
    const long total = (long)n_rows * chunks_per_row;
    const size_t wgs = (size_t)((total + 31) / 32);
    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 32), sycl::range<1>(32)),
        HmDequantXmx{src, (bf16*)dst, n_rows, chunks_per_row, row_bytes, ty});
}

}  // namespace hmxmx
