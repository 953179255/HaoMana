// C ABI for the HaoMana SYCL/ESIMD kernel DLL (engine/kernels/sycl).
//
// Built by engine/kernels/build_sycl.bat with icx-cl into
// engine/kernels/prebuilt/haomana_kernels.dll and loaded at runtime by
// haomana-kernels-l0/src/sycl.rs (LoadLibraryA + GetProcAddress).
//
// All pointers are device USM pointers allocated by the Rust Level Zero
// backend (`haomana-kernels-l0`). hm_sycl_init attaches to the host's Level
// Zero context/device (so those USM pointers are valid on the SYCL queue);
// the SYCL queue is its own in-order stream, NOT the host's immediate command
// list (oneAPI 2026.2 UR rejects submissions to a wrapped external immediate
// list), so order it with the host stream via hm_sycl_sync(). Production
// kernels instead use the AOT ELF -> L0 launch path (see build_xmx.bat /
// xmx_extract.py); this DLL is for standalone microbench probes.
#ifndef HM_SYCL_H
#define HM_SYCL_H

#include <stdint.h>

#if defined(_WIN32) && defined(HM_SYCL_BUILD)
#define HM_SYCL_EXPORT __declspec(dllexport)
#else
#define HM_SYCL_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HM_SYCL_ABI_VERSION 1

// Return codes (0 = ok).
#define HM_SYCL_OK 0
#define HM_SYCL_ERR_NOT_LOADED (-1)
#define HM_SYCL_ERR_NOT_INIT (-2)
#define HM_SYCL_ERR_INVALID_ARG (-3)
#define HM_SYCL_ERR_RUNTIME (-4)

// hm_sycl_init flags
#define HM_SYCL_INIT_OWN_QUEUE 1u  // ignore the ze_* handles; create a default-device queue

// Native Level Zero handles. Zero ze_context selects the DLL's own default
// queue (standalone microbench mode); otherwise ze_context/ze_device come
// from the host L0 backend and the queue shares that context/device (USM
// pointers interoperable). ze_cmdlist is reserved (ignored today).
typedef struct hm_sycl_init_desc {
    uint64_t ze_context;
    uint64_t ze_device;
    uint64_t ze_cmdlist;
    uint32_t flags;
    uint32_t _pad;
} hm_sycl_init_desc;

// Library lifetime.
HM_SYCL_EXPORT int hm_sycl_version(void);
HM_SYCL_EXPORT int hm_sycl_init(const hm_sycl_init_desc* desc);
HM_SYCL_EXPORT int hm_sycl_shutdown(void);
HM_SYCL_EXPORT int hm_sycl_is_ready(void);
// Last error message (thread-local, valid until next call on this thread).
HM_SYCL_EXPORT const char* hm_sycl_last_error(void);

// Queue helpers (standalone mode mainly; interop mode is ordered by the host
// L0 command list and does not need hm_sycl_sync between launches).
HM_SYCL_EXPORT int hm_sycl_sync(void);
// Allocate/free USM device memory inside the DLL's queue context (standalone
// probes); returns HM_SYCL_OK and writes the pointer to *out_ptr.
HM_SYCL_EXPORT int hm_sycl_malloc_device(uint64_t bytes, uint64_t* out_ptr);
HM_SYCL_EXPORT int hm_sycl_free(uint64_t ptr);
HM_SYCL_EXPORT int hm_sycl_copy_h2d(uint64_t dst_device, const void* src, uint64_t bytes);
HM_SYCL_EXPORT int hm_sycl_copy_d2h(void* dst, uint64_t src_device, uint64_t bytes);

// Phase 0 probe kernel: y[i] = x[i] * a + b for i in [0, n), f32 USM buffers.
HM_SYCL_EXPORT int hm_sycl_probe_axpy(uint64_t y, uint64_t x, uint32_t n, float a, float b);

// ---------------------------------------------------------------- Phase 1
// Dense decode GEMV entry points. Signatures are frozen before the kernels
// land so the Rust side can integrate incrementally; unimplemented variants
// return HM_SYCL_ERR_NOT_INIT until their kernel is added.
//
// y[N] = W[N,K] * x[K] (row-major weights in their native GGUF block format),
// x is f32[K] (rounded to bf16 inside the kernel as the OpenCL path does),
// y is f32[N]. `flags` mirrors the OpenCL GEMV flags (bit0 = round output to
// bf16, bit1 = silu, bit2 = ...), `aux` is the silu multiplier.
HM_SYCL_EXPORT int hm_sycl_dense_gemv_q8_0(uint64_t y, uint64_t x, uint64_t w,
                            uint32_t n, uint32_t k, uint32_t flags, float aux);
HM_SYCL_EXPORT int hm_sycl_dense_gemv_q5_k(uint64_t y, uint64_t x, uint64_t w,
                            uint32_t n, uint32_t k, uint32_t flags, float aux);
HM_SYCL_EXPORT int hm_sycl_dense_gemv_q6_k(uint64_t y, uint64_t x, uint64_t w,
                            uint32_t n, uint32_t k, uint32_t flags, float aux);
HM_SYCL_EXPORT int hm_sycl_dense_gemv_bf16(uint64_t y, uint64_t x, uint64_t w,
                            uint32_t n, uint32_t k, uint32_t flags, float aux);

// Multi-token (M rows) dense GEMV for prefill/verify paths; x and y are
// strided by x_stride/y_stride floats.
HM_SYCL_EXPORT int hm_sycl_dense_gemv_mt(int ty, uint64_t y, uint64_t x, uint64_t w,
                          uint32_t n, uint32_t k, uint32_t m,
                          uint32_t x_stride, uint32_t y_stride,
                          uint32_t flags, float aux);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // HM_SYCL_H
