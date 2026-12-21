// HaoMana SYCL/ESIMD kernel DLL (Phase 0 skeleton + probe kernel).
//
// Compiled by engine/kernels/build_sycl.bat with icx-cl into
// engine/kernels/prebuilt/haomana_kernels.dll. Exposes the flat C ABI of
// hm_sycl.h to the Rust host (haomana-kernels-l0/src/sycl.rs).
//
// Two queue modes:
//  - interop (hm_sycl_init with non-zero ze_context/ze_device/ze_cmdlist):
//    the queue wraps the host's Level Zero context, device and immediate
//    compute command list, so SYCL kernel submissions land on the same list
//    the Rust backend appends Level Zero commands to (ordered by the list).
//  - standalone (no handles / HM_SYCL_INIT_OWN_QUEUE): the DLL creates its own
//    default-device queue; used by standalone microbench probes.

#define HM_SYCL_BUILD 1
#include "hm_sycl.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#if defined(_WIN32)
#include <windows.h>
#endif

#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace sycl;

std::mutex g_mu;
std::unique_ptr<queue> g_q;
int g_inited = 0;
thread_local std::string g_err;

void set_err(const std::string& msg) { g_err = msg; }

template <typename F>
int guard(F&& f) {
    try {
        return f();
    } catch (const sycl::exception& e) {
        set_err(std::string("sycl: ") + e.what());
        return HM_SYCL_ERR_RUNTIME;
    } catch (const std::exception& e) {
        set_err(e.what());
        return HM_SYCL_ERR_RUNTIME;
    } catch (...) {
        set_err("unknown exception");
        return HM_SYCL_ERR_RUNTIME;
    }
}

// Probe kernel: y[i] = a * x[i] + b.
class ProbeAxpy {
public:
    ProbeAxpy(float* y, const float* x, uint32_t n, float a, float b)
        : y_(y), x_(x), n_(n), a_(a), b_(b) {}
    void operator()(sycl::id<1> i) const {
        uint32_t idx = (uint32_t)i[0];
        if (idx < n_) y_[idx] = a_ * x_[idx] + b_;
    }

private:
    float* y_;
    const float* x_;
    uint32_t n_;
    float a_;
    float b_;
};

} // namespace

extern "C" {

int hm_sycl_version(void) { return HM_SYCL_ABI_VERSION; }

const char* hm_sycl_last_error(void) { return g_err.c_str(); }

int hm_sycl_is_ready(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_inited ? 1 : 0;
}

int hm_sycl_init(const hm_sycl_init_desc* desc) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_inited) return HM_SYCL_OK;
    return guard([&]() -> int {
        queue* q = nullptr;
        if (desc && !(desc->flags & HM_SYCL_INIT_OWN_QUEUE) && desc->ze_context && desc->ze_device) {
            // Interop: build a SYCL context/device from the host's Level Zero
            // handles so its USM allocations are valid on the SYCL queue.
            // NOTE: the oneAPI 2026.2 UR L0 adapter rejects submissions to a
            // queue wrapped around an external immediate command list
            // (UR_RESULT_ERROR_INVALID_ARGUMENT), so the queue is SYCL-owned;
            // order it with the host L0 stream via hm_sycl_sync().
            device dev = sycl::make_device<backend::ext_oneapi_level_zero>(
                reinterpret_cast<ze_device_handle_t>(desc->ze_device));
            backend_input_t<backend::ext_oneapi_level_zero, context> ctx_in;
            ctx_in.NativeHandle = reinterpret_cast<ze_context_handle_t>(desc->ze_context);
            ctx_in.DeviceList = {dev};
            ctx_in.Ownership = ext::oneapi::level_zero::ownership::keep;
            context ctx = sycl::make_context<backend::ext_oneapi_level_zero>(ctx_in, {});
            q = new queue(ctx, dev, property_list{property::queue::in_order()});
        } else {
            q = new queue(sycl::default_selector_v,
                          property_list{property::queue::in_order()});
        }
        g_q = std::make_unique<queue>(*q);
        delete q;
        g_inited = 1;
        return HM_SYCL_OK;
    });
}

int hm_sycl_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited) return HM_SYCL_OK;
    return guard([&]() -> int {
        try { g_q->wait_and_throw(); } catch (...) {}
        g_q.reset();
        g_inited = 0;
        return HM_SYCL_OK;
    });
}

int hm_sycl_sync(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        g_q->wait_and_throw();
        return HM_SYCL_OK;
    });
}

int hm_sycl_malloc_device(uint64_t bytes, uint64_t* out_ptr) {
    if (!out_ptr) return HM_SYCL_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        void* p = sycl::malloc_device(std::max<uint64_t>(bytes, 64), *g_q);
        if (!p) {
            set_err("malloc_device failed");
            return HM_SYCL_ERR_RUNTIME;
        }
        *out_ptr = reinterpret_cast<uint64_t>(p);
        return HM_SYCL_OK;
    });
}

int hm_sycl_free(uint64_t ptr) {
    if (!ptr) return HM_SYCL_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        sycl::free(reinterpret_cast<void*>(ptr), *g_q);
        return HM_SYCL_OK;
    });
}

int hm_sycl_copy_h2d(uint64_t dst_device, const void* src, uint64_t bytes) {
    if (bytes && !src) return HM_SYCL_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        g_q->memcpy(reinterpret_cast<void*>(dst_device), src, bytes).wait_and_throw();
        return HM_SYCL_OK;
    });
}

int hm_sycl_copy_d2h(void* dst, uint64_t src_device, uint64_t bytes) {
    if (bytes && !dst) return HM_SYCL_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        g_q->memcpy(dst, reinterpret_cast<const void*>(src_device), bytes).wait_and_throw();
        return HM_SYCL_OK;
    });
}

int hm_sycl_probe_axpy(uint64_t y, uint64_t x, uint32_t n, float a, float b) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_inited || !g_q) return HM_SYCL_ERR_NOT_INIT;
    return guard([&]() -> int {
        float* yp = reinterpret_cast<float*>(y);
        const float* xp = reinterpret_cast<const float*>(x);
        g_q->parallel_for(range<1>((size_t)n), ProbeAxpy(yp, xp, n, a, b));
        return HM_SYCL_OK;
    });
}

// ---------------------------------------------------------------- Phase 1 stubs
int hm_sycl_dense_gemv_q8_0(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float) {
    set_err("dense_gemv_q8_0 not implemented yet (Phase 1)");
    return HM_SYCL_ERR_NOT_INIT;
}
int hm_sycl_dense_gemv_q5_k(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float) {
    set_err("dense_gemv_q5_k not implemented yet (Phase 1)");
    return HM_SYCL_ERR_NOT_INIT;
}
int hm_sycl_dense_gemv_q6_k(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float) {
    set_err("dense_gemv_q6_k not implemented yet (Phase 1)");
    return HM_SYCL_ERR_NOT_INIT;
}
int hm_sycl_dense_gemv_bf16(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float) {
    set_err("dense_gemv_bf16 not implemented yet (Phase 1)");
    return HM_SYCL_ERR_NOT_INIT;
}
int hm_sycl_dense_gemv_mt(int, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, uint32_t, float) {
    set_err("dense_gemv_mt not implemented yet (Phase 1)");
    return HM_SYCL_ERR_NOT_INIT;
}

} // extern "C"
