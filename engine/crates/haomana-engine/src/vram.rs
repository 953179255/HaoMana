//! Device memory budget discovery for the WDDM (Windows) GPU backend.
//!
//! On WDDM the amount of VRAM a process may keep resident before the driver
//! starts evicting pages to shared system memory is a per-process *budget*
//! that shrinks when other desktop applications use the GPU. We query it via
//! DXGI (`IDXGIFactory1::EnumAdapters1` -> `IDXGIAdapter3::QueryVideoMemoryInfo`)
//! with a minimal hand-written COM vtable FFI (no `windows` crate dependency).
//! Any failure returns `None` so the caller falls back to env/default values.

/// Returns `(budget_bytes, current_usage_bytes)` for the local (VRAM) segment
/// of the first Intel adapter, or `None` when DXGI is unavailable.
#[cfg(windows)]
pub fn query_dxgi_video_memory() -> Option<(u64, u64)> {
    query_dxgi_video_memory_full().map(|(_, b, u)| (b, u))
}

/// Returns `(dedicated_bytes, budget_bytes, current_usage_bytes)` for the
/// local (VRAM) segment of the first Intel adapter.
#[cfg(windows)]
pub fn query_dxgi_video_memory_full() -> Option<(u64, u64, u64)> {
    use std::ffi::c_void;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }
    // 770aae78-f26f-4dba-a829-253c83d1b387
    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    // 645967a4-1392-4310-a798-8053ce3e93fd
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    #[repr(C)]
    #[derive(Default)]
    struct QueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    struct AdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        subsys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
        flags: u32,
    }

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const Guid, pp_factory: *mut *mut c_void) -> i32;
    }

    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    type FnQueryInterface =
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type FnEnumAdapters1 =
        unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type FnGetDesc1 = unsafe extern "system" fn(*mut c_void, *mut AdapterDesc1) -> i32;
    type FnQueryVideoMemoryInfo =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut QueryVideoMemoryInfo) -> i32;

    unsafe fn vtable_fn<T: Copy>(obj: *mut c_void, index: usize) -> T {
        let vtbl = *(obj as *const *const *const c_void);
        std::mem::transmute_copy::<*const c_void, T>(&*vtbl.add(index))
    }
    unsafe fn release(obj: *mut c_void) {
        if !obj.is_null() {
            let f: FnRelease = vtable_fn(obj, 2);
            f(obj);
        }
    }

    let dbg = std::env::var_os("HAOMANA_DXGI_DEBUG").is_some();
    unsafe {
        let mut factory: *mut c_void = std::ptr::null_mut();
        let hr = CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory);
        if dbg {
            eprintln!("[dxgi] CreateDXGIFactory1 hr=0x{hr:08x} factory={factory:?}");
        }
        if hr < 0 || factory.is_null() {
            return None;
        }
        let enum_adapters1: FnEnumAdapters1 = vtable_fn(factory, 12);

        let mut chosen: *mut c_void = std::ptr::null_mut();
        let mut dedicated: u64 = 0;
        for idx in 0..16u32 {
            let mut adapter: *mut c_void = std::ptr::null_mut();
            if enum_adapters1(factory, idx, &mut adapter) < 0 || adapter.is_null() {
                break;
            }
            let get_desc1: FnGetDesc1 = vtable_fn(adapter, 10);
            let mut desc: AdapterDesc1 = std::mem::zeroed();
            let ok = get_desc1(adapter, &mut desc) >= 0;
            if dbg {
                eprintln!("[dxgi] adapter {idx} ok={ok} vendor=0x{:04x} device=0x{:04x} vram={}MiB", desc.vendor_id, desc.device_id, desc.dedicated_video_memory / 1048576);
            }
            if ok && desc.vendor_id == 0x8086 {
                chosen = adapter;
                dedicated = desc.dedicated_video_memory as u64;
                break;
            }
            release(adapter);
        }

        let mut result = None;
        if !chosen.is_null() {
            let qi: FnQueryInterface = vtable_fn(chosen, 0);
            let mut adapter3: *mut c_void = std::ptr::null_mut();
            let hr_qi = qi(chosen, &IID_IDXGIADAPTER3, &mut adapter3);
            if dbg {
                eprintln!("[dxgi] QI Adapter3 hr=0x{hr_qi:08x} a3={adapter3:?}");
            }
            if hr_qi >= 0 && !adapter3.is_null() {
                // IDXGIAdapter3 vtable: ... GetDesc2(11), RegisterHardwareContentProtection
                // TeardownStatusEvent(12), Unregister...(13), QueryVideoMemoryInfo(14).
                let query: FnQueryVideoMemoryInfo = vtable_fn(adapter3, 14);
                let mut info = QueryVideoMemoryInfo::default();
                // NodeIndex 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL (0)
                let hr_q = query(adapter3, 0, 0, &mut info);
                if dbg {
                    eprintln!("[dxgi] QueryVideoMemoryInfo hr=0x{hr_q:08x} budget={}MiB usage={}MiB", info.budget / 1048576, info.current_usage / 1048576);
                }
                if hr_q >= 0 && info.budget > 0 {
                    result = Some((dedicated, info.budget, info.current_usage));
                }
                release(adapter3);
            }
            release(chosen);
        }
        release(factory);
        result
    }
}

#[cfg(not(windows))]
pub fn query_dxgi_video_memory() -> Option<(u64, u64)> {
    None
}

#[cfg(not(windows))]
pub fn query_dxgi_video_memory_full() -> Option<(u64, u64, u64)> {
    None
}

/// Budget reported to the engine: `(budget_bytes, source)` where source is
/// `"env"`, `"dxgi"` or `"default"`.
pub fn effective_budget() -> (u64, &'static str) {
    const MIB: u64 = 1024 * 1024;
    if let Ok(v) = std::env::var("HAOMANA_VRAM_BUDGET_MB") {
        if let Ok(mb) = v.trim().parse::<u64>() {
            if mb >= 1024 {
                return (mb * MIB, "env");
            }
        }
    }
    if let Some((budget, usage)) = query_dxgi_video_memory() {
        let avail = budget.saturating_sub(usage).saturating_sub(384 * MIB);
        if avail >= 3072 * MIB {
            // 7000 MiB ceiling: the 4096-slot prefill arena (~553 MiB) and the
            // streaming MoE banks are part of the budget accounting during
            // prefill; after prefill they are released and recycled into
            // expert-cache slots (grow_cache_pool_from_reclaim, +830 MiB), so
            // the decode footprint goes to ~7.3 GiB. Raising the ceiling to
            // 7500 with the growth enabled reached ~7.8 GiB and tripped
            // intermittent device-lost (observed 2/4 runs), so keep 7000 MiB
            // (with the post-prefill growth this already exceeds the old
            // 7500-MiB-fixed-cache decode capacity).
            return (avail.min(7000 * MIB), "dxgi");
        }
    }
    (6500 * MIB, "default")
}
