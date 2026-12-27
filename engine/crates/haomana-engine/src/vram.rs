//! Device memory budget discovery for the WDDM (Windows) GPU backend.
//!
//! On WDDM the amount of VRAM a process may keep resident before the driver
//! starts evicting pages to shared system memory is a per-process *budget*
//! that shrinks when other desktop applications use the GPU. We query it via
//! DXGI (`IDXGIFactory1::EnumAdapters1` -> `IDXGIAdapter3::QueryVideoMemoryInfo`)
//! with a minimal hand-written COM vtable FFI (no `windows` crate dependency),
//! plus the whole-adapter resident bytes via `D3DKMTQueryStatistics` (what
//! Task Manager shows: it includes DWM, browsers and every other process,
//! which `QueryVideoMemoryInfo` alone does not).
//!
//! `effective_budget_plan()` turns those readings into a load-time budget:
//! instead of trusting a hard-coded number, it keeps a headroom clear for the
//! desktop and driver (1.7-3.2 GiB on cards below 12 GiB, growing with other
//! processes' usage) so the engine never pushes the adapter into WDDM paging
//! (the 2026-12-26 freeze at a fixed 7600 MiB budget).

/// Returns `(budget_bytes, current_usage_bytes)` for the local (VRAM) segment
/// of the first Intel adapter, or `None` when DXGI is unavailable.
#[cfg(windows)]
pub fn query_dxgi_video_memory() -> Option<(u64, u64)> {
    query_dxgi_video_memory_full().map(|(_, b, u)| (b, u))
}

/// `(dedicated_bytes, budget_bytes, current_usage_bytes, adapter_luid)`.
#[cfg(windows)]
fn query_dxgi_probe() -> Option<(u64, u64, u64, [u8; 8])> {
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
        let mut luid = [0u8; 8];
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
                luid[..4].copy_from_slice(&desc.adapter_luid_low.to_le_bytes());
                luid[4..].copy_from_slice(&desc.adapter_luid_high.to_le_bytes());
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
                    result = Some((dedicated, info.budget, info.current_usage, luid));
                }
                release(adapter3);
            }
            release(chosen);
        }
        release(factory);
        result
    }
}

/// Whole-adapter bytes resident in the card's dedicated segments (all
/// processes + driver), from `D3DKMTQueryStatistics`
/// (D3DKMT_QUERY_STATISTICS_SEGMENT). The x64 user-mode block is 808 bytes,
/// matching d3dkmthk.h (checked by the static assertions below).
#[cfg(windows)]
fn query_adapter_resident(luid: [u8; 8]) -> Option<(u64, u64)> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SegmentResult {
        commit_limit: u64,
        bytes_committed: u64,
        bytes_resident: u64,
        total_bytes_evicted: u64,
        allocs_committed: u32,
        allocs_resident: u32,
        aperture: u32,
        rest: [u8; 776 - 44],
    }
    #[repr(C)]
    struct QueryStatisticsBlock {
        ty: i32,
        adapter_luid: [u8; 8],
        process: [u8; 8],
        result: SegmentResult,
        segment_id: u32,
        tail: u32,
    }
    const _: () = assert!(std::mem::size_of::<QueryStatisticsBlock>() == 808);
    const _: () = assert!(std::mem::offset_of!(QueryStatisticsBlock, adapter_luid) == 4);
    const _: () = assert!(std::mem::offset_of!(QueryStatisticsBlock, result) == 24);
    const _: () = assert!(std::mem::offset_of!(QueryStatisticsBlock, segment_id) == 800);

    #[link(name = "gdi32")]
    extern "system" {
        fn D3DKMTQueryStatistics(p: *mut QueryStatisticsBlock) -> i32;
    }

    let mut resident = 0u64;
    let mut commit_limit = 0u64;
    let mut found = false;
    for segment_id in 0..16u32 {
        let mut block = QueryStatisticsBlock {
            ty: 3, // D3DKMT_QUERY_STATISTICS_SEGMENT
            adapter_luid: luid,
            process: [0u8; 8],
            result: SegmentResult {
                commit_limit: 0,
                bytes_committed: 0,
                bytes_resident: 0,
                total_bytes_evicted: 0,
                allocs_committed: 0,
                allocs_resident: 0,
                aperture: 0,
                rest: [0u8; 776 - 44],
            },
            segment_id,
            tail: 0,
        };
        let status = unsafe { D3DKMTQueryStatistics(&mut block) };
        if status < 0 {
            break;
        }
        let seg = &block.result;
        if seg.aperture != 0 || seg.commit_limit == 0 {
            continue;
        }
        resident = resident.saturating_add(seg.bytes_resident);
        commit_limit = commit_limit.saturating_add(seg.commit_limit);
        found = true;
    }
    if found {
        Some((resident, commit_limit))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn query_dxgi_probe() -> Option<(u64, u64, u64, [u8; 8])> {
    None
}

#[cfg(windows)]
pub fn query_dxgi_video_memory_full() -> Option<(u64, u64, u64)> {
    query_dxgi_probe().map(|(d, b, u, _)| (d, b, u))
}

#[cfg(not(windows))]
pub fn query_dxgi_video_memory() -> Option<(u64, u64)> {
    None
}

#[cfg(not(windows))]
pub fn query_dxgi_video_memory_full() -> Option<(u64, u64, u64)> {
    None
}

#[cfg(not(windows))]
fn query_adapter_resident(_luid: [u8; 8]) -> Option<(u64, u64)> {
    None
}

/// Result of the load-time VRAM budget decision, with the readings it was
/// derived from (logged once at load so the numbers are auditable).
pub struct BudgetPlan {
    pub bytes: u64,
    pub source: &'static str,
    pub detail: String,
}

/// Load-time VRAM budget.
///
/// `HAOMANA_VRAM_BUDGET_MB` is a **ceiling** (default 7000 MiB), not a hard
/// target: the budget is the smaller of that ceiling and what the card can
/// give this process without pushing the adapter into WDDM paging. Following
/// Aila's B570 budget:
///
///   other    = adapter_resident - own_usage   (DWM, browser, games, driver)
///   headroom = clamp(other + 1 GiB, 1.7 GiB, 3.2 GiB)   on cards < 12 GiB
///              1.4 GiB                                    otherwise
///   candidate = dedicated - other - headroom  (also capped by the WDDM
///               per-process budget)
///
/// Queries failing fall back to the old conservative fixed values.
pub fn effective_budget_plan() -> BudgetPlan {
    const MIB: u64 = 1024 * 1024;
    let m = |b: u64| b as f64 / MIB as f64;
    let ceiling_mb: u64 = std::env::var("HAOMANA_VRAM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb >= 1024)
        .unwrap_or(7000);
    let ceiling = ceiling_mb * MIB;
    if let Some((dedicated, budget, usage, luid)) = query_dxgi_probe() {
        if let Some((resident, _commit_limit)) = query_adapter_resident(luid) {
            if dedicated > 0 {
                let own = usage.min(resident);
                let other = resident.saturating_sub(own);
                let headroom = if dedicated < 12 * 1024 * MIB {
                    (other + 1024 * MIB).clamp(1700 * MIB, 3200 * MIB)
                } else {
                    1400 * MIB
                };
                let candidate = dedicated
                    .saturating_sub(other)
                    .saturating_sub(headroom)
                    .min(budget);
                let chosen = candidate.min(ceiling).max(1024 * MIB);
                return BudgetPlan {
                    bytes: chosen,
                    source: "dynamic",
                    detail: format!(
                        "adapter {:.0} MiB, resident {:.0} MiB, own {:.0} MiB, other {:.0} MiB, headroom {:.0} MiB, candidate {:.0} MiB, ceiling {:.0} MiB",
                        m(dedicated), m(resident), m(own), m(other), m(headroom), m(candidate), m(ceiling)
                    ),
                };
            }
        }
        // Adapter-wide reading unavailable: DXGI process budget only, with a
        // 384 MiB safety margin, still capped by the ceiling.
        let avail = budget.saturating_sub(usage).saturating_sub(384 * MIB);
        if avail >= 3072 * MIB {
            let chosen = avail.min(ceiling);
            return BudgetPlan {
                bytes: chosen,
                source: "dxgi",
                detail: format!(
                    "adapter resident query failed; dedicated {:.0} MiB, process budget {:.0} MiB, usage {:.0} MiB, avail {:.0} MiB, ceiling {:.0} MiB",
                    m(dedicated), m(budget), m(usage), m(avail), m(ceiling)
                ),
            };
        }
    }
    BudgetPlan {
        bytes: ceiling.min(6500 * MIB),
        source: "default",
        detail: format!("no DXGI info; ceiling {:.0} MiB, capped at 6500 MiB", m(ceiling)),
    }
}

/// Budget reported to the engine: `(budget_bytes, source)` where source is
/// `"dynamic"`, `"dxgi"` or `"default"`.
pub fn effective_budget() -> (u64, &'static str) {
    let p = effective_budget_plan();
    (p.bytes, p.source)
}
