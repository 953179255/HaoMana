//! Host telemetry for the web console: GPU utilization / clock (Level Zero
//! sysman), GPU temperature (D3DKMT adapter perf data, same source Strata
//! uses), VRAM (DXGI) and system CPU / RAM.
//!
//! Every probe is defensive: missing DLLs, missing symbols or failing calls
//! simply yield `null` fields so the console keeps working on machines where
//! a metric is not available (on Arc B570: power / fan / PCIe are not
//! exposed; temperature on Windows is only via D3DKMT).

use serde_json::{json, Value};

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn GetSystemTimes(
            idle: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GlobalMemoryStatusEx(buf: *mut MemStatusEx) -> i32;
        fn GetTickCount64() -> u64;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn as_u64(&self) -> u64 {
            ((self.high as u64) << 32) | self.low as u64
        }
    }

    #[repr(C)]
    struct MemStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn load_dll(name: &str) -> *mut c_void {
        let w = wide(name);
        LoadLibraryW(w.as_ptr())
    }
    unsafe fn proc_addr(module: *mut c_void, name: &str) -> *mut c_void {
        let mut b = name.as_bytes().to_vec();
        b.push(0);
        GetProcAddress(module, b.as_ptr())
    }

    // ---------------- system CPU / RAM ----------------

    pub fn cpu_times() -> Option<(u64, u64)> {
        unsafe {
            let mut idle = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
                return None;
            }
            // kernel time includes idle time.
            let total = kernel.as_u64() + user.as_u64();
            Some((total, idle.as_u64()))
        }
    }

    pub fn mem_info() -> (u64, u64) {
        unsafe {
            let mut m: MemStatusEx = std::mem::zeroed();
            m.dw_length = std::mem::size_of::<MemStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut m) == 0 {
                return (0, 0);
            }
            (m.ull_total_phys, m.ull_avail_phys)
        }
    }

    pub fn tick_ms() -> u64 {
        unsafe { GetTickCount64() }
    }

    // ---------------- D3DKMT temperature ----------------

    #[repr(C)]
    struct Luid {
        low: u32,
        high: i32,
    }
    #[repr(C)]
    struct OpenAdapterFromLuid {
        luid: Luid,
        adapter: u32,
    }
    #[repr(C)]
    struct QueryAdapterInfo {
        adapter: u32,
        kind: u32,
        info: *mut c_void,
        size: u32,
        pad: u32,
    }
    #[repr(C)]
    struct CloseAdapter {
        adapter: u32,
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn D3DKMTOpenAdapterFromLuid(open: *mut OpenAdapterFromLuid) -> u32;
        fn D3DKMTQueryAdapterInfo(q: *mut QueryAdapterInfo) -> u32;
        fn D3DKMTCloseAdapter(c: *mut CloseAdapter) -> u32;
    }

    /// Adapter handles opened lazily from the registry LUIDs (cached).
    fn adapter_handles() -> &'static Vec<u32> {
        use std::sync::OnceLock;
        static HANDLES: OnceLock<Vec<u32>> = OnceLock::new();
        HANDLES.get_or_init(|| {
            let mut handles = Vec::new();
            // Adapter LUIDs live in HKLM\SOFTWARE\Microsoft\DirectX\<adapter>\AdapterLuid.
            let root = std::process::Command::new("reg")
                .args(["query", r"HKLM\SOFTWARE\Microsoft\DirectX", "/s", "/v", "AdapterLuid"])
                .output();
            let Ok(root) = root else { return handles };
            let text = String::from_utf8_lossy(&root.stdout);
            for line in text.lines() {
                let line = line.trim();
                if !line.starts_with("AdapterLuid") {
                    continue;
                }
                let Some(hex) = line.split_whitespace().last() else { continue };
                let Ok(v) = u64::from_str_radix(hex.trim_start_matches("0x"), 16) else { continue };
                if v == 0 {
                    continue;
                }
                let luid = Luid {
                    low: v as u32,
                    high: (v >> 32) as u32 as i32,
                };
                unsafe {
                    let mut open = OpenAdapterFromLuid { luid, adapter: 0 };
                    if D3DKMTOpenAdapterFromLuid(&mut open) == 0 && open.adapter != 0 {
                        handles.push(open.adapter);
                    }
                }
            }
            handles
        })
    }

    /// Temperatures (deg C) of all adapters that answer KMTQAITYPE_ADAPTERPERFDATA.
    pub fn query_temperatures() -> Vec<f64> {
        let mut out = Vec::new();
        for &adapter in adapter_handles() {
            unsafe {
                let mut buf = [0u8; 64];
                let mut q = QueryAdapterInfo {
                    adapter,
                    kind: 62, // KMTQAITYPE_ADAPTERPERFDATA
                    info: buf.as_mut_ptr() as *mut c_void,
                    size: 64,
                    pad: 0,
                };
                if D3DKMTQueryAdapterInfo(&mut q) != 0 {
                    continue;
                }
                // D3DKMT_ADAPTER_PERFDATA.Temperature is at byte 56, deci-degC.
                let t = i32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]) as f64 / 10.0;
                if t > 0.0 && t < 150.0 {
                    out.push(t);
                }
            }
        }
        out
    }

    // ---------------- Level Zero sysman: utilization + frequency ----------------

    #[repr(C)]
    #[derive(Default)]
    struct EngineProps {
        stype: u32,
        _p0: u32,
        p_next: *mut c_void,
        group: i32,
        on_subdevice: u8,
        _p1: [u8; 3],
        subdevice_id: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct EngineStats {
        active: u64,
        timestamp: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct FreqProps {
        stype: u32,
        _p0: u32,
        p_next: *mut c_void,
        domain: i32,
        on_subdevice: u8,
        _p1: [u8; 3],
        subdevice_id: u32,
        can_control: u8,
        _p2: [u8; 3],
        throttle_supported: u8,
        _p3: [u8; 7],
        min: f64,
        max: f64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct FreqState {
        stype: u32,
        _p0: u32,
        p_next: *mut c_void,
        voltage: f64,
        request: f64,
        tdp: f64,
        efficient: f64,
        actual: f64,
        throttle_reasons: u32,
    }

    type FnZesInit = unsafe extern "system" fn(u32) -> i32;
    type FnZesDriverGet = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> i32;
    type FnZesDeviceGet =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type FnEnumEngines =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type FnEngineGetProps = unsafe extern "system" fn(*mut c_void, *mut EngineProps) -> i32;
    type FnEngineGetActivity = unsafe extern "system" fn(*mut c_void, *mut EngineStats) -> i32;
    type FnEnumFreq =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type FnFreqGetProps = unsafe extern "system" fn(*mut c_void, *mut FreqProps) -> i32;
    type FnFreqGetState = unsafe extern "system" fn(*mut c_void, *mut FreqState) -> i32;

    struct Sysman {
        _module: *mut c_void,
        device: *mut c_void,
        compute: Option<*mut c_void>,
        render: Option<*mut c_void>,
        freq: Option<*mut c_void>,
        get_activity: FnEngineGetActivity,
        get_freq_state: FnFreqGetState,
        last_activity: Option<(u64, u64, u64, u64)>, // (c_active, c_ts, r_active, r_ts)
        last_pct: Option<(f64, f64)>,
    }
    unsafe impl Send for Sysman {}

    static SYSMAN: std::sync::Mutex<Option<Sysman>> = std::sync::Mutex::new(None);

    unsafe fn init_sysman() -> Option<Sysman> {
        let module = load_dll("ze_loader.dll");
        if module.is_null() {
            return None;
        }
        unsafe fn sym<T: Copy>(module: *mut c_void, name: &str) -> Option<T> {
            let p = proc_addr(module, name);
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
            }
        }
        let zes_init: FnZesInit = sym(module, "zesInit")?;
        let driver_get: FnZesDriverGet = sym(module, "zesDriverGet")?;
        let device_get: FnZesDeviceGet = sym(module, "zesDeviceGet")?;
        let enum_engines: FnEnumEngines = sym(module, "zesDeviceEnumEngineGroups")?;
        let engine_props: FnEngineGetProps = sym(module, "zesEngineGetProperties")?;
        let engine_activity: FnEngineGetActivity = sym(module, "zesEngineGetActivity")?;
        let enum_freq: FnEnumFreq = sym(module, "zesDeviceEnumFrequencyDomains")?;
        let freq_props: FnFreqGetProps = sym(module, "zesFrequencyGetProperties")?;
        let freq_state: FnFreqGetState = sym(module, "zesFrequencyGetState")?;

        if zes_init(0) != 0 {
            return None;
        }
        let mut n_drv = 1u32;
        let mut drv: *mut c_void = std::ptr::null_mut();
        if driver_get(&mut n_drv, &mut drv) != 0 || drv.is_null() || n_drv == 0 {
            return None;
        }
        let mut n_dev = 8u32;
        let mut devs = [std::ptr::null_mut::<c_void>(); 8];
        if device_get(drv, &mut n_dev, devs.as_mut_ptr()) != 0 || n_dev == 0 {
            return None;
        }
        let device = devs[0];

        let mut n_eng = 32u32;
        let mut engs = [std::ptr::null_mut::<c_void>(); 32];
        let mut compute = None;
        let mut render = None;
        if enum_engines(device, &mut n_eng, engs.as_mut_ptr()) == 0 {
            for e in engs.iter().take(n_eng as usize) {
                let mut p = EngineProps::default();
                p.stype = 0x5; // ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES
                if engine_props(*e, &mut p) == 0 {
                    if p.group == 1 && compute.is_none() {
                        compute = Some(*e);
                    } else if p.group == 12 && render.is_none() {
                        render = Some(*e);
                    }
                }
            }
        }
        let mut n_freq = 16u32;
        let mut freqs = [std::ptr::null_mut::<c_void>(); 16];
        let mut freq = None;
        if enum_freq(device, &mut n_freq, freqs.as_mut_ptr()) == 0 {
            for f in freqs.iter().take(n_freq as usize) {
                let mut p = FreqProps::default();
                p.stype = 0x9; // ZES_STRUCTURE_TYPE_FREQ_PROPERTIES
                if freq_props(*f, &mut p) == 0 && p.domain == 0 {
                    freq = Some(*f);
                    break;
                }
            }
        }
        if compute.is_none() && render.is_none() && freq.is_none() {
            return None;
        }
        Some(Sysman {
            _module: module,
            device,
            compute,
            render,
            freq,
            get_activity: engine_activity,
            get_freq_state: freq_state,
            last_activity: None,
            last_pct: None,
        })
    }

    fn sysman_sample() -> (Option<f64>, Option<f64>, Option<u32>) {
        let mut guard = SYSMAN.lock().unwrap();
        if guard.is_none() {
            *guard = unsafe { init_sysman() };
        }
        let Some(sm) = guard.as_mut() else {
            return (None, None, None);
        };
        let read = |h: Option<*mut c_void>| -> Option<(u64, u64)> {
            let h = h?;
            let mut s = EngineStats::default();
            if unsafe { (sm.get_activity)(h, &mut s) } == 0 {
                Some((s.active, s.timestamp))
            } else {
                None
            }
        };
        let c = read(sm.compute);
        let r = read(sm.render);
        let mut pct_compute = None;
        let mut pct_render = None;
        if let (Some((ca, ct)), Some((ra, rt))) = (c, r) {
            let (mut out_c, mut out_r) = (None, None);
            if let Some((pa, pt, pra, prt)) = sm.last_activity {
                if ct > pt {
                    out_c = Some((ca.saturating_sub(pa)) as f64 / (ct - pt) as f64 * 100.0);
                }
                if rt > prt {
                    out_r = Some((ra.saturating_sub(pra)) as f64 / (rt - prt) as f64 * 100.0);
                }
            }
            sm.last_activity = Some((ca, ct, ra, rt));
            if out_c.is_some() || out_r.is_some() {
                sm.last_pct = Some((out_c.unwrap_or(0.0), out_r.unwrap_or(0.0)));
            }
            if let Some((c0, r0)) = sm.last_pct {
                pct_compute = Some(c0);
                pct_render = Some(r0);
            }
        }
        let mut mhz = None;
        if let Some(f) = sm.freq {
            let mut s = FreqState::default();
            s.stype = 0x1b; // ZES_STRUCTURE_TYPE_FREQ_STATE
            if unsafe { (sm.get_freq_state)(f, &mut s) } == 0 && s.actual > 0.0 {
                mhz = Some(s.actual.round() as u32);
            }
        }
        // Utilization shown is the busier of compute / render groups.
        let util = match (pct_compute, pct_render) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            _ => None,
        };
        (util, pct_render, mhz)
    }

    pub fn sample() -> Value {
        let (util, _render, mhz) = sysman_sample();
        let temps = query_temperatures();
        let temp = temps.iter().cloned().fold(None::<f64>, |a, b| Some(a.map_or(b, |x| x.max(b))));
        let (mut total, mut avail) = mem_info();
        if total == 0 {
            avail = 0;
        }
        let (cpu_pct, cpu_total_k) = {
            // CPU utilization needs two samples; keep a tiny history here.
            use std::sync::OnceLock;
            static PREV: OnceLock<std::sync::Mutex<Option<(u64, u64, u64)>>> = OnceLock::new();
            let m = PREV.get_or_init(|| std::sync::Mutex::new(None));
            let mut g = m.lock().unwrap();
            let now = cpu_times();
            let res = match (now, *g) {
                (Some((t, i)), Some((pt, pi, _))) => {
                    let dt = t.saturating_sub(pt);
                    let di = i.saturating_sub(pi);
                    let pct = if dt > 0 { (dt.saturating_sub(di)) as f64 / dt as f64 * 100.0 } else { 0.0 };
                    *g = Some((t, i, tick_ms()));
                    (Some(pct), t)
                }
                (Some((t, i)), None) => {
                    *g = Some((t, i, tick_ms()));
                    (None, t)
                }
                _ => (None, 0),
            };
            res
        };
        let ram_used = total.saturating_sub(avail);
        let vram = haomana_engine::vram::query_dxgi_video_memory_full();
        json!({
            "cpu_pct": cpu_pct,
            "cpu_total": cpu_total_k,
            "ram_total": total,
            "ram_used": ram_used,
            "gpu": {
                "util_pct": util,
                "temp_c": temp,
                "clock_mhz": mhz,
            },
            "vram": vram.map(|(total, budget, used)| json!({
                "total": total,
                "process_budget": budget,
                "used": used,
            })).unwrap_or(Value::Null),
        })
    }
}

/// Non-loopback IPv4 addresses of this machine (primary outbound interface
/// first), used to show a copyable LAN URL in the console.
pub fn lan_ips() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                if let std::net::IpAddr::V4(v4) = addr.ip() {
                    if !v4.is_loopback() {
                        out.push(v4.to_string());
                    }
                }
            }
        }
    }
    out
}

/// Snapshot of host metrics for `/api/telemetry`.
pub fn host_sample() -> Value {
    #[cfg(windows)]
    {
        win::sample()
    }
    #[cfg(not(windows))]
    {
        json!({"cpu_pct": null, "ram_total": 0, "ram_used": 0,
               "gpu": {"util_pct": null, "temp_c": null, "clock_mhz": null}, "vram": null})
    }
}
