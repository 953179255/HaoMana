//! Rust loader for the SYCL/ESIMD kernel DLL (`kernels/prebuilt/haomana_kernels.dll`).
//!
//! The DLL is built by `kernels/build_sycl.bat` (icx-cl -fsycl targeting
//! bmg_g21) and exposes the flat C ABI of `kernels/sycl/hm_sycl.h`. This
//! module resolves the entry points with `LoadLibraryA`/`GetProcAddress` (the
//! oneAPI runtime DLLs are loaded on demand, so the engine keeps running
//! without oneAPI installed when the SYCL path is unused).
//!
//! Phase 0: session/init + probe kernel only. Phase 1 adds the dense GEMV
//! wrappers on top of the same handle.

#![cfg(windows)]

use haomana_kernels::{KernelError, Result};
use std::ffi::c_void;
use std::sync::OnceLock;

const ABI_VERSION: i32 = 1;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetLastError() -> u32;
}

fn load_library(path: &std::path::Path) -> *mut c_void {
    use std::os::windows::ffi::OsStrExt;
    let mut w: Vec<u16> = path.as_os_str().encode_wide().collect();
    w.push(0);
    unsafe { LoadLibraryW(w.as_ptr()) }
}

#[repr(C)]
struct InitDesc {
    ze_context: u64,
    ze_device: u64,
    ze_cmdlist: u64,
    flags: u32,
    _pad: u32,
}

type FnVersion = unsafe extern "C" fn() -> i32;
type FnInit = unsafe extern "C" fn(*const InitDesc) -> i32;
type FnShutdown = unsafe extern "C" fn() -> i32;
type FnIsReady = unsafe extern "C" fn() -> i32;
type FnLastError = unsafe extern "C" fn() -> *const u8;
type FnSync = unsafe extern "C" fn() -> i32;
type FnMallocDevice = unsafe extern "C" fn(u64, *mut u64) -> i32;
type FnFree = unsafe extern "C" fn(u64) -> i32;
type FnCopyH2d = unsafe extern "C" fn(u64, *const c_void, u64) -> i32;
type FnCopyD2h = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;
type FnProbeAxpy = unsafe extern "C" fn(u64, u64, u32, f32, f32) -> i32;

pub struct SyclLib {
    _module: *mut c_void,
    version: FnVersion,
    init: FnInit,
    shutdown: FnShutdown,
    is_ready: FnIsReady,
    last_error: FnLastError,
    sync: FnSync,
    malloc_device: FnMallocDevice,
    free_dev: FnFree,
    copy_h2d: FnCopyH2d,
    copy_d2h: FnCopyD2h,
    probe_axpy: FnProbeAxpy,
}

unsafe impl Send for SyclLib {}
unsafe impl Sync for SyclLib {}

fn exe_dir() -> Option<std::path::PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

/// Candidate DLL locations, in load order.
fn dll_candidates() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("HAOMANA_SYCL_DLL") {
        v.push(std::path::PathBuf::from(p));
    }
    let names = ["haomana_kernels.dll"];
    if let Some(d) = exe_dir() {
        for n in &names {
            v.push(d.join(n));
        }
        // engine/target/release/examples/<exe> -> engine/kernels/prebuilt
        let mut anc = d.as_path();
        for _ in 0..4 {
            if let Some(p) = anc.parent() {
                anc = p;
                for n in &names {
                    v.push(anc.join("kernels").join("prebuilt").join(n));
                }
                if anc.join("Cargo.toml").exists() {
                    break;
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for n in &names {
            v.push(cwd.join("engine").join("kernels").join("prebuilt").join(n));
            v.push(cwd.join("kernels").join("prebuilt").join(n));
            v.push(cwd.join("prebuilt").join(n));
        }
    }
    v
}

/// Make the oneAPI SYCL runtime DLLs resolvable before loading the kernel DLL.
/// The DLL links sycl9.dll; oneAPI's bin directory is often not on PATH when
/// the engine is started from a plain shell.
fn preload_oneapi_runtime() {
    let roots: Vec<String> = std::env::var("ONEAPI_ROOT").into_iter().collect();
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    for r in &roots {
        dirs.push(std::path::PathBuf::from(r).join("2026.2").join("bin"));
        dirs.push(std::path::PathBuf::from(r).join("latest").join("bin"));
    }
    dirs.push(std::path::PathBuf::from(r"E:\oneAPI\2026.2\bin"));
    // sycl9.dll resolves its dependencies (libmmd, ur_win_proxy_loader, ...)
    // through PATH, so prepend the oneAPI bin directory to the process PATH and
    // preload the chain in dependency order.
    for d in dirs {
        if !d.join("sycl9.dll").exists() {
            continue;
        }
        let dir_str = d.to_string_lossy().to_string();
        let cur = std::env::var("PATH").unwrap_or_default();
        if !cur.split(';').any(|p| p.eq_ignore_ascii_case(&dir_str)) {
            std::env::set_var("PATH", format!("{dir_str};{cur}"));
        }
        for n in [
            "libmmd.dll",
            "ur_win_proxy_loader.dll",
            "ur_loader_shared.dll",
            "UMF.dll",
            "ur_adapter_level_zero.dll",
            "sycl9.dll",
        ] {
            let p = d.join(n);
            if p.exists() {
                let h = load_library(&p);
                if std::env::var_os("HAOMANA_SYCL_DEBUG").is_some() {
                    eprintln!("[sycl] preload {} -> {}", p.display(), if h.is_null() { format!("FAIL err={}", unsafe { GetLastError() }) } else { "ok".into() });
                }
            }
        }
        break;
    }
}

unsafe fn sym<T: Copy>(module: *mut c_void, name: &str) -> Result<T> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    let p = GetProcAddress(module, bytes.as_ptr());
    if p.is_null() {
        return Err(KernelError::Backend(format!("haomana_kernels.dll is missing symbol {name}")));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

impl SyclLib {
    /// Load the DLL (does not initialize a queue yet). Cached per process.
    pub fn open() -> Result<&'static SyclLib> {
        static LIB: OnceLock<std::result::Result<SyclLib, String>> = OnceLock::new();
        let r = LIB.get_or_init(|| {
            preload_oneapi_runtime();
            let mut last = String::new();
            for cand in dll_candidates() {
                if !cand.exists() {
                    continue;
                }
                let module = load_library(&cand);
                if module.is_null() {
                    let err = unsafe { GetLastError() };
                    last = format!("LoadLibraryA failed for {} (GetLastError={err})", cand.display());
                    continue;
                }
                let lib = (|| -> Result<SyclLib> {
                    unsafe {
                        let version = sym::<FnVersion>(module, "hm_sycl_version")?;
                        let v = version();
                        if v != ABI_VERSION {
                            return Err(KernelError::Backend(format!(
                                "haomana_kernels.dll ABI {v} != expected {ABI_VERSION}"
                            )));
                        }
                        let lib = SyclLib {
                            _module: module,
                            version,
                            init: sym(module, "hm_sycl_init")?,
                            shutdown: sym(module, "hm_sycl_shutdown")?,
                            is_ready: sym(module, "hm_sycl_is_ready")?,
                            last_error: sym(module, "hm_sycl_last_error")?,
                            sync: sym(module, "hm_sycl_sync")?,
                            malloc_device: sym(module, "hm_sycl_malloc_device")?,
                            free_dev: sym(module, "hm_sycl_free")?,
                            copy_h2d: sym(module, "hm_sycl_copy_h2d")?,
                            copy_d2h: sym(module, "hm_sycl_copy_d2h")?,
                            probe_axpy: sym(module, "hm_sycl_probe_axpy")?,
                        };
                        Ok(lib)
                    }
                })();
                match lib {
                    Ok(l) => return Ok(l),
                    Err(e) => {
                        unsafe { FreeLibrary(module) };
                        last = e.to_string();
                    }
                }
            }
            Err(if last.is_empty() {
                "haomana_kernels.dll not found (build with engine/kernels/build_sycl.bat or set HAOMANA_SYCL_DLL)".into()
            } else {
                last
            })
        });
        match r {
            Ok(l) => Ok(l),
            Err(e) => Err(KernelError::Backend(e.clone())),
        }
    }

    fn err_msg(&self) -> String {
        unsafe {
            let p = (self.last_error)();
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p as *const std::ffi::c_char)
                    .to_string_lossy()
                    .into_owned()
            }
        }
    }

    fn check(&self, rc: i32, what: &str) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(KernelError::Backend(format!("{what} failed: rc={rc} ({})", self.err_msg())))
        }
    }

    /// Initialize the DLL's queue. `handles = None` creates a standalone
    /// default-device queue; `Some((ctx, dev, cmdlist))` shares the host L0
    /// backend's context/device (USM pointers stay valid). The SYCL queue is a
    /// separate in-order stream: call `sync()` before/after mixing with host L0
    /// commands (the command list handle is reserved/ignored).
    pub fn init(&self, handles: Option<(u64, u64, u64)>) -> Result<()> {
        let (ze_context, ze_device, ze_cmdlist) = handles.unwrap_or((0, 0, 0));
        let desc = InitDesc { ze_context, ze_device, ze_cmdlist, flags: 0, _pad: 0 };
        let rc = unsafe { (self.init)(&desc) };
        self.check(rc, "hm_sycl_init")
    }

    pub fn shutdown(&self) -> Result<()> {
        let rc = unsafe { (self.shutdown)() };
        self.check(rc, "hm_sycl_shutdown")
    }

    pub fn is_ready(&self) -> bool {
        unsafe { (self.is_ready)() != 0 }
    }

    pub fn version(&self) -> i32 {
        unsafe { (self.version)() }
    }

    pub fn sync(&self) -> Result<()> {
        let rc = unsafe { (self.sync)() };
        self.check(rc, "hm_sycl_sync")
    }

    pub fn malloc_device(&self, bytes: u64) -> Result<u64> {
        let mut p = 0u64;
        let rc = unsafe { (self.malloc_device)(bytes, &mut p) };
        self.check(rc, "hm_sycl_malloc_device")?;
        Ok(p)
    }

    pub fn free_device(&self, ptr: u64) -> Result<()> {
        let rc = unsafe { (self.free_dev)(ptr) };
        self.check(rc, "hm_sycl_free")
    }

    pub fn copy_h2d(&self, dst: u64, src: &[u8]) -> Result<()> {
        let rc = unsafe { (self.copy_h2d)(dst, src.as_ptr() as *const c_void, src.len() as u64) };
        self.check(rc, "hm_sycl_copy_h2d")
    }

    pub fn copy_d2h(&self, dst: &mut [u8], src: u64) -> Result<()> {
        let rc = unsafe { (self.copy_d2h)(dst.as_mut_ptr() as *mut c_void, src, dst.len() as u64) };
        self.check(rc, "hm_sycl_copy_d2h")
    }

    /// Phase 0 probe kernel: y[i] = a*x[i] + b on f32 USM buffers.
    pub fn probe_axpy(&self, y: u64, x: u64, n: u32, a: f32, b: f32) -> Result<()> {
        let rc = unsafe { (self.probe_axpy)(y, x, n, a, b) };
        self.check(rc, "hm_sycl_probe_axpy")
    }
}

/// Convenience: load the DLL and attach it to a host L0 backend's context/device.
pub fn attach(backend: &crate::L0Backend) -> Result<&'static SyclLib> {
    let lib = SyclLib::open()?;
    if !lib.is_ready() {
        let (ctx, dev, cmd) = backend.native_handles();
        lib.init(Some((ctx, dev, cmd)))?;
    }
    Ok(lib)
}
