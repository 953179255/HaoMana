//! Plan A backend: Rust host + Level Zero (`ze_loader.dll`) + AOT kernels.
//!
//! T1 (A0 POC): dynamically resolves the Level Zero C functions from
//! `ze_loader.dll` (no import lib, no oneAPI runtime), loads the offline
//! compiled native kernel binary (`ocloc compile -device bmg_g21`), allocates
//! USM device + pinned host memory (`zeMemAllocHost`), launches kernels,
//! copies results back and reads device timestamps.
//!
//! Only the small subset of entry points needed so far is declared; struct
//! layouts follow the Level Zero C API (ze_api.h).

use haomana_kernels::{DeviceInfo, KernelBackend, KernelError, Result};

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::Mutex;

    /// Offline-compiled native binary (Xe2 / bmg_g21), see kernels/build_kernels.bat.
    const GEMV_BIN: &[u8] = include_bytes!("../../../kernels/prebuilt/gemv_bf16_bmg.bin");

    pub type ZeResult = u32;
    const ZE_SUCCESS: ZeResult = 0;

    const STYPE_DEVICE_PROPERTIES: u32 = 0x3;
    const STYPE_CONTEXT_DESC: u32 = 0xd;
    const STYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
    const STYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
    const STYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
    const STYPE_MODULE_DESC: u32 = 0x1b;
    const STYPE_KERNEL_DESC: u32 = 0x1d;
    const MODULE_FORMAT_NATIVE: u32 = 1;
    const DEVICE_TYPE_GPU: u32 = 1;
    const INIT_GPU: u32 = 1;

    #[repr(C)]
    pub struct ZeContextDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
    }
    #[repr(C)]
    pub struct ZeCommandQueueDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub ordinal: u32,
        pub index: u32,
        pub flags: u32,
        pub mode: u32,
        pub priority: u32,
    }
    #[repr(C)]
    pub struct ZeDeviceMemAllocDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
        pub ordinal: u32,
    }
    #[repr(C)]
    pub struct ZeHostMemAllocDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
    }
    #[repr(C)]
    pub struct ZeModuleDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub format: u32,
        pub input_size: usize,
        pub input_module: *const u8,
        pub build_flags: *const u8,
        pub constants: *const c_void,
    }
    #[repr(C)]
    pub struct ZeKernelDesc {
        pub stype: u32,
        pub p_next: *const c_void,
        pub flags: u32,
        pub kernel_name: *const u8,
    }
    #[repr(C)]
    pub struct ZeGroupCount {
        pub x: u32,
        pub y: u32,
        pub z: u32,
    }
    /// Deprecated 1.x `ze_device_properties_t` layout (same as the 181-line probe).
    #[repr(C)]
    pub struct ZeDeviceProperties {
        pub stype: u32,
        pub p_next: *mut c_void,
        pub dev_type: u32,
        pub vendor_id: u32,
        pub device_id: u32,
        pub flags: u32,
        pub subdevice_id: u32,
        pub core_clock_rate: u32,
        pub max_mem_alloc_size: u64,
        pub max_hardware_contexts: u32,
        pub max_command_queue_priority: u32,
        pub num_threads_per_eu: u32,
        pub physical_eu_simd_width: u32,
        pub num_eus_per_subslice: u32,
        pub num_subslices_per_slice: u32,
        pub num_slices: u32,
        pub timer_resolution: u64,
        pub timestamp_valid_bits: u32,
        pub kernel_timestamp_valid_bits: u32,
        pub uuid: [u8; 16],
        pub name: [u8; 256],
    }
    impl Default for ZeDeviceProperties {
        fn default() -> Self {
            // all-zero is a valid starting state; stype is set by the caller
            unsafe { std::mem::zeroed() }
        }
    }

    type FnInit = unsafe extern "system" fn(u32) -> ZeResult;
    type FnDriverGet = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> ZeResult;
    type FnDeviceGet = unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> ZeResult;
    type FnDeviceGetProps = unsafe extern "system" fn(*mut c_void, *mut ZeDeviceProperties) -> ZeResult;
    type FnContextCreate = unsafe extern "system" fn(*mut c_void, *const ZeContextDesc, *mut *mut c_void) -> ZeResult;
    type FnCmdListCreateImmediate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeCommandQueueDesc, *mut *mut c_void) -> ZeResult;
    type FnAppendMemCopy =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, usize, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendLaunch =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeGroupCount, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnAppendTimestamp =
        unsafe extern "system" fn(*mut c_void, *mut u64, *mut c_void, u32, *mut *mut c_void) -> ZeResult;
    type FnHostSync = unsafe extern "system" fn(*mut c_void, u64) -> ZeResult;
    type FnMemAllocDevice =
        unsafe extern "system" fn(*mut c_void, *const ZeDeviceMemAllocDesc, usize, usize, *mut c_void, *mut *mut c_void) -> ZeResult;
    type FnMemAllocHost =
        unsafe extern "system" fn(*mut c_void, *const ZeHostMemAllocDesc, usize, usize, *mut *mut c_void) -> ZeResult;
    type FnMemFree = unsafe extern "system" fn(*mut c_void, *mut c_void) -> ZeResult;
    type FnModuleCreate =
        unsafe extern "system" fn(*mut c_void, *mut c_void, *const ZeModuleDesc, *mut *mut c_void, *mut *mut c_void) -> ZeResult;
    type FnLogGetString = unsafe extern "system" fn(*mut c_void, *mut usize, *mut u8) -> ZeResult;
    type FnDestroy = unsafe extern "system" fn(*mut c_void) -> ZeResult;
    type FnKernelCreate = unsafe extern "system" fn(*mut c_void, *const ZeKernelDesc, *mut *mut c_void) -> ZeResult;
    type FnKernelSetGroupSize = unsafe extern "system" fn(*mut c_void, u32, u32, u32) -> ZeResult;
    type FnKernelSetArg = unsafe extern "system" fn(*mut c_void, u32, usize, *const c_void) -> ZeResult;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    struct Fns {
        init: FnInit,
        driver_get: FnDriverGet,
        device_get: FnDeviceGet,
        device_get_props: FnDeviceGetProps,
        context_create: FnContextCreate,
        cmdlist_create_immediate: FnCmdListCreateImmediate,
        append_mem_copy: FnAppendMemCopy,
        append_launch: FnAppendLaunch,
        append_timestamp: FnAppendTimestamp,
        host_sync: FnHostSync,
        mem_alloc_device: FnMemAllocDevice,
        mem_alloc_host: FnMemAllocHost,
        mem_free: FnMemFree,
        module_create: FnModuleCreate,
        log_get_string: FnLogGetString,
        log_destroy: FnDestroy,
        kernel_create: FnKernelCreate,
        kernel_set_group_size: FnKernelSetGroupSize,
        kernel_set_arg: FnKernelSetArg,
        kernel_destroy: FnDestroy,
        module_destroy: FnDestroy,
        cmdlist_destroy: FnDestroy,
        context_destroy: FnDestroy,
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &[u8]) -> std::result::Result<T, KernelError> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            return Err(KernelError::Backend(format!(
                "ze_loader.dll is missing symbol {}",
                String::from_utf8_lossy(&name[..name.len() - 1])
            )));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }

    fn check(r: ZeResult, what: &str) -> Result<()> {
        if r == ZE_SUCCESS {
            Ok(())
        } else {
            Err(KernelError::Backend(format!("{what} failed: 0x{r:08x}")))
        }
    }

    fn c_name(bytes: &[u8]) -> String {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).to_string()
    }

    pub struct L0Backend {
        lib: *mut c_void,
        f: Fns,
        driver: *mut c_void,
        device: *mut c_void,
        ctx: *mut c_void,
        cmd: *mut c_void,
        module: *mut c_void,
        kernel: *mut c_void,
        ts_slot: Mutex<u64>,
        info: DeviceInfo,
        props: ZeDeviceProperties,
    }
    unsafe impl Send for L0Backend {}
    unsafe impl Sync for L0Backend {}

    impl L0Backend {
        pub fn new() -> Result<Self> {
            unsafe {
                let lib = LoadLibraryA(b"ze_loader.dll\0".as_ptr());
                if lib.is_null() {
                    return Err(KernelError::Backend("cannot load ze_loader.dll".into()));
                }
                let f = Fns {
                    init: sym(lib, b"zeInit\0")?,
                    driver_get: sym(lib, b"zeDriverGet\0")?,
                    device_get: sym(lib, b"zeDeviceGet\0")?,
                    device_get_props: sym(lib, b"zeDeviceGetProperties\0")?,
                    context_create: sym(lib, b"zeContextCreate\0")?,
                    cmdlist_create_immediate: sym(lib, b"zeCommandListCreateImmediate\0")?,
                    append_mem_copy: sym(lib, b"zeCommandListAppendMemoryCopy\0")?,
                    append_launch: sym(lib, b"zeCommandListAppendLaunchKernel\0")?,
                    append_timestamp: sym(lib, b"zeCommandListAppendWriteGlobalTimestamp\0")?,
                    host_sync: sym(lib, b"zeCommandListHostSynchronize\0")?,
                    mem_alloc_device: sym(lib, b"zeMemAllocDevice\0")?,
                    mem_alloc_host: sym(lib, b"zeMemAllocHost\0")?,
                    mem_free: sym(lib, b"zeMemFree\0")?,
                    module_create: sym(lib, b"zeModuleCreate\0")?,
                    log_get_string: sym(lib, b"zeModuleBuildLogGetString\0")?,
                    log_destroy: sym(lib, b"zeModuleBuildLogDestroy\0")?,
                    kernel_create: sym(lib, b"zeKernelCreate\0")?,
                    kernel_set_group_size: sym(lib, b"zeKernelSetGroupSize\0")?,
                    kernel_set_arg: sym(lib, b"zeKernelSetArgumentValue\0")?,
                    kernel_destroy: sym(lib, b"zeKernelDestroy\0")?,
                    module_destroy: sym(lib, b"zeModuleDestroy\0")?,
                    cmdlist_destroy: sym(lib, b"zeCommandListDestroy\0")?,
                    context_destroy: sym(lib, b"zeContextDestroy\0")?,
                };
                check((f.init)(INIT_GPU), "zeInit")?;

                let mut n = 0u32;
                check((f.driver_get)(&mut n, std::ptr::null_mut()), "zeDriverGet(count)")?;
                if n == 0 {
                    return Err(KernelError::Backend("no Level Zero driver".into()));
                }
                let mut drivers = vec![std::ptr::null_mut::<c_void>(); n as usize];
                check((f.driver_get)(&mut n, drivers.as_mut_ptr()), "zeDriverGet")?;
                let driver = drivers[0];

                let mut nd = 0u32;
                check((f.device_get)(driver, &mut nd, std::ptr::null_mut()), "zeDeviceGet(count)")?;
                if nd == 0 {
                    return Err(KernelError::Backend("no Level Zero device".into()));
                }
                let mut devs = vec![std::ptr::null_mut::<c_void>(); nd as usize];
                check((f.device_get)(driver, &mut nd, devs.as_mut_ptr()), "zeDeviceGet")?;

                let mut chosen: Option<(*mut c_void, ZeDeviceProperties)> = None;
                for d in devs {
                    let mut props = ZeDeviceProperties::default();
                    props.stype = STYPE_DEVICE_PROPERTIES;
                    let r = (f.device_get_props)(d, &mut props);
                    if r == ZE_SUCCESS && props.dev_type == DEVICE_TYPE_GPU {
                        chosen = Some((d, props));
                        break;
                    }
                }
                let (device, props) = chosen
                    .ok_or_else(|| KernelError::Backend("no GPU device via Level Zero".into()))?;

                let cdesc = ZeContextDesc {
                    stype: STYPE_CONTEXT_DESC,
                    p_next: std::ptr::null(),
                    flags: 0,
                };
                let mut ctx: *mut c_void = std::ptr::null_mut();
                check((f.context_create)(driver, &cdesc, &mut ctx), "zeContextCreate")?;

                let qdesc = ZeCommandQueueDesc {
                    stype: STYPE_COMMAND_QUEUE_DESC,
                    p_next: std::ptr::null(),
                    ordinal: 0,
                    index: 0,
                    flags: 0,
                    mode: 0, // default
                    priority: 0,
                };
                let mut cmd: *mut c_void = std::ptr::null_mut();
                check(
                    (f.cmdlist_create_immediate)(ctx, device, &qdesc, &mut cmd),
                    "zeCommandListCreateImmediate",
                )?;

                // Load the AOT native module (ocloc output).
                let mdesc = ZeModuleDesc {
                    stype: STYPE_MODULE_DESC,
                    p_next: std::ptr::null(),
                    format: MODULE_FORMAT_NATIVE,
                    input_size: GEMV_BIN.len(),
                    input_module: GEMV_BIN.as_ptr(),
                    build_flags: b"\0".as_ptr(),
                    constants: std::ptr::null(),
                };
                let mut module: *mut c_void = std::ptr::null_mut();
                let mut log: *mut c_void = std::ptr::null_mut();
                let mr = (f.module_create)(ctx, device, &mdesc, &mut module, &mut log);
                if mr != ZE_SUCCESS {
                    let mut msg = format!("zeModuleCreate failed: 0x{mr:08x}");
                    if !log.is_null() {
                        let mut len = 0usize;
                        if (f.log_get_string)(log, &mut len, std::ptr::null_mut()) == ZE_SUCCESS && len > 0 {
                            let mut buf = vec![0u8; len + 1];
                            (f.log_get_string)(log, &mut len, buf.as_mut_ptr());
                            msg.push_str(&format!("; build log: {}", c_name(&buf)));
                        }
                        (f.log_destroy)(log);
                    }
                    return Err(KernelError::Backend(msg));
                }

                let kdesc = ZeKernelDesc {
                    stype: STYPE_KERNEL_DESC,
                    p_next: std::ptr::null(),
                    flags: 0,
                    kernel_name: b"haomana_gemv_bf16\0".as_ptr(),
                };
                let mut kernel: *mut c_void = std::ptr::null_mut();
                check((f.kernel_create)(module, &kdesc, &mut kernel), "zeKernelCreate(haomana_gemv_bf16)")?;
                check((f.kernel_set_group_size)(kernel, 64, 1, 1), "zeKernelSetGroupSize")?;

                let mut ts_ptr: *mut c_void = std::ptr::null_mut();
                let hdesc = ZeHostMemAllocDesc {
                    stype: STYPE_HOST_MEM_ALLOC_DESC,
                    p_next: std::ptr::null(),
                    flags: 1, // BIAS_CACHED
                };
                check((f.mem_alloc_host)(ctx, &hdesc, 64, 64, &mut ts_ptr), "zeMemAllocHost(ts)")?;

                let info = DeviceInfo {
                    name: c_name(&props.name),
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    vram_bytes: 0, // total VRAM query lands with the memory work in T4
                };
                Ok(L0Backend {
                    lib,
                    f,
                    driver,
                    device,
                    ctx,
                    cmd,
                    module,
                    kernel,
                    ts_slot: Mutex::new(ts_ptr as u64),
                    info,
                    props,
                })
            }
        }

        pub fn timer_resolution(&self) -> u64 {
            self.props.timer_resolution
        }
        pub fn timestamp_valid_bits(&self) -> u32 {
            self.props.timestamp_valid_bits
        }
        pub fn max_mem_alloc_size(&self) -> u64 {
            self.props.max_mem_alloc_size
        }
        pub fn core_clock_rate(&self) -> u32 {
            self.props.core_clock_rate
        }

        /// Pinned host allocation with an explicit `ze_host_mem_alloc_flags_t` (for bandwidth experiments).
        pub fn alloc_host_pinned_flags(&self, bytes: usize, flags: u32) -> Result<u64> {
            let desc = ZeHostMemAllocDesc {
                stype: STYPE_HOST_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags,
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_host)(self.ctx, &desc, bytes.max(1), 64, &mut p) },
                "zeMemAllocHost(flags)",
            )?;
            Ok(p as u64)
        }

        pub fn sync_inner(&self) -> Result<()> {
            check(unsafe { (self.f.host_sync)(self.cmd, u64::MAX) }, "zeCommandListHostSynchronize")
        }

        /// Append a device global-timestamp write into `slot` (host-pinned device-addressable u64).
        pub fn append_timestamp(&self, slot: u64) -> Result<()> {
            check(
                unsafe {
                    (self.f.append_timestamp)(
                        self.cmd,
                        slot as *mut u64,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendWriteGlobalTimestamp",
            )
        }

        pub fn launch_gemv_async(&self, y: u64, x: u64, w: u64, n: u32, k: u32) -> Result<()> {
            unsafe {
                let yv = y;
                let xv = x;
                let wv = w;
                check((self.f.kernel_set_arg)(self.kernel, 0, 8, &yv as *const u64 as *const c_void), "set arg 0")?;
                check((self.f.kernel_set_arg)(self.kernel, 1, 8, &xv as *const u64 as *const c_void), "set arg 1")?;
                check((self.f.kernel_set_arg)(self.kernel, 2, 8, &wv as *const u64 as *const c_void), "set arg 2")?;
                check((self.f.kernel_set_arg)(self.kernel, 3, 4, &n as *const u32 as *const c_void), "set arg 3")?;
                check((self.f.kernel_set_arg)(self.kernel, 4, 4, &k as *const u32 as *const c_void), "set arg 4")?;
                let groups = ZeGroupCount { x: n, y: 1, z: 1 };
                check(
                    (self.f.append_launch)(
                        self.cmd,
                        self.kernel,
                        &groups,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    ),
                    "zeCommandListAppendLaunchKernel",
                )
            }
        }
    }

    impl Drop for L0Backend {
        fn drop(&mut self) {
            unsafe {
                if let Ok(slot) = self.ts_slot.lock() {
                    if *slot != 0 {
                        (self.f.mem_free)(self.ctx, *slot as *mut c_void);
                    }
                }
                if !self.kernel.is_null() {
                    (self.f.kernel_destroy)(self.kernel);
                }
                if !self.module.is_null() {
                    (self.f.module_destroy)(self.module);
                }
                if !self.cmd.is_null() {
                    (self.f.cmdlist_destroy)(self.cmd);
                }
                if !self.ctx.is_null() {
                    (self.f.context_destroy)(self.ctx);
                }
                let _ = self.driver;
                let _ = self.device;
                if !self.lib.is_null() {
                    FreeLibrary(self.lib);
                }
            }
        }
    }

    impl KernelBackend for L0Backend {
        fn name(&self) -> &'static str {
            "l0"
        }

        fn device_info(&self) -> Result<DeviceInfo> {
            Ok(self.info.clone())
        }

        fn alloc_device(&self, bytes: usize) -> Result<u64> {
            let desc = ZeDeviceMemAllocDesc {
                stype: STYPE_DEVICE_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags: 0,
                ordinal: 0,
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_device)(self.ctx, &desc, bytes.max(1), 64, self.device, &mut p) },
                "zeMemAllocDevice",
            )?;
            Ok(p as u64)
        }

        fn alloc_host_pinned(&self, bytes: usize) -> Result<u64> {
            let desc = ZeHostMemAllocDesc {
                stype: STYPE_HOST_MEM_ALLOC_DESC,
                p_next: std::ptr::null(),
                flags: 1, // ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED
            };
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (self.f.mem_alloc_host)(self.ctx, &desc, bytes.max(1), 64, &mut p) },
                "zeMemAllocHost",
            )?;
            Ok(p as u64)
        }

        fn free(&self, ptr: u64) -> Result<()> {
            check(unsafe { (self.f.mem_free)(self.ctx, ptr as *mut c_void) }, "zeMemFree")
        }

        fn copy_h2d(&self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<()> {
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.cmd,
                        dst_device as *mut c_void,
                        src_host as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(h2d)",
            )?;
            self.sync_inner()
        }

        fn copy_d2h(&self, dst_host: *mut u8, src_device: u64, bytes: usize) -> Result<()> {
            check(
                unsafe {
                    (self.f.append_mem_copy)(
                        self.cmd,
                        dst_host as *mut c_void,
                        src_device as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    )
                },
                "zeCommandListAppendMemoryCopy(d2h)",
            )?;
            self.sync_inner()
        }

        fn gemv_bf16(&self, y: u64, x: u64, w: u64, n: u32, k: u32) -> Result<()> {
            self.launch_gemv_async(y, x, w, n, k)?;
            self.sync_inner()
        }

        fn synchronize(&self) -> Result<()> {
            self.sync_inner()
        }

        fn timestamp(&self) -> Result<u64> {
            let slot = *self.ts_slot.lock().unwrap();
            self.append_timestamp(slot)?;
            self.sync_inner()?;
            Ok(unsafe { *(slot as *const u64) })
        }
    }
}

#[cfg(windows)]
pub use imp::{L0Backend, ZeDeviceProperties};

#[cfg(not(windows))]
pub struct L0Backend;
#[cfg(not(windows))]
impl L0Backend {
    pub fn new() -> Result<Self> {
        Err(KernelError::Backend("Level Zero backend is Windows-only for now".into()))
    }
}
