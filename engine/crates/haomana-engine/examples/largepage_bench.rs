//! Check Windows large-page availability and measure streaming read bandwidth
//! of a 2 MiB large-page anon pool vs 4 KiB anon buffer vs the GGUF mmap.
use rayon::prelude::*;
use std::time::Instant;

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    #[repr(C)]
    pub struct Luid { pub low: u32, pub high: i32 }
    #[repr(C)]
    pub struct TokenPrivileges { pub count: u32, pub luid: Luid, pub attr: u32 }
    #[repr(C)]
    pub struct MemStatusEx {
        pub len: u32, pub mem_load: u32, pub phys_total: u64, pub phys_avail: u64,
        pub page_file_total: u64, pub page_file_avail: u64, pub virt_total: u64,
        pub virt_avail: u64, pub extended: u64,
    }
    #[link(name = "advapi32")]
    extern "system" {
        pub fn OpenProcessToken(proc: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        pub fn LookupPrivilegeValueW(sys: *const u16, name: *const u16, luid: *mut Luid) -> i32;
        pub fn AdjustTokenPrivileges(token: *mut c_void, disable: i32, new: *const TokenPrivileges, len: u32, prev: *mut c_void, ret: *mut u32) -> i32;
    }
    extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetLargePageMinimum() -> usize;
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, typ: u32, prot: u32) -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, typ: u32) -> i32;
        pub fn GlobalMemoryStatusEx(m: *mut MemStatusEx) -> i32;
    }
    pub fn large_pages_available() -> bool {
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        unsafe {
            let mut tok: *mut c_void = std::ptr::null_mut();
            if OpenProcessToken(GetCurrentProcess(), 0x0020 | 0x0008, &mut tok) == 0 { return false; }
            let mut luid = Luid { low: 0, high: 0 };
            if LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) == 0 { return false; }
            let tp = TokenPrivileges { count: 1, luid, attr: 0x2 };
            let mut prev = TokenPrivileges { count: 0, luid: Luid { low: 0, high: 0 }, attr: 0 };
            let mut ret = 0u32;
            AdjustTokenPrivileges(tok, 0, &tp, 0, &mut prev as *mut _ as *mut c_void, &mut ret);
            GetLargePageMinimum() > 4096
        }
    }
}

fn main() {
    #[cfg(windows)]
    {
        unsafe {
            let mut m: win::MemStatusEx = std::mem::zeroed();
            m.len = std::mem::size_of::<win::MemStatusEx>() as u32;
            win::GlobalMemoryStatusEx(&mut m);
            println!("phys total {:.1} GiB avail {:.1} GiB, large page min = {}",
                m.phys_total as f64 / 1073741824.0, m.phys_avail as f64 / 1073741824.0,
                win::GetLargePageMinimum());
            println!("SeLockMemoryPrivilege: {}", win::large_pages_available());
        }
    }
    // measure read bandwidth of a large-page allocation if possible
    #[cfg(windows)]
    {
        let want = 2usize * 1024 * 1024 * 1024;
        unsafe {
            let min = win::GetLargePageMinimum();
            let rounded = (want + min - 1) / min * min;
            let p = win::VirtualAlloc(std::ptr::null_mut(), rounded, 0x3000 | 0x20000000, 0x04);
            if !p.is_null() {
                let ptr = p as usize;
                // touch all pages
                let t = Instant::now();
                let nt = 16usize;
                let chunk = rounded / nt;
                (0..nt).into_par_iter().for_each(|i| unsafe {
                    let mut o = 0usize;
                    while o < chunk {
                        *((ptr + i * chunk + o) as *mut u8) = 1;
                        o += 4096;
                    }
                });
                println!("large-page alloc {:.0} MiB touched in {:.2}s", rounded as f64 / 1048576.0, t.elapsed().as_secs_f32());
                let scan = || -> u64 {
                    (0..nt).into_par_iter().map(|i| {
                        let b = ptr + i * chunk;
                        let len = if i == nt - 1 { rounded - chunk * i } else { chunk };
                        let mut s = 0u64;
                        let mut o = 0usize;
                        while o + 64 <= len {
                            unsafe {
                                s ^= ((b + o) as *const u64).read_unaligned();
                                s ^= ((b + o + 32) as *const u64).read_unaligned();
                            }
                            o += 64;
                        }
                        s
                    }).sum()
                };
                for rep in 0..3 {
                    let t = Instant::now();
                    let s = scan();
                    println!("large-page scan rep{rep}: {:.1} ms -> {:.1} GB/s ({s:x})", t.elapsed().as_secs_f64() * 1e3, rounded as f64 / 1e9 / t.elapsed().as_secs_f64());
                }
                win::VirtualFree(p, 0, 0x8000);
            } else {
                println!("large-page VirtualAlloc failed (err {})", std::io::Error::last_os_error());
            }
        }
    }
}
