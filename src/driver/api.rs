//! The calls a driver answers: CUDA's, since HIP has the same ones and `OpenCL`
//! has like ones.
//!
//! The entry points are a table of function pointers rather than linked
//! symbols, so that `rivet-cuda`, `rivet-hip` and `rivet-opencl` can each fill
//! it from a library loaded at run time, and a test can stand in for one.

use std::ffi::{CStr, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};

use anyhow::{Result, bail};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
pub const OUT_OF_MEMORY: CUresult = 2;
/// `CUDA_ERROR_NOT_READY`: what an event query answers while work remains.
pub const NOT_READY: CUresult = 600;
/// `CU_CTX_SCHED_BLOCKING_SYNC`: a wait sleeps, leaving the cores to the
/// entropy decoding.
pub const CTX_SCHED_BLOCKING_SYNC: c_uint = 0x04;
/// `CU_CTX_LMEM_RESIZE_TO_MAX`: keep the kernels' stack memory between
/// launches rather than resizing it (which waits for the card) each time.
pub const CTX_LMEM_RESIZE_TO_MAX: c_uint = 0x10;
/// `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`.
pub const EVENT_FLAGS: c_uint = 0x1 | 0x2;
/// `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`.
pub const FUNC_MAX_THREADS_PER_BLOCK: c_int = 0;
/// `CU_JIT_ERROR_LOG_BUFFER` and `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`.
pub const JIT_ERROR_LOG_BUFFER: c_int = 5;
/// See [`JIT_ERROR_LOG_BUFFER`].
pub const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;

/// The driver's entry points.
#[derive(Clone, Copy)]
pub struct Api {
    /// Whose they are, for the log.
    pub runtime: &'static str,
    /// What a call named as CUDA's (`cuMemAlloc`) is called in an error.
    pub call: fn(&str) -> String,
    /// Frees many buffers at once, where that is cheaper than one by one.
    pub free_all: Option<unsafe fn(&[CUdeviceptr]) -> CUresult>,
    pub init: unsafe extern "C" fn(c_uint) -> CUresult,
    pub device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub ctx_destroy: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub ctx_push: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub ctx_pop: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    pub module_load: unsafe extern "C" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    pub module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub module_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub func_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub stream_sync: unsafe extern "C" fn(CUstream) -> CUresult,
    pub event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub event_query: unsafe extern "C" fn(CUevent) -> CUresult,
    pub event_sync: unsafe extern "C" fn(CUevent) -> CUresult,
    pub mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub host_free: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub copy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub copy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub memset: unsafe extern "C" fn(CUdeviceptr, c_uchar, usize, CUstream) -> CUresult,
    pub launch: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub error_name: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
}

impl Api {
    /// Frees buffers of the current context.
    ///
    /// # Safety
    /// They are this driver's, and nothing uses them any more.
    pub unsafe fn free_all(&self, all: &[CUdeviceptr]) {
        if let Some(free_all) = self.free_all {
            // SAFETY: the caller's word.
            unsafe { free_all(all) };
            return;
        }
        for &p in all {
            // SAFETY: the caller's word.
            unsafe { (self.mem_free)(p) };
        }
    }

    /// `Ok` for a success, else an error naming the call and the reason.
    ///
    /// # Errors
    ///
    /// When `rc` is not 0.
    pub fn check(&self, what: &str, rc: CUresult) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: the driver points `name` at a static string, or leaves it.
        let name = unsafe {
            if (self.error_name)(rc, &raw mut name) == 0 && !name.is_null() {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            } else {
                "unknown error".into()
            }
        };
        bail!("{} failed: {name} ({rc})", (self.call)(what))
    }
}
