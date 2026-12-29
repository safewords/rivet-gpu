//! What rivet's GPU drivers and its codecs have in common.
//!
//! - [`device`] is the interface between them: memory, copies, and kernels
//!   launched over a range of items. `rivet-av1` and `rivet-h26x` do their
//!   reconstruction and their encoding on a [`Device`]; `rivet-cuda`,
//!   `rivet-hip` and `rivet-opencl` are one each. Neither side knows the
//!   other. [`HostDevice`] is one that runs the kernels on the CPU, for tests.
//! - [`cuda_lock`]: one initialisation of the CUDA driver at a time.
//! - `driver` (the feature `driver`) is what those three drivers share.
//! - `cards` (the feature `cards`, on by default) lists the machine's NVIDIA,
//!   AMD and Intel cards, with what is known of each.

#[cfg(feature = "cards")]
pub mod cards;
pub mod cuda_lock;
pub mod device;
#[cfg(feature = "driver")]
pub mod driver;

pub use device::{Buf, Device, DeviceError, DeviceResult, HostDevice, Kernel, Read, bytes_of};
