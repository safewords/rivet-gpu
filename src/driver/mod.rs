//! What the drivers that run kernels share: `rivet-cuda`, `rivet-hip` and
//! `rivet-opencl`.
//!
//! [`ComputeDevice`] is the [`Device`](crate::Device) a codec works on. It
//! keeps the card's memory, stages the copies and paces the launches, and does
//! it through a table of calls ([`api::Api`]) that a [`Driver`] fills in. A new
//! kind of card is a new `Driver`: its table, how it numbers the cards, and
//! which form of the kernels it loads.

pub mod api;
mod device;
#[cfg(test)]
mod tests;

pub use device::{ComputeDevice, Context, Counts};

use anyhow::Result;

use crate::cards::GpuDevice;

/// A driver's calls, and the library they are in unless it is never unloaded.
pub type Opened = (api::Api, Option<libloading::Library>);

/// One way to run kernels on a card.
pub struct Driver {
    /// Its name as a backend: `cuda`, `hip` or `opencl`.
    pub name: &'static str,
    /// Whether the kernels' entry points have the size of a block built in, as
    /// AMD's machine code does: a kernel that takes smaller ones is refused.
    pub fixed_block: bool,
    /// Loads the driver's library and fills the table from it.
    pub open: fn() -> Result<Opened>,
    /// The driver's numbers for a card, best first and never none: `OpenCL` has
    /// one for each driver that runs the card.
    pub ordinals: fn(&GpuDevice) -> Result<Vec<u32>>,
    /// The kernels of a name (`"h264"`, `"av1_enc"`) in the form that
    /// `module_load` of the table takes, for the card a context is on.
    pub image: fn(api::CUcontext, &'static str) -> Result<Vec<u8>>,
}

impl Driver {
    /// Starts something on a card, with the first of the driver's numbers for
    /// it that can.
    ///
    /// # Errors
    ///
    /// The last one's, when none could start it; or that the driver does not
    /// know the card.
    ///
    /// # Panics
    ///
    /// Never: a card has at least one number, or the error says why not.
    pub fn start<T>(&self, card: &GpuDevice, make: impl Fn(u32) -> Result<T>) -> Result<T> {
        let mut last = None;
        for ordinal in (self.ordinals)(card)? {
            match make(ordinal) {
                Ok(made) => return Ok(made),
                Err(e) => {
                    tracing::debug!(
                        runtime = self.name,
                        ordinal,
                        error = %format!("{e:#}"),
                        "a driver could not start on the card"
                    );
                    last = Some(e);
                }
            }
        }
        Err(last.expect("a card has a number, or an error"))
    }
}

/// Whether a switch in the environment is on.
#[must_use]
pub fn env_is_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "y" | "t"
        )
    })
}

/// For tests against a stand-in for a driver's library: told of every launch,
/// the kernel's name and its body, so that the stand-in can run it on the CPU.
#[cfg(feature = "stand-in")]
#[doc(hidden)]
pub static LAUNCHED: std::sync::OnceLock<Launched> = std::sync::OnceLock::new();

/// See [`LAUNCHED`].
#[cfg(feature = "stand-in")]
#[doc(hidden)]
pub type Launched = fn(&'static str, unsafe fn(*const u8, u32));
