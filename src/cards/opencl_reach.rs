//! Whether Intel's `OpenCL` runtime uses a card without Resizable BAR.
//!
//! It depends on three things that change apart from rivet: the card's window
//! ([`BarReport`], which the firmware decides), the kernel's driver for the card
//! (`i915` or `xe`, which a new kernel may change), and the runtime that is
//! installed. They are read each time, so a change shows at the next look.

use super::{BarReport, BarVerdict, GpuDevice, GpuVendor, bar_report};

/// The first of Intel's runtimes that uses an Arc card without Resizable BAR, on
/// the kernel's `i915` driver. The ones before hide it, and all do on `xe`.
const SMALL_BAR_SINCE: (u32, u32) = (25, 27);

/// An Intel card without Resizable BAR, and what `OpenCL` makes of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenClReach {
    /// The card's window.
    pub bar: BarReport,
    /// The kernel's driver for the card (`i915`, `xe`), when sysfs says.
    pub driver: Option<String>,
    /// The version of `intel-opencl-icd`, where `dpkg` says.
    pub runtime: Option<String>,
    /// The firmware leaves PCI addresses above 4 GiB, which a larger window
    /// needs. `None` when the kernel does not say: it tells root alone.
    pub room: Option<bool>,
}

/// What `OpenCL` makes of `device`, an Intel card without Resizable BAR. `None`
/// for every other card, and when the window is not known: see [`bar_report`].
#[must_use]
pub fn opencl_reach(device: &GpuDevice) -> Option<OpenClReach> {
    if device.vendor != GpuVendor::Intel {
        return None;
    }
    let bar = bar_report(device).filter(|b| b.verdict() == BarVerdict::Small)?;
    Some(OpenClReach {
        bar,
        driver: kernel_driver(device),
        runtime: intel_runtime(),
        room: std::fs::read_to_string("/proc/iomem")
            .ok()
            .and_then(|map| room_above_4g(&map)),
    })
}

impl OpenClReach {
    /// Whether the runtime uses the card, when that is known.
    #[must_use]
    pub fn works(&self) -> Option<bool> {
        if self.driver.as_deref() == Some("xe") {
            return Some(false);
        }
        let new = year_and_week(self.runtime.as_deref()?)? >= SMALL_BAR_SINCE;
        match self.driver.as_deref() {
            Some("i915") => Some(new),
            // Old ones hide it on either.
            _ => (!new).then_some(false),
        }
    }

    /// In a sentence: what there is, and what to change when it is not enough.
    #[must_use]
    pub fn describe(&self) -> String {
        let (year, week) = SMALL_BAR_SINCE;
        let window = format!(
            "the card is without Resizable BAR ({} MiB of its {} MiB are within reach)",
            self.bar.bytes >> 20,
            self.bar.vram_mib
        );
        let firmware = match self.room {
            Some(false) => {
                "or enable Above 4G Decoding and Resizable BAR in the firmware, which now leaves PCI no addresses above 4 GiB"
            }
            _ => "or enable Above 4G Decoding and Resizable BAR in the firmware",
        };
        let installed = self
            .runtime
            .as_ref()
            .map_or_else(String::new, |v| format!(", and {v} is installed"));
        match (self.works(), self.driver.as_deref()) {
            (Some(true), _) => format!(
                "{window}, which intel-opencl-icd {} takes on the kernel's i915 driver",
                self.runtime.as_deref().unwrap_or_default()
            ),
            (_, Some("xe")) => format!(
                "{window}, and no intel-opencl-icd takes that on the kernel's xe driver: \
                 put the card on i915 with {year}.{week} or later{installed}, {firmware}"
            ),
            (Some(false), _) => format!(
                "{window}, which needs intel-opencl-icd {year}.{week} or later{installed}: \
                 update it, {firmware}"
            ),
            (None, _) => format!(
                "{window}, which needs intel-opencl-icd {year}.{week} or later on the kernel's \
                 i915 driver{installed}: check both, {firmware}"
            ),
        }
    }
}

/// The kernel's driver for `device` (`i915`, `xe`, `amdgpu`), on Linux.
#[must_use]
pub fn kernel_driver(device: &GpuDevice) -> Option<String> {
    let slot = &device.host_pci_address;
    if slot.is_empty() {
        return None;
    }
    let domain = if slot.matches(':').count() >= 2 {
        ""
    } else {
        "0000:"
    };
    let link = std::fs::read_link(format!("/sys/bus/pci/devices/{domain}{slot}/driver")).ok()?;
    Some(link.file_name()?.to_str()?.into())
}

/// The version of `intel-opencl-icd` that is installed, where Debian's or
/// Ubuntu's package list says.
#[must_use]
pub fn intel_runtime() -> Option<String> {
    installed(&std::fs::read_to_string("/var/lib/dpkg/status").ok()?)
}

/// The version of `intel-opencl-icd` in a package list of `dpkg`'s.
fn installed(list: &str) -> Option<String> {
    let entry = list.split("\n\n").find(|entry| {
        let has = |f: fn(&str) -> bool| entry.lines().any(|l| f(l.trim_end()));
        has(|l| l == "Package: intel-opencl-icd")
            && has(|l| l.starts_with("Status:") && l.ends_with(" installed"))
    })?;
    let version = entry.lines().find_map(|l| l.strip_prefix("Version:"))?;
    Some(version.trim().into())
}

/// The two numbers a version of Intel's runtime starts with: year and week.
fn year_and_week(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// Whether one of the ranges that the firmware gives PCI is above 4 GiB, in the
/// kernel's map of addresses (`/proc/iomem`, all zeros but for root).
fn room_above_4g(map: &str) -> Option<bool> {
    let ends: Vec<u64> = map
        .lines()
        .filter(|l| !l.starts_with(' ') && l.contains("PCI Bus"))
        .filter_map(|l| {
            let (_, end) = l.split_once(" : ")?.0.split_once('-')?;
            u64::from_str_radix(end, 16).ok()
        })
        .filter(|&end| end != 0)
        .collect();
    (!ends.is_empty()).then(|| ends.iter().any(|&end| end >> 32 != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reach(driver: Option<&str>, runtime: Option<&str>) -> OpenClReach {
        OpenClReach {
            bar: BarReport {
                index: 2,
                bytes: 256 << 20,
                vram_mib: 4096,
                resizable: Some(true),
                max_bytes: Some(4 << 30),
                virtualised: false,
            },
            driver: driver.map(Into::into),
            runtime: runtime.map(Into::into),
            room: None,
        }
    }

    #[test]
    fn it_takes_i915_and_a_new_enough_runtime() {
        let old = "25.22.33944.8-0";
        let new = "25.27.34303.5-0";
        for (driver, runtime, works) in [
            (Some("i915"), Some(old), Some(false)),
            (Some("i915"), Some(new), Some(true)),
            (Some("i915"), Some("26.01.36711.4-0"), Some(true)),
            (Some("i915"), None, None),
            (Some("xe"), Some(new), Some(false)),
            (Some("xe"), None, Some(false)),
            (None, Some(old), Some(false)),
            (None, Some(new), None),
            (Some("i915"), Some("unknown"), None),
        ] {
            assert_eq!(
                reach(driver, runtime).works(),
                works,
                "{driver:?} {runtime:?}"
            );
        }
    }

    #[test]
    fn it_says_what_to_change() {
        let old = reach(Some("i915"), Some("25.18.33578.15-1146~24.04"));
        let said = old.describe();
        assert!(said.contains("256 MiB of its 4096 MiB"), "{said}");
        assert!(
            said.contains("needs intel-opencl-icd 25.27 or later"),
            "{said}"
        );
        assert!(
            said.contains("25.18.33578.15-1146~24.04 is installed"),
            "{said}"
        );
        assert!(!said.contains("no addresses above"), "{said}");
        let full = OpenClReach {
            room: Some(false),
            ..old
        };
        assert!(full.describe().contains("no addresses above 4 GiB"));

        let xe = reach(Some("xe"), Some("26.01.36711.4-0")).describe();
        assert!(xe.contains("put the card on i915"), "{xe}");
        let fine = reach(Some("i915"), Some("26.01.36711.4-0")).describe();
        assert!(
            !fine.contains("needs") && !fine.contains("enable"),
            "{fine}"
        );
        let unknown = reach(None, None).describe();
        assert!(unknown.contains("check both"), "{unknown}");
    }

    #[test]
    fn the_installed_runtime_is_read_from_the_package_list() {
        let list = "Package: libigdgmm12\nStatus: install ok installed\nVersion: 22.7.2\n\n\
                    Package: intel-opencl-icd\nStatus: install ok installed\nArchitecture: amd64\n\
                    Version: 25.18.33578.15-1146~24.04\nDepends: libigc2\n\nPackage: z\nVersion: 1\n";
        assert_eq!(
            installed(list).as_deref(),
            Some("25.18.33578.15-1146~24.04")
        );
        // Removed, with its settings left behind.
        let gone = list.replace(
            "intel-opencl-icd\nStatus: install ok installed",
            "intel-opencl-icd\nStatus: deinstall ok config-files",
        );
        assert_eq!(installed(&gone), None);
        assert_eq!(installed(""), None);
    }

    #[test]
    fn room_for_a_larger_window_is_read_from_the_map_of_addresses() {
        // A server whose firmware gives PCI nothing above 4 GiB.
        let low = "000a0000-000bffff : PCI Bus 0000:00\n80000000-dfffffff : PCI Bus 0000:00\n  \
                   90000000-9fffffff : PCI Bus 0000:03\n100000000-47fffffff : System RAM\n";
        assert_eq!(room_above_4g(low), Some(false));
        let high = format!("{low}f100000000-f1ffffffff : PCI Bus 0000:c0\n");
        assert_eq!(room_above_4g(&high), Some(true));
        // To anyone but root.
        assert_eq!(room_above_4g("00000000-00000000 : PCI Bus 0000:00\n"), None);
        assert_eq!(room_above_4g(""), None);
    }
}
