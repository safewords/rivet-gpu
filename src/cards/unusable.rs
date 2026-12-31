//! The cards that are in the machine and that this process cannot use, with
//! the reason: a driver that is missing or the wrong one, a device file that a
//! container was not given, or one that this user may not open.
//!
//! [`detect_gpus`](super::detect_gpus) leaves them out. Whoever finds a job on
//! the CPU wants to know of them.

use std::path::Path;

use super::GpuVendor;

/// A card that [`detect_gpus`](super::detect_gpus) leaves out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnusableGpu {
    pub vendor: GpuVendor,
    /// Where it is, as in [`GpuDevice`](super::GpuDevice): `04:00.0`.
    pub host_pci_address: String,
    /// `vendor:device`, as in [`GpuDevice`](super::GpuDevice).
    pub pci_id: String,
    pub why: Unusable,
}

/// Why a card cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unusable {
    /// The kernel has no driver for it.
    NoDriver,
    /// The kernel's driver for it is not the one its maker's libraries need.
    WrongDriver(String),
    /// Its device file is not there: a container was not given it.
    NoDevice(String),
    /// This process may not open its device file, for this reason.
    Refused(String, String),
    /// NVIDIA's driver is loaded, but its library `libcuda.so.1` is not found.
    NoLibrary,
    /// NVIDIA's library is there and finds no card.
    NotStarted,
}

/// The cards in this machine that this process cannot use. Linux only: none
/// are known elsewhere.
///
/// One that is handed to a virtual machine (`vfio-pci`) is not meant for this
/// process and is not among them.
#[must_use]
pub fn unusable_gpus() -> Vec<UnusableGpu> {
    if !cfg!(target_os = "linux") {
        return Vec::new();
    }
    look(Path::new("/"), || {
        if !super::nvidia::detect_nvidia().is_empty() {
            return None;
        }
        Some(if library_loads(&["libcuda.so.1", "libcuda.so"]) {
            Unusable::NotStarted
        } else {
            Unusable::NoLibrary
        })
    })
}

/// Whether a vendor's library is found under one of its names.
#[must_use]
pub fn library_loads(names: &[&str]) -> bool {
    // SAFETY: for the vendors' own libraries, which the backends load as well.
    (names.iter()).any(|name| unsafe { libloading::Library::new(name) }.is_ok())
}

/// The same under `root`. `cuda` says what is wrong with NVIDIA's library, if
/// anything is.
fn look(root: &Path, cuda: impl Fn() -> Option<Unusable>) -> Vec<UnusableGpu> {
    let Ok(entries) = std::fs::read_dir(root.join("sys/bus/pci/devices")) else {
        return Vec::new();
    };
    let mut slots: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    slots.sort();
    let mut found = Vec::new();
    for slot in slots {
        let read = |file: &str| {
            std::fs::read_to_string(slot.join(file))
                .map_or_default(|s| s.trim().to_ascii_lowercase())
        };
        let class = read("class");
        // Displays, and processing accelerators.
        if !class.starts_with("0x03") && !class.starts_with("0x1200") {
            continue;
        }
        let id = read("vendor");
        let (vendor, drivers): (_, &[&str]) = match id.as_str() {
            "0x10de" => (GpuVendor::Nvidia, &["nvidia"]),
            "0x1002" => (GpuVendor::Amd, &["amdgpu"]),
            "0x8086" => (GpuVendor::Intel, &["i915", "xe"]),
            _ => continue,
        };
        let driver = std::fs::read_link(slot.join("driver"))
            .ok()
            .and_then(|to| Some(to.file_name()?.to_str()?.to_string()));
        let why = match driver {
            None => Some(Unusable::NoDriver),
            Some(d) if d.starts_with("vfio") => None,
            Some(d) if !drivers.contains(&d.as_str()) => Some(Unusable::WrongDriver(d)),
            Some(_) if vendor == GpuVendor::Nvidia => {
                cuda().map(|why| reach(root, "/dev/nvidiactl").unwrap_or(why))
            }
            Some(_) => render_node(&slot).and_then(|node| reach(root, &format!("/dev/dri/{node}"))),
        };
        if let Some(why) = why {
            let name = slot
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            found.push(UnusableGpu {
                vendor,
                host_pci_address: name.strip_prefix("0000:").unwrap_or(name).to_string(),
                pci_id: format!("{id}:{}", read("device")),
                why,
            });
        }
    }
    found
}

/// The name of a card's render node, `renderD128`, when the kernel says.
fn render_node(slot: &Path) -> Option<String> {
    std::fs::read_dir(slot.join("drm"))
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("renderD"))
        .min()
}

/// What keeps this process from a device file, if anything does.
fn reach(root: &Path, device: &str) -> Option<Unusable> {
    let path = root.join(device.trim_start_matches('/'));
    match std::fs::File::options().read(true).write(true).open(path) {
        Ok(_) => None,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Some(Unusable::NoDevice(device.into()))
        }
        Err(e) => Some(Unusable::Refused(device.into(), e.kind().to_string())),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    struct Machine(std::path::PathBuf);

    impl Machine {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("rivet-gpu-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("dev/dri")).unwrap();
            Self(root)
        }

        fn card(&self, slot: &str, class: &str, id: [&str; 2], driver: Option<&str>, node: u32) {
            let at = self.0.join("sys/bus/pci/devices").join(slot);
            std::fs::create_dir_all(at.join(format!("drm/renderD{node}"))).unwrap();
            for (file, text) in [("class", class), ("vendor", id[0]), ("device", id[1])] {
                std::fs::write(at.join(file), format!("{text}\n")).unwrap();
            }
            if let Some(driver) = driver {
                symlink(
                    format!("../../../bus/pci/drivers/{driver}"),
                    at.join("driver"),
                )
                .unwrap();
            }
        }

        fn device(&self, path: &str, mode: u32) {
            let at = self.0.join(path);
            std::fs::write(&at, "").unwrap();
            std::fs::set_permissions(at, std::fs::Permissions::from_mode(mode)).unwrap();
        }

        fn why(&self, cuda: Option<&Unusable>) -> Vec<(String, Unusable)> {
            look(&self.0, || cuda.cloned())
                .into_iter()
                .map(|c| (c.host_pci_address, c.why))
                .collect()
        }
    }

    impl Drop for Machine {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const RX550: [&str; 2] = ["0x1002", "0x699f"];
    const ARC: [&str; 2] = ["0x8086", "0x56a6"];
    const RTX: [&str; 2] = ["0x10de", "0x2684"];

    #[test]
    fn a_card_that_can_be_opened_is_not_among_them() {
        let m = Machine::new("fine");
        m.card("0000:03:00.0", "0x030000", RX550, Some("amdgpu"), 128);
        m.card("0000:04:00.0", "0x030000", ARC, Some("xe"), 129);
        m.device("dev/dri/renderD128", 0o600);
        m.device("dev/dri/renderD129", 0o600);
        // Its sound, a virtual machine's card, and a server's own display.
        m.card("0000:03:00.1", "0x040300", RX550, None, 1);
        m.card("0000:05:00.0", "0x030000", RTX, Some("vfio-pci"), 2);
        m.card("0000:06:00.0", "0x030000", ["0x102b", "0x0536"], None, 3);
        assert_eq!(m.why(None), []);
    }

    #[test]
    fn each_says_what_is_in_the_way() {
        let m = Machine::new("bad");
        m.card("0000:03:00.0", "0x030000", RX550, None, 128);
        m.card("0000:04:00.0", "0x038000", RX550, Some("radeon"), 129);
        m.card("0000:05:00.0", "0x030000", ARC, Some("i915"), 130);
        m.card("0001:06:00.0", "0x030200", RTX, Some("nouveau"), 131);
        assert_eq!(
            m.why(None),
            [
                ("03:00.0".into(), Unusable::NoDriver),
                ("04:00.0".into(), Unusable::WrongDriver("radeon".into())),
                (
                    "05:00.0".into(),
                    Unusable::NoDevice("/dev/dri/renderD130".into())
                ),
                (
                    "0001:06:00.0".into(),
                    Unusable::WrongDriver("nouveau".into())
                ),
            ]
        );
    }

    #[test]
    fn a_device_file_of_another_user_s_is_refused() {
        let m = Machine::new("refused");
        m.card("0000:03:00.0", "0x030000", RX550, Some("amdgpu"), 128);
        m.device("dev/dri/renderD128", 0o000);
        let open = std::fs::File::open(m.0.join("dev/dri/renderD128")).is_ok();
        if open {
            return; // Root may open anything.
        }
        let why = m.why(None);
        assert!(
            matches!(&why[..], [(_, Unusable::Refused(path, _))] if path == "/dev/dri/renderD128"),
            "{why:?}"
        );
    }

    #[test]
    fn nvidia_s_card_needs_its_device_and_its_library() {
        let m = Machine::new("nvidia");
        m.card("0000:01:00.0", "0x030000", RTX, Some("nvidia"), 128);
        assert_eq!(m.why(None), []);
        let said = |why: Unusable| vec![("01:00.0".to_string(), why)];
        assert_eq!(
            m.why(Some(&Unusable::NoLibrary)),
            said(Unusable::NoDevice("/dev/nvidiactl".into()))
        );
        m.device("dev/nvidiactl", 0o600);
        assert_eq!(m.why(Some(&Unusable::NoLibrary)), said(Unusable::NoLibrary));
        assert_eq!(
            m.why(Some(&Unusable::NotStarted)),
            said(Unusable::NotStarted)
        );
    }
}
