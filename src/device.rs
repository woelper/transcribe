//! Which compute device the models run on.
//!
//! A build has the GPU backends it was compiled with: Metal on macOS,
//! Vulkan or CUDA on Linux and Windows with the `vulkan` / `cuda` feature,
//! none otherwise. Within that, [`Device`] picks at run time, for all three
//! engines (whisper.cpp, transcribe.cpp, llama.cpp) alike.

use std::fmt;
use std::str::FromStr;

use anyhow::{Result, bail};

/// Environment variable read as the default for `--device`, so a host that
/// wraps `transcribe` can pin the device without passing new arguments.
pub const DEVICE_ENV: &str = "TRANSCRIBE_DEVICE";

/// Where to run the models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// A GPU if this build has a backend for one and one is there, else the
    /// CPU; a GPU that fails to take the model falls back to the CPU. Only
    /// discrete GPUs are picked this way: an integrated one shares the CPU's
    /// memory and is usually no faster, so it has to be asked for.
    #[default]
    Auto,
    /// The CPU, whatever else is there.
    Cpu,
    /// A GPU: the first one, or the one with this number in [`gpus`].
    /// Failing to use it is an error rather than a quiet fallback, so a
    /// misconfiguration shows.
    Gpu(Option<usize>),
}

impl FromStr for Device {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            // An empty value is what `TRANSCRIBE_DEVICE=` leaves behind.
            "" | "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            "gpu" => Ok(Device::Gpu(None)),
            _ => match s.strip_prefix("gpu:").map(str::parse::<usize>) {
                Some(Ok(n)) => Ok(Device::Gpu(Some(n))),
                _ => bail!("unknown device {s:?}: expected auto, cpu, gpu or gpu:<n>"),
            },
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Auto => f.write_str("auto"),
            Device::Cpu => f.write_str("cpu"),
            Device::Gpu(None) => f.write_str("gpu"),
            Device::Gpu(Some(n)) => write!(f, "gpu:{n}"),
        }
    }
}

/// A GPU this build can use.
#[derive(Debug, Clone)]
pub struct Gpu {
    /// Its number for `gpu:<n>`: position among the GPUs, in the order the
    /// backend reports them (discrete before integrated).
    pub index: usize,
    /// Backend device name, e.g. "Vulkan0".
    pub name: String,
    /// The hardware, e.g. "NVIDIA GeForce RTX 3060".
    pub description: String,
    /// Shares the CPU's memory; [`Device::Auto`] leaves these alone.
    pub integrated: bool,
    /// Device memory in bytes, 0 if the backend does not say.
    pub memory_total: u64,
    /// Free device memory in bytes when this list was made, 0 if unknown.
    pub memory_free: u64,
    pub(crate) handle: transcribe_cpp::Device,
}

impl fmt::Display for Gpu {
    /// "Vulkan0 (NVIDIA GeForce RTX 3060)"
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.name, self.description)
    }
}

/// transcribe.cpp logs backend registration to stderr unless told not to.
pub(crate) fn quiet_transcribe_cpp() {
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(transcribe_cpp::disable_logging);
}

/// The GPUs this build can use, numbered for `gpu:<n>`. Empty for a build
/// without a GPU backend, or when no driver offers a device.
///
/// The three engines share one ggml and so one device registry (see the
/// top of lib.rs); the list is read through transcribe.cpp, and a GPU's
/// number means the same device in each of them.
pub fn gpus() -> Vec<Gpu> {
    use transcribe_cpp::DeviceType;
    quiet_transcribe_cpp();
    transcribe_cpp::devices()
        .into_iter()
        .filter(|d| matches!(d.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .enumerate()
        .map(|(index, d)| Gpu {
            index,
            name: d.name.clone(),
            description: d.description.clone(),
            integrated: d.device_type == DeviceType::Igpu,
            memory_total: d.memory_total,
            memory_free: d.memory_free,
            handle: d,
        })
        .collect()
}

/// Keep GPU drivers out of this process altogether: no backend but the CPU
/// is registered, so no driver code runs and no device memory is touched.
/// For a process pinned to the CPU for its whole life (`transcribe --device
/// cpu`): it cannot be undone, and has to come before the first model is
/// loaded or device listed. All three engines share one backend registry
/// (see the top of lib.rs), so this covers them all.
pub fn keep_gpus_out() {
    use transcribe_cpp::{BackendMask, init_backends_with};
    quiet_transcribe_cpp();
    if let Err(e) = init_backends_with(None::<&std::path::Path>, BackendMask::CPU) {
        log::warn!("could not restrict the backends to the CPU: {e}");
    }
}

/// What a [`Device`] comes down to on this machine.
#[derive(Debug, Clone)]
pub(crate) enum Target {
    /// What the engines do unasked, which is what every build did before
    /// there was a choice: Metal on macOS, the CPU in a build without a
    /// GPU backend.
    Native,
    /// The CPU, in a build that could have used a GPU.
    Cpu,
    /// This GPU. `required` is false when [`Device::Auto`] picked it, in
    /// which case a failure falls back to the CPU.
    Gpu { gpu: Box<Gpu>, required: bool },
}

impl Target {
    /// Whether a failure on this target should be retried on the CPU.
    pub(crate) fn falls_back(&self) -> bool {
        matches!(self, Target::Gpu { required: false, .. })
    }
}

impl Device {
    pub(crate) fn resolve(self) -> Result<Target> {
        pick(self, gpus(), cfg!(target_os = "macos"))
    }
}

fn pick(device: Device, gpus: Vec<Gpu>, macos: bool) -> Result<Target> {
    match device {
        Device::Gpu(n) => {
            let n = n.unwrap_or(0);
            let count = gpus.len();
            match gpus.into_iter().nth(n) {
                Some(gpu) => Ok(Target::Gpu { gpu: Box::new(gpu), required: true }),
                None if count == 0 => bail!(
                    "a GPU was asked for, but this build has no GPU it can use \
                     (`transcribe --devices` lists what it sees)"
                ),
                None => bail!(
                    "there is no gpu:{n}: this build sees {count} GPU(s), numbered from 0 \
                     (`transcribe --devices` lists them)"
                ),
            }
        }
        _ if gpus.is_empty() => Ok(Target::Native),
        Device::Cpu => Ok(Target::Cpu),
        Device::Auto if macos => Ok(Target::Native),
        Device::Auto => Ok(match gpus.into_iter().find(|gpu| !gpu.integrated) {
            Some(gpu) => Target::Gpu { gpu: Box::new(gpu), required: false },
            None => Target::Cpu,
        }),
    }
}

/// Say, once per occurrence and in one line, that the GPU was given up on.
pub(crate) fn fell_back(gpu: &Gpu, what: &str, err: &dyn fmt::Display) {
    let err = err.to_string().replace('\n', " ");
    eprintln!("{gpu} could not be used for {what} ({err}); using the CPU");
    log::warn!("{gpu} could not be used for {what} ({err}); using the CPU");
}

/// Bytes as "1.3 GB" / "850 MB".
pub fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    let mb = bytes as f64 / MB;
    if mb >= 1000.0 {
        format!("{:.1} GB", mb / 1024.0)
    } else {
        format!("{mb:.0} MB")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_parse_and_print() {
        for (text, device) in [
            ("auto", Device::Auto),
            ("cpu", Device::Cpu),
            ("gpu", Device::Gpu(None)),
            ("gpu:1", Device::Gpu(Some(1))),
        ] {
            assert_eq!(text.parse::<Device>().unwrap(), device);
            assert_eq!(device.to_string(), text);
        }
        assert_eq!(" GPU:0 ".parse::<Device>().unwrap(), Device::Gpu(Some(0)));
        // `TRANSCRIBE_DEVICE=` (set but empty) is not a request for anything.
        assert_eq!("".parse::<Device>().unwrap(), Device::Auto);
        for bad in ["cuda", "gpu:", "gpu:x", "gpu:-1", "1"] {
            assert!(bad.parse::<Device>().is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn a_build_without_gpus_does_what_it_always_did() {
        assert!(matches!(pick(Device::Auto, Vec::new(), false), Ok(Target::Native)));
        assert!(matches!(pick(Device::Cpu, Vec::new(), false), Ok(Target::Native)));
        // Asking for a GPU that is not there is an error, not a fallback.
        assert!(pick(Device::Gpu(None), Vec::new(), false).is_err());
    }

    #[test]
    fn sizes_read_like_nvidia_smi() {
        assert_eq!(format_bytes(850 * 1024 * 1024), "850 MB");
        assert_eq!(format_bytes(1331 * 1024 * 1024), "1.3 GB");
    }
}
