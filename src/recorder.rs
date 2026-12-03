use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SizedSample};

use crate::{WHISPER_SAMPLE_RATE, resample_to_16k_with_progress};

/// Get the sound server ready to be talked to. Call at the very start of
/// `main`, before any thread is spawned: it may set an environment
/// variable.
///
/// On Linux, cpal speaks the PulseAudio protocol itself, and sends the
/// cookie from `~/.config/pulse/cookie` to log in. PulseAudio writes that
/// file when it starts, but PipeWire does not, and its pulse server turns
/// away a client that sends no cookie at all — while ignoring what a
/// cookie says. Without a cookie file, one is made up in the user's
/// runtime directory and pointed to with `PULSE_COOKIE`.
pub fn init() {
    #[cfg(target_os = "linux")]
    {
        use std::path::PathBuf;
        if std::env::var_os("PULSE_COOKIE").is_some() {
            return;
        }
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let existing = home
            .iter()
            .flat_map(|h| [h.join(".config/pulse/cookie"), h.join(".pulse-cookie")])
            .any(|p| p.exists());
        let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from) else {
            return;
        };
        if existing || !runtime.join("pulse/native").exists() {
            return;
        }
        let cookie = runtime.join("transcribe-pulse-cookie");
        if !cookie.exists()
            && let Err(e) = std::fs::write(&cookie, [0u8; 256])
        {
            log::warn!("could not write {}: {e}", cookie.display());
            return;
        }
        // SAFETY: called before any other thread exists (see above).
        unsafe { std::env::set_var("PULSE_COOKIE", &cookie) };
    }
}

/// Names of all audio input devices. System audio (a YouTube video, a Zoom
/// call) appears here once a loopback driver like BlackHole is installed.
pub fn input_devices() -> Vec<String> {
    cpal::default_host()
        .input_devices()
        .map(|devices| {
            devices
                .filter_map(|d| d.description().ok().map(|d| d.name().to_owned()))
                .collect()
        })
        .unwrap_or_default()
}

/// Whether this machine can record what it plays (the other side of a
/// call) next to the microphone: through PulseAudio or PipeWire on Linux,
/// as a loopback of the default output on macOS (14.6 and later) and
/// Windows. Not on a bare ALSA system.
pub fn system_audio_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        cpal::default_host().id() == cpal::HostId::PulseAudio
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// The device that carries what the computer plays, and whether it is an
/// output device to be opened as a loopback (macOS, Windows) rather than
/// an input (PulseAudio's monitor source of the default sink).
fn system_audio_device(host: &cpal::Host) -> Result<(cpal::Device, bool)> {
    #[cfg(target_os = "linux")]
    {
        if host.id() != cpal::HostId::PulseAudio {
            bail!(
                "recording the computer's sound needs PulseAudio or PipeWire \
                 (with pipewire-pulse); this system only has ALSA"
            );
        }
        let sink = host.default_output_device().context("no default output device")?;
        // Every sink has a monitor source with the same name plus ".monitor",
        // in PulseAudio and in pipewire-pulse alike.
        let monitor = format!("{}.monitor", sink.id()?.id());
        let device = host
            .input_devices()?
            .find(|d| d.id().is_ok_and(|id| id.id() == monitor))
            .with_context(|| format!("no monitor source {monitor} for the default output"))?;
        Ok((device, false))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let device = host.default_output_device().context("no default output device")?;
        Ok((device, true))
    }
}

/// Which input a [`Recorder`] opens.
enum Input<'a> {
    /// A microphone by name, or the default one.
    Mic(Option<&'a str>),
    /// What the computer plays.
    System,
}

/// Records mono audio from an input device until stopped.
pub struct Recorder {
    // Held only to keep the stream alive; dropped on stop.
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    error: Arc<Mutex<Option<String>>>,
    level: Arc<Mutex<f32>>,
    /// Everything ever captured, including what [`Recorder::take`] already
    /// handed out — so the duration stays right in auto mode, which
    /// consumes the buffer as it goes.
    captured: Arc<AtomicU64>,
}

impl Recorder {
    /// Start recording from the named device (None = system default input),
    /// buffering the audio until [`Recorder::stop`].
    pub fn start(device_name: Option<&str>) -> Result<Self> {
        Self::open(Input::Mic(device_name), None, None)
    }

    /// Start recording what the computer plays (see
    /// [`system_audio_available`]).
    pub fn start_system() -> Result<Self> {
        Self::open(Input::System, None, None)
    }

    /// Start recording and pass every captured block straight to `sink`
    /// instead of buffering it. Auto mode listens this way: the audio
    /// reaches its worker from the capture callback itself, so it keeps
    /// flowing while the window is minimized, occluded, or simply busy.
    ///
    /// The stream owns the sender, so dropping the recorder closes the
    /// channel — which is how the worker learns that listening stopped.
    pub fn start_streaming(
        device_name: Option<&str>,
        sink: std::sync::mpsc::Sender<Vec<f32>>,
    ) -> Result<Self> {
        Self::open(Input::Mic(device_name), Some(sink), None)
    }

    /// Open `input`. With a `clock`, the capture is kept aligned to the
    /// time since that instant: stretches the device delivered nothing for
    /// (a sound server suspends a monitor while nothing plays, a device
    /// can drop out) are filled with silence, so a second track recorded
    /// against the same clock lines up with this one.
    fn open(
        input: Input<'_>,
        sink: Option<std::sync::mpsc::Sender<Vec<f32>>>,
        clock: Option<Instant>,
    ) -> Result<Self> {
        let host = cpal::default_host();
        let (device, loopback) = match input {
            Input::Mic(Some(name)) => (
                host.input_devices()?
                    .find(|d| d.description().is_ok_and(|d| d.name() == name))
                    .with_context(|| format!("input device '{name}' not found"))?,
                false,
            ),
            Input::Mic(None) => (
                host.default_input_device().context("no default input device")?,
                false,
            ),
            Input::System => system_audio_device(&host)?,
        };
        let config = if loopback {
            device.default_output_config().context("output device has no config")?
        } else {
            device.default_input_config().context("device has no input config")?
        };
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        let samples = Arc::new(Mutex::new(Vec::new()));
        let error = Arc::new(Mutex::new(None));
        let level = Arc::new(Mutex::new(0.0));
        let captured = Arc::new(AtomicU64::new(0));

        use cpal::SampleFormat as SF;
        let build = |format| {
            let args = StreamArgs {
                channels,
                rate,
                clock,
                samples: &samples,
                error: &error,
                level: &level,
                captured: &captured,
                sink: sink.clone(),
            };
            match format {
                SF::F32 => build_stream::<f32>(&device, config.into(), args),
                SF::I16 => build_stream::<i16>(&device, config.into(), args),
                SF::I32 => build_stream::<i32>(&device, config.into(), args),
                SF::U16 => build_stream::<u16>(&device, config.into(), args),
                other => bail!("unsupported sample format {other}"),
            }
        };
        let stream = build(config.sample_format())?;
        stream.play().context("failed to start recording")?;

        Ok(Self {
            _stream: stream,
            samples,
            rate,
            error,
            level,
            captured,
        })
    }

    /// The device's capture rate. Auto mode resamples chunk by chunk, so it
    /// needs to know what it is recording at.
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Take everything captured since the last call, leaving the stream
    /// running. Auto mode pulls the input through this instead of letting
    /// hours of audio pile up in memory.
    pub fn take(&self) -> Vec<f32> {
        std::mem::take(&mut *self.samples.lock().unwrap())
    }

    /// Peak amplitude (0..=1) of the most recent capture buffer —
    /// a live signal indicator. Stays at 0.0 when no audio arrives
    /// (muted device, missing microphone permission, silent loopback).
    pub fn level(&self) -> f32 {
        *self.level.lock().unwrap()
    }

    pub fn duration_secs(&self) -> f64 {
        self.captured.load(Ordering::Relaxed) as f64 / self.rate as f64
    }

    /// A stream error, if one occurred (e.g. the device disappeared).
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    /// Stop the stream and hand back the raw capture. Cheap; the costly
    /// resampling happens in [`Recording::into_16k`], which the caller can
    /// run on another thread (the audio stream itself can't leave this one).
    pub fn stop(self) -> Recording {
        drop(self._stream);
        let mono = std::mem::take(&mut *self.samples.lock().unwrap());
        Recording { mono, rate: self.rate }
    }
}

/// A finished capture at the device's sample rate.
pub struct Recording {
    mono: Vec<f32>,
    rate: u32,
}

impl Recording {
    pub fn duration_secs(&self) -> f64 {
        self.mono.len() as f64 / self.rate as f64
    }

    /// Convert to 16 kHz mono (whisper's input format), reporting progress
    /// 0..=1 — a long recording takes seconds to resample.
    pub fn into_16k(self, progress: &mut dyn FnMut(f32)) -> Result<Vec<f32>> {
        if self.mono.is_empty() || self.rate as usize == WHISPER_SAMPLE_RATE {
            progress(1.0);
            return Ok(self.mono);
        }
        resample_to_16k_with_progress(&self.mono, self.rate as usize, progress)
    }
}

/// Records a call as two tracks: the microphone and what the computer
/// plays (see [`crate::call`]). Both run against one clock, so they stay
/// aligned even when one of them pauses.
pub struct CallRecorder {
    mic: Recorder,
    system: Recorder,
}

impl CallRecorder {
    /// Start both: the named microphone (None = default) and the
    /// computer's sound. Fails if either cannot be opened.
    pub fn start(device_name: Option<&str>) -> Result<Self> {
        let clock = Some(Instant::now());
        let system = Recorder::open(Input::System, None, clock)
            .context("could not record the computer's sound")?;
        let mic = Recorder::open(Input::Mic(device_name), None, clock)?;
        Ok(Self { mic, system })
    }

    /// Peak of the microphone (0..=1), see [`Recorder::level`].
    pub fn level(&self) -> f32 {
        self.mic.level()
    }

    /// Peak of the computer's sound (0..=1).
    pub fn system_level(&self) -> f32 {
        self.system.level()
    }

    pub fn duration_secs(&self) -> f64 {
        self.mic.duration_secs().max(self.system.duration_secs())
    }

    /// A stream error from either track.
    pub fn error(&self) -> Option<String> {
        self.mic
            .error()
            .or_else(|| self.system.error().map(|e| format!("computer sound: {e}")))
    }

    /// Stop both tracks and hand back the raw capture.
    pub fn stop(self) -> CallRecording {
        CallRecording { me: self.mic.stop(), them: self.system.stop() }
    }
}

/// A finished two-track capture, each track at its device's rate.
pub struct CallRecording {
    pub me: Recording,
    pub them: Recording,
}

impl CallRecording {
    pub fn duration_secs(&self) -> f64 {
        self.me.duration_secs().max(self.them.duration_secs())
    }

    /// Both tracks at 16 kHz, padded with silence to the same length,
    /// reporting progress 0..=1 over the two.
    pub fn into_16k(self, progress: &mut dyn FnMut(f32)) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut me = self.me.into_16k(&mut |f| progress(f / 2.0))?;
        let mut them = self.them.into_16k(&mut |f| progress(0.5 + f / 2.0))?;
        let len = me.len().max(them.len());
        me.resize(len, 0.0);
        them.resize(len, 0.0);
        Ok((me, them))
    }
}

/// The shared state a capture stream writes into.
struct StreamArgs<'a> {
    channels: usize,
    rate: u32,
    /// Fill gaps in the delivery with silence, keeping the capture aligned
    /// to the time since this instant (see [`Recorder::open`]).
    clock: Option<Instant>,
    samples: &'a Arc<Mutex<Vec<f32>>>,
    error: &'a Arc<Mutex<Option<String>>>,
    level: &'a Arc<Mutex<f32>>,
    captured: &'a Arc<AtomicU64>,
    /// Set by [`Recorder::start_streaming`]: blocks go here instead of
    /// into `samples`.
    sink: Option<std::sync::mpsc::Sender<Vec<f32>>>,
}

fn build_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    args: StreamArgs<'_>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = args.channels;
    let rate = args.rate as f64;
    let clock = args.clock;
    let samples = args.samples.clone();
    let error = args.error.clone();
    let level = args.level.clone();
    let captured = args.captured.clone();
    let sink = args.sink;
    /// One interleaved frame mixed down to mono.
    fn mono<T: SizedSample>(frame: &[T], channels: usize) -> f32
    where
        f32: FromSample<T>,
    {
        let sum: f32 = frame.iter().map(|&x| f32::from_sample(x)).sum();
        sum / channels as f32
    }
    let stream = device.build_input_stream::<T, _, _>(
        config,
        move |data, _| {
            let mut peak = 0f32;
            // Frames missing before this block: the clock says more time
            // has passed than the device has delivered. Half a second of
            // slack absorbs buffering and jitter; only real gaps get filled.
            let mut missing = 0usize;
            if let Some(clock) = clock {
                let block = (data.len() / channels.max(1)) as f64;
                let due = clock.elapsed().as_secs_f64() * rate - block;
                let behind = due - captured.load(Ordering::Relaxed) as f64;
                if behind > rate / 2.0 {
                    missing = behind as usize;
                }
            }
            match &sink {
                Some(sink) => {
                    let mut block = vec![0.0; missing];
                    block.reserve(data.len() / channels.max(1));
                    for frame in data.chunks(channels) {
                        let sample = mono(frame, channels);
                        peak = peak.max(sample.abs());
                        block.push(sample);
                    }
                    captured.fetch_add(block.len() as u64, Ordering::Relaxed);
                    // A closed channel means the worker is gone; the
                    // recorder is about to be dropped with it.
                    let _ = sink.send(block);
                }
                None => {
                    let mut samples = samples.lock().unwrap();
                    let before = samples.len();
                    samples.resize(before + missing, 0.0);
                    for frame in data.chunks(channels) {
                        let sample = mono(frame, channels);
                        peak = peak.max(sample.abs());
                        samples.push(sample);
                    }
                    let added = (samples.len() - before) as u64;
                    drop(samples);
                    captured.fetch_add(added, Ordering::Relaxed);
                }
            }
            *level.lock().unwrap() = peak;
        },
        move |e| *error.lock().unwrap() = Some(e.to_string()),
        None,
    )?;
    Ok(stream)
}
