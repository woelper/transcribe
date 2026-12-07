//! Noticing calls: another app (Zoom, Teams, a browser with Meet) starts
//! using the microphone, and later stops.
//!
//! The sound server knows which programs are recording from which input.
//! [`mic_users`] asks it; [`Watch`] turns a series of those answers into
//! "a call started" and "the call ended", ignoring blips — an app that
//! opens the microphone for a second to test it, or reopens it when the
//! device changes mid-call.
//!
//! Works on Linux (PulseAudio / PipeWire), macOS 14.2+ (CoreAudio process
//! list), and Windows (WASAPI capture sessions).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

/// A program recording from a microphone right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicUser {
    /// What the program calls itself ("ZOOM VoiceEngine", "Firefox").
    pub app: String,
    /// Its executable ("zoom", "firefox"), when the sound server says.
    pub binary: String,
}

impl MicUser {
    fn known_name(&self) -> Option<&'static str> {
        let haystack = format!("{} {}", self.app, self.binary).to_lowercase();
        KNOWN_APPS
            .iter()
            .find(|(needle, _)| haystack.contains(needle))
            .map(|(_, name)| *name)
    }

    /// A short name to show: "Zoom", "Teams", "Firefox" — the call
    /// software people know, else what the program calls itself.
    pub fn display_name(&self) -> String {
        if let Some(name) = self.known_name() {
            return name.to_owned();
        }
        if !self.app.is_empty() { self.app.clone() } else { self.binary.clone() }
    }

    /// Calls are told apart by program, not by stream: one call often
    /// records with more than one (or shifts between a browser and its
    /// helper process).
    fn key(&self) -> String {
        if let Some(name) = self.known_name() {
            name.to_lowercase()
        } else if self.binary.is_empty() {
            self.app.to_lowercase()
        } else {
            self.binary.to_lowercase()
        }
    }
}

/// Substrings of program names → the name people know. Browsers stand
/// for whatever call runs in them (Meet, Teams or Jitsi on the web).
const KNOWN_APPS: &[(&str, &str)] = &[
    ("zoom", "Zoom"),
    ("teams", "Teams"),
    ("webex", "Webex"),
    ("ciscocollabhost", "Webex"),
    ("skype", "Skype"),
    ("lync", "Skype"),
    ("facetime", "FaceTime"),
    ("avconferenced", "FaceTime"),
    ("slack", "Slack"),
    ("discord", "Discord"),
    ("signal", "Signal"),
    ("element", "Element"),
    ("jitsi", "Jitsi"),
    ("whatsapp", "WhatsApp"),
    ("telegram", "Telegram"),
    ("firefox", "Firefox"),
    ("safari", "Safari"),
    ("webkit.gpu", "Safari"),
    ("webkit.webcontent", "Safari"),
    ("chromium", "Chromium"),
    ("chrome", "Chrome"),
    ("brave", "Brave"),
    ("msedge", "Edge"),
    ("microsoft-edge", "Edge"),
    ("microsoft edge", "Edge"),
    ("edgemac", "Edge"),
    ("vivaldi", "Vivaldi"),
    ("opera", "Opera"),
];

/// Programs that record but never hold calls: level meters of sound
/// settings, mixers, and OS voice/speech daemons. Lowercase substrings of
/// the app, bundle ID, or binary name.
const NOT_CALLS: &[&str] = &[
    // Linux
    "pavucontrol",
    "gnome-control-center",
    "plasma-pa",
    "kmix",
    "pulseeffects",
    "easyeffects",
    "speech-dispatcher",
    // macOS
    "corespeechd",
    "assistantd",
    "com.apple.siri",
    "systempreferences",
    "systemsettings",
    "controlcenter",
    "audiomidisetup",
    "coreaudiod",
    "screencaptureui",
    "replayd",
    // Windows
    "svchost",
    "audiodg",
    "sndvol",
    "rundll32",
    "searchhost",
    "voiceaccess",
    "nvcontainer",
];

fn is_not_call(app: &str, binary: &str) -> bool {
    let lower = format!("{app} {binary}").to_lowercase();
    NOT_CALLS.iter().any(|n| lower.contains(n))
}

/// What changed in the calls going on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallEvent {
    /// A program has been using the microphone for a few seconds.
    Started { app: String },
    /// It has stopped for long enough that the call is over.
    Ended { app: String },
}

/// How long a program has to hold the microphone to count as a call.
pub const START_AFTER: Duration = Duration::from_secs(3);
/// How long it has to be gone for the call to be over.
pub const END_AFTER: Duration = Duration::from_secs(8);

/// Turns observations of the microphone's users into [`CallEvent`]s.
#[derive(Debug, Default)]
pub struct Watch {
    /// Programs seen, by key: when first seen (this stretch), when last
    /// seen, the name to report, and whether Started was reported.
    seen: HashMap<String, Seen>,
}

#[derive(Debug)]
struct Seen {
    since: Duration,
    last: Duration,
    name: String,
    started: bool,
}

impl Watch {
    /// The users at `now` (time since any fixed point, e.g. app start).
    pub fn observe(&mut self, now: Duration, users: &[MicUser]) -> Vec<CallEvent> {
        let mut events = Vec::new();
        for user in users {
            let seen = self.seen.entry(user.key()).or_insert_with(|| Seen {
                since: now,
                last: now,
                name: user.display_name(),
                started: false,
            });
            seen.last = now;
            if !seen.started && now.saturating_sub(seen.since) >= START_AFTER {
                seen.started = true;
                events.push(CallEvent::Started { app: seen.name.clone() });
            }
        }
        self.seen.retain(|_, seen| {
            let gone = now.saturating_sub(seen.last);
            // Not seen this time: forget it once it has been away for long
            // enough — reporting the end if its start was reported.
            if gone >= END_AFTER {
                if seen.started {
                    events.push(CallEvent::Ended { app: seen.name.clone() });
                }
                return false;
            }
            // A blip that never became a call starts over when it returns.
            seen.started || gone.is_zero()
        });
        events
    }

    /// The calls going on (reported as started, not yet ended).
    pub fn active(&self) -> Vec<String> {
        let mut apps: Vec<String> =
            self.seen.values().filter(|s| s.started).map(|s| s.name.clone()).collect();
        apps.sort();
        apps
    }
}

/// How often the [`Watcher`] asks the sound server.
const POLL: Duration = Duration::from_millis(1500);
/// How long it waits after the sound server did not answer.
const RETRY: Duration = Duration::from_secs(10);

/// A [`Watch`] running on its own thread, for an app to check each frame.
/// Stops when dropped.
pub struct Watcher {
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
}

#[derive(Default)]
struct Shared {
    events: Vec<CallEvent>,
    active: Vec<String>,
    error: Option<String>,
}

impl Watcher {
    /// Start watching. `wake` is called after every new event, e.g. to
    /// repaint a window that is otherwise idle.
    pub fn start(wake: impl Fn() + Send + 'static) -> Watcher {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (thread_shared, thread_stop) = (shared.clone(), stop.clone());
        std::thread::spawn(move || {
            let started = Instant::now();
            let mut watch = Watch::default();
            while !thread_stop.load(Ordering::Relaxed) {
                let pause = match mic_users() {
                    Ok(users) => {
                        let events = watch.observe(started.elapsed(), &users);
                        let mut shared = thread_shared.lock().unwrap_or_else(|e| e.into_inner());
                        shared.error = None;
                        shared.active = watch.active();
                        let new = !events.is_empty();
                        for event in &events {
                            log::info!("call watch: {event:?}");
                        }
                        shared.events.extend(events);
                        drop(shared);
                        if new {
                            wake();
                        }
                        POLL
                    }
                    Err(e) => {
                        let mut shared = thread_shared.lock().unwrap_or_else(|e| e.into_inner());
                        if shared.error.is_none() {
                            log::warn!("call watch: {e:#}");
                        }
                        shared.error = Some(format!("{e:#}"));
                        RETRY
                    }
                };
                // Sleep in steps, so dropping the watcher ends it promptly.
                let until = Instant::now() + pause;
                while Instant::now() < until && !thread_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        });
        Watcher { shared, stop }
    }

    /// Events since the last call.
    pub fn take_events(&self) -> Vec<CallEvent> {
        std::mem::take(&mut self.shared.lock().unwrap_or_else(|e| e.into_inner()).events)
    }

    /// Programs in a call right now.
    pub fn active(&self) -> Vec<String> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).active.clone()
    }

    /// Why the sound server cannot be asked, if it cannot.
    pub fn error(&self) -> Option<String> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).error.clone()
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// The programs recording from a microphone right now, this one excluded,
/// as are recordings of a monitor (screen recorders capturing the sound)
/// and level meters.
#[cfg(target_os = "linux")]
pub fn mic_users() -> Result<Vec<MicUser>> {
    pulse::mic_users()
}

#[cfg(target_os = "macos")]
pub fn mic_users() -> Result<Vec<MicUser>> {
    macos::mic_users()
}

#[cfg(target_os = "windows")]
pub fn mic_users() -> Result<Vec<MicUser>> {
    windows_audio::mic_users()
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub fn mic_users() -> Result<Vec<MicUser>> {
    anyhow::bail!("noticing calls is not supported on this system yet")
}

/// Whether [`mic_users`] can work here at all.
pub fn supported() -> bool {
    #[cfg(target_os = "linux")]
    {
        pulseaudio::socket_path_from_env().is_some()
    }
    #[cfg(target_os = "macos")]
    {
        macos::supported()
    }
    #[cfg(target_os = "windows")]
    {
        true
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        false
    }
}

/// Turn a macOS CoreAudio process's bundle ID and executable path into a
/// [`MicUser`], dropping non-call system daemons. Prefers the outermost
/// `.app` bundle name so browser helpers (e.g. `Google Chrome Helper`) are
/// attributed to their enclosing app.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn user_from_macos(bundle_id: &str, exe_path: &str) -> Option<MicUser> {
    let bundle_id = bundle_id.trim();
    let exe_path = exe_path.trim();
    let app_bundle = exe_path
        .split('/')
        .find_map(|part| part.strip_suffix(".app"))
        .filter(|s| !s.is_empty());
    let exe_name = exe_path
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty());
    let app = app_bundle.or(exe_name).unwrap_or(bundle_id).to_owned();
    let binary = if !bundle_id.is_empty() {
        bundle_id.to_owned()
    } else {
        exe_name.unwrap_or_default().to_owned()
    };
    if app.is_empty() && binary.is_empty() {
        return None;
    }
    if is_not_call(&app, &binary) {
        return None;
    }
    Some(MicUser { app, binary })
}

/// Turn a Windows WASAPI capture session's display name and executable path
/// into a [`MicUser`], dropping system/mixer processes and ignoring
/// indirect resource strings (`@%SystemRoot%...`).
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn user_from_windows(display_name: &str, exe_path: &str) -> Option<MicUser> {
    let file = exe_path
        .trim()
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or_default();
    let stem = file
        .strip_suffix(".exe")
        .or_else(|| file.strip_suffix(".EXE"))
        .unwrap_or(file);
    let display = display_name.trim();
    let display = if display.is_empty() || display.starts_with('@') { "" } else { display };
    let app = if !display.is_empty() { display } else { stem }.to_owned();
    let binary = stem.to_owned();
    if app.is_empty() && binary.is_empty() {
        return None;
    }
    if is_not_call(&app, &binary) {
        return None;
    }
    Some(MicUser { app, binary })
}

#[cfg(target_os = "linux")]
mod pulse {
    use std::ffi::CString;
    use std::io::BufReader;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use anyhow::{Context, Result};
    use pulseaudio::protocol::{self, Prop};

    use super::{MicUser, is_not_call};

    /// One short-lived connection per question: a call is noticed within
    /// seconds either way, and nothing is left hanging between polls.
    pub fn mic_users() -> Result<Vec<MicUser>> {
        let path = pulseaudio::socket_path_from_env().context("no PulseAudio or PipeWire")?;
        let socket = UnixStream::connect(&path)
            .with_context(|| format!("could not connect to {}", path.display()))?;
        socket.set_read_timeout(Some(Duration::from_secs(2)))?;
        socket.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut sock = BufReader::new(socket);

        // See recorder::init on the cookie: PipeWire wants one, any one.
        let cookie = pulseaudio::cookie_path_from_env()
            .and_then(|p| std::fs::read(p).ok())
            .unwrap_or_else(|| vec![0; 256]);
        let auth = protocol::AuthParams {
            version: protocol::MAX_VERSION,
            supports_shm: false,
            supports_memfd: false,
            cookie,
        };
        protocol::write_command_message(
            sock.get_mut(),
            0,
            &protocol::Command::Auth(auth),
            protocol::MAX_VERSION,
        )?;
        let (_, reply) =
            protocol::read_reply_message::<protocol::AuthReply>(&mut sock, protocol::MAX_VERSION)?;
        let version = protocol::MAX_VERSION.min(reply.version);

        let mut props = protocol::Props::new();
        props.set(Prop::ApplicationName, CString::new("transcribe call watch")?);
        protocol::write_command_message(
            sock.get_mut(),
            1,
            &protocol::Command::SetClientName(props),
            version,
        )?;
        protocol::read_reply_message::<protocol::SetClientNameReply>(&mut sock, version)?;

        protocol::write_command_message(
            sock.get_mut(),
            2,
            &protocol::Command::GetSourceInfoList,
            version,
        )?;
        let (_, sources) =
            protocol::read_reply_message::<protocol::SourceInfoList>(&mut sock, version)?;
        protocol::write_command_message(
            sock.get_mut(),
            3,
            &protocol::Command::GetSourceOutputInfoList,
            version,
        )?;
        let (_, outputs) =
            protocol::read_reply_message::<protocol::SourceOutputInfoList>(&mut sock, version)?;
        protocol::write_command_message(
            sock.get_mut(),
            4,
            &protocol::Command::GetClientInfoList,
            version,
        )?;
        let (_, clients) =
            protocol::read_reply_message::<protocol::ClientInfoList>(&mut sock, version)?;

        let text = |props: &protocol::Props, prop: Prop| -> String {
            props.get(prop).map(|v| String::from_utf8_lossy(v).trim_end_matches('\0').to_owned())
                .unwrap_or_default()
        };
        let own_pid = std::process::id().to_string();
        let own_client = format!("cpal-pulseaudio-{}", std::process::id());
        let mut users = Vec::new();
        for output in &outputs {
            // A monitor carries what the computer plays, not a microphone.
            let monitor = sources
                .iter()
                .find(|s| s.index == output.source_index)
                .is_some_and(|s| s.monitor_of_sink_index.is_some());
            if monitor {
                continue;
            }
            let client = output
                .client_index
                .and_then(|i| clients.iter().find(|c| c.index == i));
            // Stream properties first; the client's fill the gaps.
            let get = |prop: Prop| {
                let value = text(&output.props, prop);
                if value.is_empty() {
                    client.map(|c| text(&c.props, prop)).unwrap_or_default()
                } else {
                    value
                }
            };
            let app = get(Prop::ApplicationName);
            let binary = get(Prop::ApplicationProcessBinary);
            let pid = get(Prop::ApplicationProcessId);
            let media = get(Prop::MediaName).to_lowercase();
            if pid == own_pid || app == own_client || client.is_some_and(|c| {
                c.name.to_string_lossy() == own_client
            }) {
                continue;
            }
            if media.contains("peak detect") || is_not_call(&app, &binary) {
                continue;
            }
            users.push(MicUser { app, binary });
        }
        Ok(users)
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::ptr::NonNull;

    use anyhow::{Result, bail};
    use objc2_core_audio::{
        AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectHasProperty,
        AudioObjectID, AudioObjectPropertyAddress, AudioObjectPropertySelector,
        kAudioHardwareNoError, kAudioHardwarePropertyProcessObjectList,
        kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal,
        kAudioObjectSystemObject, kAudioProcessPropertyBundleID,
        kAudioProcessPropertyIsRunningInput, kAudioProcessPropertyPID,
    };
    use objc2_core_foundation::{CFRetained, CFString};

    use super::{MicUser, user_from_macos};

    fn global_addr(selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    /// CoreAudio's per-process list was added in macOS 14.2. Reading it
    /// requires no microphone or screen-recording permission.
    pub fn supported() -> bool {
        let addr = global_addr(kAudioHardwarePropertyProcessObjectList);
        // SAFETY: addr is a valid stack reference for the duration of the call.
        unsafe { AudioObjectHasProperty(kAudioObjectSystemObject as AudioObjectID, NonNull::from(&addr)) }
    }

    fn process_is_running_input(obj: AudioObjectID) -> bool {
        let addr = global_addr(kAudioProcessPropertyIsRunningInput);
        let mut running: u32 = 0;
        let mut size = std::mem::size_of::<u32>() as u32;
        // SAFETY: pointers are valid and sized for u32.
        let status = unsafe {
            AudioObjectGetPropertyData(
                obj,
                NonNull::from(&addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut running).cast(),
            )
        };
        status == kAudioHardwareNoError && running != 0
    }

    fn process_pid(obj: AudioObjectID) -> Option<libc::pid_t> {
        let addr = global_addr(kAudioProcessPropertyPID);
        let mut pid: libc::pid_t = 0;
        let mut size = std::mem::size_of::<libc::pid_t>() as u32;
        // SAFETY: pointers are valid and sized for pid_t.
        let status = unsafe {
            AudioObjectGetPropertyData(
                obj,
                NonNull::from(&addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut pid).cast(),
            )
        };
        (status == kAudioHardwareNoError && pid > 0).then_some(pid)
    }

    fn process_bundle_id(obj: AudioObjectID) -> String {
        let addr = global_addr(kAudioProcessPropertyBundleID);
        let mut raw: *const CFString = std::ptr::null();
        let mut size = std::mem::size_of::<*const CFString>() as u32;
        // SAFETY: CoreAudio writes a +1 retained CFStringRef (or NULL) into `raw`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                obj,
                NonNull::from(&addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut raw).cast(),
            )
        };
        if status != kAudioHardwareNoError {
            return String::new();
        }
        let Some(ptr) = NonNull::new(raw as *mut CFString) else {
            return String::new();
        };
        // SAFETY: CoreAudio follows the Create rule for CF objects returned by
        // AudioObjectGetPropertyData, so CFRetained takes ownership and releases it.
        let cf = unsafe { CFRetained::from_raw(ptr) };
        cf.to_string()
    }

    fn process_path(pid: libc::pid_t) -> String {
        let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        // SAFETY: buffer is writable for `buf.len()` bytes.
        let len = unsafe {
            libc::proc_pidpath(pid, buf.as_mut_ptr().cast::<c_void>(), buf.len() as u32)
        };
        if len <= 0 {
            return String::new();
        }
        let len = (len as usize).min(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    }

    pub fn mic_users() -> Result<Vec<MicUser>> {
        if !supported() {
            bail!("noticing calls needs macOS 14.2 or later");
        }
        let sys = kAudioObjectSystemObject as AudioObjectID;
        let addr = global_addr(kAudioHardwarePropertyProcessObjectList);
        let mut size: u32 = 0;
        // SAFETY: pointers are valid stack references.
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                sys,
                NonNull::from(&addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
            )
        };
        if status != kAudioHardwareNoError {
            bail!("CoreAudio process list size query failed (OSStatus {status})");
        }
        let count = (size as usize) / std::mem::size_of::<AudioObjectID>();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut objects = vec![0 as AudioObjectID; count];
        let mut out_size = (count * std::mem::size_of::<AudioObjectID>()) as u32;
        // SAFETY: `objects` has capacity for `out_size` bytes.
        let status = unsafe {
            AudioObjectGetPropertyData(
                sys,
                NonNull::from(&addr),
                0,
                std::ptr::null(),
                NonNull::from(&mut out_size),
                NonNull::new(objects.as_mut_ptr().cast::<c_void>()).expect("non-empty"),
            )
        };
        if status != kAudioHardwareNoError {
            bail!("CoreAudio process list query failed (OSStatus {status})");
        }
        let actual = (out_size as usize) / std::mem::size_of::<AudioObjectID>();
        objects.truncate(actual);

        let own_pid = std::process::id();
        let mut users = Vec::new();
        for obj in objects {
            if !process_is_running_input(obj) {
                continue;
            }
            let Some(pid) = process_pid(obj) else { continue };
            if pid as u32 == own_pid {
                continue;
            }
            let bundle_id = process_bundle_id(obj);
            let exe_path = process_path(pid);
            if let Some(user) = user_from_macos(&bundle_id, &exe_path) {
                users.push(user);
            }
        }
        Ok(users)
    }
}

#[cfg(target_os = "windows")]
mod windows_audio {
    use anyhow::{Context, Result};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, RPC_E_CHANGED_MODE};
    use windows::Win32::Media::Audio::{
        AudioSessionStateActive, DEVICE_STATE_ACTIVE, IAudioSessionControl2,
        IAudioSessionManager2, IMMDeviceEnumerator, MMDeviceEnumerator, eCapture,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        QueryFullProcessImageNameW,
    };
    use windows::core::{Interface, PWSTR};

    use super::{MicUser, user_from_windows};

    struct ComGuard;
    impl Drop for ComGuard {
        fn drop(&mut self) {
            // SAFETY: paired with a successful CoInitializeEx on this thread.
            unsafe { CoUninitialize() };
        }
    }

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            // SAFETY: valid handle returned by OpenProcess.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }

    fn process_exe_path(pid: u32) -> String {
        // SAFETY: read-only limited query handle, closed by HandleGuard.
        let Ok(handle) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) })
        else {
            return String::new();
        };
        let _guard = HandleGuard(handle);
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` is valid for `len` u16 elements.
        let ok = unsafe {
            QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
            .is_ok()
        };
        if !ok {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..(len as usize).min(buf.len())])
    }

    pub fn mic_users() -> Result<Vec<MicUser>> {
        // SAFETY: initialize COM on this thread; released after COM interfaces drop.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let _com = if hr.is_ok() {
            Some(ComGuard)
        } else if hr == RPC_E_CHANGED_MODE {
            // Already initialized with a different apartment model (e.g. STA);
            // WASAPI calls still work, and we must not call CoUninitialize.
            None
        } else {
            hr.ok().context("could not initialize Windows COM")?;
            None
        };

        // SAFETY: COM is initialized on this thread.
        let enumerator: IMMDeviceEnumerator =
            unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
                .context("could not open Windows audio device enumerator")?;
        let devices = unsafe { enumerator.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE) }
            .context("could not list capture audio devices")?;
        let device_count = unsafe { devices.GetCount() }.unwrap_or(0);

        let own_pid = std::process::id();
        let mut users = Vec::new();
        for i in 0..device_count {
            let Ok(device) = (unsafe { devices.Item(i) }) else { continue };
            let Ok(mgr) = (unsafe { device.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) })
            else {
                continue;
            };
            let Ok(sessions) = (unsafe { mgr.GetSessionEnumerator() }) else { continue };
            let session_count = unsafe { sessions.GetCount() }.unwrap_or(0);
            for j in 0..session_count {
                let Ok(ctrl) = (unsafe { sessions.GetSession(j) }) else { continue };
                if unsafe { ctrl.GetState() }.ok() != Some(AudioSessionStateActive) {
                    continue;
                }
                let Ok(ctrl2) = ctrl.cast::<IAudioSessionControl2>() else { continue };
                let pid = unsafe { ctrl2.GetProcessId() }.unwrap_or(0);
                if pid == 0 || pid == own_pid {
                    continue;
                }
                let display = unsafe { ctrl.GetDisplayName() }
                    .ok()
                    .map(|pwstr| {
                        let text = unsafe { pwstr.to_string() }.unwrap_or_default();
                        unsafe { CoTaskMemFree(Some(pwstr.0.cast())) };
                        text
                    })
                    .unwrap_or_default();
                let exe_path = process_exe_path(pid);
                if let Some(user) = user_from_windows(&display, &exe_path) {
                    users.push(user);
                }
            }
        }
        Ok(users)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(app: &str, binary: &str) -> MicUser {
        MicUser { app: app.into(), binary: binary.into() }
    }

    fn at(secs: u64) -> Duration {
        Duration::from_secs(secs)
    }

    #[test]
    fn call_software_gets_its_usual_name() {
        assert_eq!(user("ZOOM VoiceEngine", "zoom").display_name(), "Zoom");
        assert_eq!(user("teams-for-linux", "").display_name(), "Teams");
        assert_eq!(user("Firefox", "firefox").display_name(), "Firefox");
        assert_eq!(user("Google Chrome input", "chrome").display_name(), "Chrome");
        assert_eq!(user("Audacity", "audacity").display_name(), "Audacity");
    }

    #[test]
    fn a_call_starts_after_a_few_seconds_and_ends_after_a_pause() {
        let mut watch = Watch::default();
        let zoom = [user("ZOOM VoiceEngine", "zoom")];
        assert!(watch.observe(at(0), &zoom).is_empty());
        assert!(watch.observe(at(2), &zoom).is_empty());
        assert_eq!(watch.observe(at(4), &zoom), [CallEvent::Started { app: "Zoom".into() }]);
        assert_eq!(watch.active(), ["Zoom"]);
        // Muting, a device switch: gone for a moment, back again.
        assert!(watch.observe(at(10), &[]).is_empty());
        assert!(watch.observe(at(14), &zoom).is_empty());
        assert!(watch.observe(at(20), &[]).is_empty());
        assert_eq!(watch.observe(at(23), &[]), [CallEvent::Ended { app: "Zoom".into() }]);
        assert!(watch.active().is_empty());
        assert!(watch.observe(at(40), &[]).is_empty());
    }

    #[test]
    fn a_blip_is_not_a_call() {
        let mut watch = Watch::default();
        let test = [user("Firefox", "firefox")];
        assert!(watch.observe(at(0), &test).is_empty());
        assert!(watch.observe(at(2), &[]).is_empty());
        // Back later: counted from scratch, not from the first sighting.
        assert!(watch.observe(at(5), &test).is_empty());
        assert!(watch.observe(at(7), &test).is_empty());
        assert_eq!(watch.observe(at(8), &test), [CallEvent::Started { app: "Firefox".into() }]);
    }

    #[test]
    fn several_streams_of_one_program_are_one_call() {
        let mut watch = Watch::default();
        let two = [user("ZOOM VoiceEngine", "zoom"), user("Zoom audio", "zoom")];
        watch.observe(at(0), &two);
        assert_eq!(watch.observe(at(3), &two).len(), 1);
        assert_eq!(watch.observe(at(20), &[]).len(), 1);
    }

    #[test]
    fn macos_processes_map_helpers_and_skip_system_daemons() {
        let chrome = user_from_macos(
            "com.google.Chrome.helper",
            "/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Helpers/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper",
        )
        .unwrap();
        assert_eq!(chrome.display_name(), "Chrome");

        let safari = user_from_macos(
            "com.apple.WebKit.GPU",
            "/System/Library/Frameworks/WebKit.framework/Versions/A/XPCServices/com.apple.WebKit.GPU.xpc/Contents/MacOS/com.apple.WebKit.GPU",
        )
        .unwrap();
        assert_eq!(safari.display_name(), "Safari");

        let facetime = user_from_macos("", "/usr/libexec/avconferenced").unwrap();
        assert_eq!(facetime.display_name(), "FaceTime");

        let edge = user_from_macos(
            "com.microsoft.edgemac",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        )
        .unwrap();
        assert_eq!(edge.display_name(), "Edge");

        let custom = user_from_macos(
            "org.audacityteam.audacity",
            "/Applications/Audacity.app/Contents/MacOS/Audacity",
        )
        .unwrap();
        assert_eq!(custom.display_name(), "Audacity");

        assert!(user_from_macos("com.apple.corespeechd", "/System/Library/PrivateFrameworks/CoreSpeech.framework/corespeechd").is_none());
        assert!(user_from_macos("com.apple.systempreferences", "/System/Applications/System Settings.app/Contents/MacOS/System Settings").is_none());

        // Switching between Safari and WebKit.GPU stays one call.
        let mut watch = Watch::default();
        let main_safari = user_from_macos("com.apple.Safari", "/Applications/Safari.app/Contents/MacOS/Safari").unwrap();
        watch.observe(at(0), &[main_safari]);
        assert_eq!(
            watch.observe(at(3), &[safari]),
            [CallEvent::Started { app: "Safari".into() }]
        );
    }

    #[test]
    fn windows_sessions_extract_exe_and_skip_system_processes() {
        let zoom = user_from_windows("", r"C:\Users\Alice\AppData\Roaming\Zoom\bin\Zoom.exe").unwrap();
        assert_eq!(zoom.display_name(), "Zoom");

        let teams = user_from_windows(
            "@%SystemRoot%\\System32\\AudioSrv.Dll,-202",
            r"C:\Program Files\WindowsApps\MSTeams_24124.2315\ms-teams.exe",
        )
        .unwrap();
        assert_eq!(teams.display_name(), "Teams");

        let webex = user_from_windows("", r"C:\Users\Alice\AppData\Local\CiscoSparkLauncher\CiscoCollabHost.exe").unwrap();
        assert_eq!(webex.display_name(), "Webex");

        let edge = user_from_windows("Microsoft Edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe").unwrap();
        assert_eq!(edge.display_name(), "Edge");

        assert!(user_from_windows("", r"C:\Windows\System32\svchost.exe").is_none());
        assert!(user_from_windows("", r"C:\Windows\System32\audiodg.exe").is_none());
        assert!(user_from_windows("", r"C:\Windows\System32\rundll32.exe").is_none());
    }
}
