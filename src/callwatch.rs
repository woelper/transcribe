//! Noticing calls: another app (Zoom, Teams, a browser with Meet) starts
//! using the microphone, and later stops.
//!
//! The sound server knows which programs are recording from which input.
//! [`mic_users`] asks it; [`Watch`] turns a series of those answers into
//! "a call started" and "the call ended", ignoring blips — an app that
//! opens the microphone for a second to test it, or reopens it when the
//! device changes mid-call.
//!
//! Linux only for now (PulseAudio and PipeWire). macOS would ask CoreAudio
//! whether the input device is running somewhere, Windows the
//! CapabilityAccessManager consent store — not done yet.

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
    /// A short name to show: "Zoom", "Teams", "Firefox" — the call
    /// software people know, else what the program calls itself.
    pub fn display_name(&self) -> String {
        let haystack = format!("{} {}", self.app, self.binary).to_lowercase();
        for (needle, name) in KNOWN_APPS {
            if haystack.contains(needle) {
                return (*name).to_owned();
            }
        }
        if !self.app.is_empty() { self.app.clone() } else { self.binary.clone() }
    }

    /// Calls are told apart by program, not by stream: one call often
    /// records with more than one.
    fn key(&self) -> String {
        if self.binary.is_empty() { self.app.to_lowercase() } else { self.binary.to_lowercase() }
    }
}

/// Substrings of program names → the name people know. Browsers stand
/// for whatever call runs in them (Meet, Teams or Jitsi on the web).
const KNOWN_APPS: &[(&str, &str)] = &[
    ("zoom", "Zoom"),
    ("teams", "Teams"),
    ("webex", "Webex"),
    ("skype", "Skype"),
    ("slack", "Slack"),
    ("discord", "Discord"),
    ("signal", "Signal"),
    ("element", "Element"),
    ("jitsi", "Jitsi"),
    ("whatsapp", "WhatsApp"),
    ("telegram", "Telegram"),
    ("firefox", "Firefox"),
    ("chromium", "Chromium"),
    ("chrome", "Chrome"),
    ("brave", "Brave"),
    ("msedge", "Edge"),
    ("microsoft-edge", "Edge"),
    ("vivaldi", "Vivaldi"),
    ("opera", "Opera"),
];

/// Programs that record but never hold calls: level meters of sound
/// settings and mixers. Lowercase substrings of the app or binary name.
const NOT_CALLS: &[&str] = &[
    "pavucontrol",
    "gnome-control-center",
    "plasma-pa",
    "kmix",
    "pulseeffects",
    "easyeffects",
    "speech-dispatcher",
];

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

#[cfg(not(target_os = "linux"))]
pub fn mic_users() -> Result<Vec<MicUser>> {
    anyhow::bail!("noticing calls is not supported on this system yet")
}

/// Whether [`mic_users`] can work here at all.
pub fn supported() -> bool {
    #[cfg(target_os = "linux")]
    {
        pulseaudio::socket_path_from_env().is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
mod pulse {
    use std::ffi::CString;
    use std::io::BufReader;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use anyhow::{Context, Result};
    use pulseaudio::protocol::{self, Prop};

    use super::{MicUser, NOT_CALLS};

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
            let lower = format!("{app} {binary}").to_lowercase();
            if media.contains("peak detect") || NOT_CALLS.iter().any(|n| lower.contains(n)) {
                continue;
            }
            users.push(MicUser { app, binary });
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
}
