#![windows_subsystem = "windows"] // no console window behind the app on Windows

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;
use egui_phosphor::fill::{
    ARROWS_CLOCKWISE, BOOK_OPEN, BROADCAST, CHAT, CHECK, CLOCK_COUNTER_CLOCKWISE, COPY, DOWNLOAD_SIMPLE,
    EAR, FLOPPY_DISK, FOLDER_OPEN, LIST_BULLETS, MAGNIFYING_GLASS, MICROPHONE, NOTE_PENCIL, PHONE, RECORD, STOP, TRASH,
    SPEAKER_HIGH, USERS, WARNING,
};
use transcribe::auto;
use transcribe::{ask, calendar, callwatch, library};
use transcribe::device::{self, Device};
use transcribe::diarize::SpeakerProfile;
use transcribe::download::{
    DEFAULT_SUMMARY_MODEL, DIARIZATION_MODELS, SUMMARY_MODELS, VAD_MODEL_FILE, summary_model_by_name,
    VAD_MODEL_URL, SPEECH_MODELS, model_by_name,
};
use transcribe::recorder::{self, CallRecorder, Recorder};
use transcribe::{settings, transcripts};
use transcribe::{DiarizeModels, Engine, Options, Progress, SpeakerVoice, Transcript};

const DEFAULT_MODEL: &str = "large-v3-turbo";

const MIC_PLIST_ERROR: &str = "error: this app bundle was built without microphone access \
    (missing NSMicrophoneUsageDescription) — macOS would kill it when recording starts. \
    Rebuild the bundle with ./bundle.sh instead of `cargo bundle`";

fn main() -> eframe::Result {
    // First, while this is the only thread: it may set an env variable.
    recorder::init();
    // Log file next to the exe (see applog), and every panic into it.
    let log_path = transcribe::applog::init();
    transcribe::applog::log_panics();
    log::info!(
        "transcribe-gui {} starting on {} {}; exe {:?}; log {:?}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::current_exe().ok(),
        log_path
    );
    // Same icon as the .app bundle; on macOS eframe applies it to the
    // Dock, so the binary looks right even when run outside the bundle.
    let icon = egui::IconData {
        rgba: include_bytes!("../../assets/icon-256.rgba").to_vec(),
        width: 256,
        height: 256,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([860.0, 640.0])
            .with_icon(icon)
            // Wayland ignores with_icon: the dock/taskbar icon comes from
            // the desktop entry whose name matches this app id (see
            // install-linux.sh). On X11 it sets WM_CLASS for the same lookup.
            .with_app_id("transcribe"),
        ..Default::default()
    };
    eframe::run_native(
        "transcribe",
        options,
        Box::new(|cc| {
            setup_theme(&cc.egui_ctx);
            Ok(Box::new(App::new()))
        }),
    )
}

// The palette, lifted from the design reference: white cards floating on
// a lavender ground, one violet accent, green for anything live (levels,
// toggles), red for recording.
const TEXT: egui::Color32 = egui::Color32::from_rgb(0x26, 0x28, 0x3d);
const GROUND: egui::Color32 = egui::Color32::from_rgb(0xf1, 0xf2, 0xf9);
const CARD: egui::Color32 = egui::Color32::WHITE;
const FIELD: egui::Color32 = egui::Color32::from_rgb(0xf3, 0xf4, 0xfa);
const BUTTON: egui::Color32 = egui::Color32::from_rgb(0xec, 0xee, 0xf6);
const BUTTON_HOVER: egui::Color32 = egui::Color32::from_rgb(0xe1, 0xe4, 0xf1);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(0x6c, 0x5c, 0xe7);
const ACCENT_SOFT: egui::Color32 = egui::Color32::from_rgb(0xe9, 0xe6, 0xfb);
const GREEN: egui::Color32 = egui::Color32::from_rgb(0x2b, 0xd8, 0x8f);
const RED: egui::Color32 = egui::Color32::from_rgb(0xef, 0x50, 0x6e);
const TRACK_OFF: egui::Color32 = egui::Color32::from_rgb(0xd8, 0xdb, 0xe8);
/// Faint outline on buttons and dropdowns.
const FRAME: egui::Color32 = egui::Color32::from_rgb(0xdd, 0xe0, 0xec);
/// Memory bar in the model picker.
const MEMORY: egui::Color32 = egui::Color32::from_rgb(0xf5, 0xa6, 0x23);
const SHADOW: egui::Color32 = egui::Color32::from_rgba_premultiplied(5, 5, 8, 16);
/// Popups float above cards, so they need a deeper shadow than the cards.
const POPUP_SHADOW: egui::Color32 = egui::Color32::from_rgba_premultiplied(8, 8, 14, 64);

/// White rounded card with a soft drop shadow — the base surface every
/// panel and window sits on.
fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD)
        .corner_radius(egui::CornerRadius::same(16))
        .shadow(egui::Shadow { offset: [0, 2], blur: 8, spread: 0, color: SHADOW })
        .inner_margin(egui::Margin::same(14))
}

/// Corner radius shared by buttons, fields, and progress bars.
const WIDGET_RADIUS: u8 = 12;

/// How many input-level samples the meter keeps. The UI repaints every
/// 100 ms while the mic is open, so this is about two seconds.
const LEVEL_HISTORY: usize = 20;

/// A rolling bar chart of recent input level, in place of a single bar.
/// One bar says whether sound is arriving *now*, which flickers through
/// the gaps between words; a couple of seconds of history shows at a
/// glance that the mic is live, roughly how loud, and whether anything
/// has been said lately.
///
/// Drawn with the painter rather than a plotting crate: it is a dozen
/// rectangles, and `model_row` already draws its rating bars this way.
fn level_meter(ui: &mut egui::Ui, history: &VecDeque<f32>, fill: egui::Color32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(80.0, 20.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, WIDGET_RADIUS as f32, TRACK_OFF);
    let gap = 1.0;
    let width = (rect.width() - gap * (LEVEL_HISTORY - 1) as f32) / LEVEL_HISTORY as f32;
    let inset = 2.0;
    let tallest = rect.height() - inset * 2.0;
    // Newest on the right, so a partly filled history grows leftwards
    // instead of jumping when it finally wraps.
    let count = history.len();
    for (i, &level) in history.iter().enumerate() {
        let from_right = (count - i) as f32;
        let x = rect.right() - inset - from_right * width - (from_right - 1.0) * gap;
        if x < rect.left() + inset {
            continue;
        }
        // The same 4x scaling the single-bar meter used, and at least a
        // sliver so silence reads as "capturing, quiet" not "dead".
        let height = ((level * 4.0).clamp(0.0, 1.0) * tallest).max(1.0);
        let bar = egui::Rect::from_min_size(
            egui::pos2(x, rect.bottom() - inset - height),
            egui::vec2(width, height),
        );
        painter.rect_filled(bar, 1.0, fill);
    }
    response
}

/// Progress bar with the same rounding as the buttons (egui's default is
/// a pill).
fn progress_bar(fraction: f32) -> egui::ProgressBar {
    egui::ProgressBar::new(fraction).corner_radius(egui::CornerRadius::same(WIDGET_RADIUS))
}

/// Layout of the model picker's rows: name and size on the left, three
/// rating bars on the right.
const MODEL_ROW_WIDTH: f32 = 380.0;
const MODEL_ROW_HEIGHT: f32 = 32.0;
const MODEL_BARS_LEFT: f32 = 218.0;
const MODEL_BAR_WIDTH: f32 = 42.0;
const MODEL_BAR_GAP: f32 = 12.0;

/// Column titles above the rating bars in the model picker.
fn model_rows_header(ui: &mut egui::Ui) {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(MODEL_ROW_WIDTH, 16.0), egui::Sense::hover());
    let font = egui::TextStyle::Small.resolve(ui.style());
    for (i, title) in ["accuracy", "speed", "memory"].into_iter().enumerate() {
        let x = rect.left() + MODEL_BARS_LEFT + i as f32 * (MODEL_BAR_WIDTH + MODEL_BAR_GAP);
        ui.painter().text(
            egui::pos2(x + MODEL_BAR_WIDTH / 2.0, rect.center().y),
            egui::Align2::CENTER_CENTER,
            title,
            font.clone(),
            ui.visuals().weak_text_color(),
        );
    }
}

/// One selectable row of the model picker: installed/download icon and
/// name, size and caveat underneath, and bars for accuracy, speed, and
/// memory (relative to the largest model) so the tradeoff is visible.
fn model_row(
    ui: &mut egui::Ui,
    model: &transcribe::download::SpeechModel,
    selected: bool,
    installed: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(MODEL_ROW_WIDTH, MODEL_ROW_HEIGHT),
        egui::Sense::click(),
    );
    let painter = ui.painter();
    let radius = egui::CornerRadius::same(10);
    if selected {
        painter.rect_filled(rect, radius, ACCENT_SOFT);
    } else if response.hovered() {
        painter.rect_filled(rect, radius, BUTTON_HOVER);
    }

    let icon = if installed { CHECK } else { DOWNLOAD_SIMPLE };
    let body = egui::TextStyle::Body.resolve(ui.style());
    let small = egui::TextStyle::Small.resolve(ui.style());
    let left = rect.left() + 10.0;
    // Text stays in its column; a long caveat is cut rather than
    // running into the bars.
    let text_clip = egui::Rect::from_min_max(
        rect.min,
        egui::pos2(rect.left() + MODEL_BARS_LEFT - 8.0, rect.max.y),
    );
    let text_painter = painter.with_clip_rect(text_clip);
    text_painter.text(
        egui::pos2(left, rect.top() + 2.0),
        egui::Align2::LEFT_TOP,
        format!("{icon} {}", model.name),
        body,
        TEXT,
    );
    let detail = if model.note.is_empty() {
        model.size_label()
    } else {
        format!("{} · {}", model.size_label(), model.note)
    };
    text_painter.text(
        egui::pos2(left, rect.bottom() - 2.0),
        egui::Align2::LEFT_BOTTOM,
        detail,
        small,
        ui.visuals().weak_text_color(),
    );

    let largest = SPEECH_MODELS.iter().map(|m| m.mb).max().unwrap_or(1) as f32;
    let bars = [
        (model.accuracy, ACCENT),
        (model.speed, GREEN),
        (model.mb as f32 / largest, MEMORY),
    ];
    for (i, (fraction, color)) in bars.into_iter().enumerate() {
        let x = rect.left() + MODEL_BARS_LEFT + i as f32 * (MODEL_BAR_WIDTH + MODEL_BAR_GAP);
        let track = egui::Rect::from_min_size(
            egui::pos2(x, rect.center().y - 3.0),
            egui::vec2(MODEL_BAR_WIDTH, 6.0),
        );
        painter.rect_filled(track, 3.0, TRACK_OFF);
        let fill = egui::Rect::from_min_size(
            track.min,
            egui::vec2(MODEL_BAR_WIDTH * fraction.clamp(0.05, 1.0), 6.0),
        );
        painter.rect_filled(fill, 3.0, color);
    }
    response
}

/// Solid filled button with white text, for accented actions.
fn filled_button(text: String, fill: egui::Color32) -> egui::Button<'static> {
    egui::Button::new(
        egui::RichText::new(text)
            .color(egui::Color32::WHITE)
            .family(egui::FontFamily::Name("plex-medium".into())),
    )
    .fill(fill)
    .stroke(egui::Stroke::NONE)
}

/// Violet button for the one action that matters in a view.
fn primary_button(text: String) -> egui::Button<'static> {
    filled_button(text, ACCENT)
}

/// Animated on/off switch, green when on — replaces checkboxes to match
/// the reference. The label toggles too.
fn toggle(ui: &mut egui::Ui, on: &mut bool, label: &str) -> egui::Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        let size = egui::vec2(36.0, 20.0);
        let (rect, mut response) = ui.allocate_exact_size(size, egui::Sense::click());
        let text = ui.add(egui::Label::new(label).sense(egui::Sense::click()));
        if response.clicked() || text.clicked() {
            *on = !*on;
            response.mark_changed();
        }
        if ui.is_rect_visible(rect) {
            let t = ui.ctx().animate_bool_responsive(response.id, *on);
            let radius = rect.height() / 2.0;
            ui.painter().rect_filled(rect, radius, TRACK_OFF.lerp_to_gamma(GREEN, t));
            let x = egui::lerp(rect.left() + radius..=rect.right() - radius, t);
            let knob = egui::pos2(x, rect.center().y);
            ui.painter().circle_filled(knob, radius - 3.0, egui::Color32::WHITE);
        }
        response | text
    })
    .inner
}

/// IBM Plex typography over the reference palette, with roomy rounded
/// borderless widgets and soft shadows.
/// The app's fonts: IBM Plex for text, Phosphor for icons, in every
/// family that renders either.
fn font_definitions() -> egui::FontDefinitions {
    use egui::FontFamily;

    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "plex-sans".into(),
        egui::FontData::from_static(include_bytes!("../../assets/fonts/IBMPlexSans-Regular.ttf"))
            .into(),
    );
    fonts.font_data.insert(
        "plex-sans-medium".into(),
        egui::FontData::from_static(include_bytes!("../../assets/fonts/IBMPlexSans-Medium.ttf"))
            .into(),
    );
    fonts.font_data.insert(
        "plex-mono".into(),
        egui::FontData::from_static(include_bytes!("../../assets/fonts/IBMPlexMono-Regular.ttf"))
            .into(),
    );
    fonts
        .families
        .get_mut(&FontFamily::Proportional)
        .unwrap()
        .insert(0, "plex-sans".into());
    fonts
        .families
        .get_mut(&FontFamily::Monospace)
        .unwrap()
        .insert(0, "plex-mono".into());
    fonts.families.insert(
        FontFamily::Name("plex-medium".into()),
        vec!["plex-sans-medium".into(), "plex-sans".into()],
    );
    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Fill);
    // add_to_fonts (0.13) extends Proportional and nothing else, so every
    // other family needs the icon font appended by hand or its icons come
    // out as tofu squares: the medium family for "{STOP} Stop" on filled
    // buttons, and Monospace for "{MICROPHONE} recording 00:12".
    for family in [FontFamily::Name("plex-medium".into()), FontFamily::Monospace] {
        fonts.families.get_mut(&family).unwrap().push("phosphor".into());
    }
    fonts
}

fn setup_theme(ctx: &egui::Context) {
    use egui::{CornerRadius, FontFamily, FontId, Shadow, Stroke, TextStyle, vec2};

    ctx.set_fonts(font_definitions());

    ctx.set_theme(egui::ThemePreference::Light);
    let mut style = (*ctx.style_of(egui::Theme::Light)).clone();
    style.text_styles = [
        (TextStyle::Heading, FontId::new(18.0, FontFamily::Name("plex-medium".into()))),
        (TextStyle::Body, FontId::new(14.5, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(14.5, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
    ]
    .into();
    style.spacing.item_spacing = vec2(10.0, 10.0);
    style.spacing.button_padding = vec2(14.0, 7.0);
    style.spacing.interact_size = vec2(40.0, 32.0);

    let mut v = egui::Visuals::light();
    v.override_text_color = Some(TEXT);
    v.panel_fill = GROUND;
    v.window_fill = CARD;
    v.window_stroke = Stroke::NONE;
    v.window_corner_radius = CornerRadius::same(16);
    v.window_shadow = Shadow { offset: [0, 8], blur: 32, spread: 0, color: SHADOW };
    v.popup_shadow = Shadow { offset: [0, 8], blur: 28, spread: 0, color: POPUP_SHADOW };
    v.extreme_bg_color = FIELD; // text-edit backgrounds, progress troughs
    v.faint_bg_color = FIELD;
    v.selection.bg_fill = ACCENT_SOFT;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    for w in [
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = CornerRadius::same(WIDGET_RADIUS);
        w.bg_stroke = Stroke::new(1.0, FRAME); // faint outline on every button
        w.expansion = 0.0;
    }
    v.widgets.noninteractive.corner_radius = CornerRadius::same(WIDGET_RADIUS);
    v.widgets.noninteractive.bg_stroke = Stroke::NONE; // no separators/outlines
    v.widgets.inactive.weak_bg_fill = BUTTON;
    v.widgets.inactive.bg_fill = BUTTON;
    v.widgets.hovered.weak_bg_fill = BUTTON_HOVER;
    v.widgets.hovered.bg_fill = BUTTON_HOVER;
    v.widgets.active.weak_bg_fill = ACCENT_SOFT;
    v.widgets.active.bg_fill = ACCENT_SOFT;
    v.widgets.open.weak_bg_fill = BUTTON_HOVER;
    v.widgets.open.bg_fill = BUTTON_HOVER;
    style.visuals = v;
    ctx.set_style_of(egui::Theme::Light, style);
}

/// Run a worker's body so that a panic in it becomes an error shown in
/// the status bar (the panic hook has logged the details) instead of a
/// dead thread and a UI waiting forever.
fn guarded<T>(work: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            Err(anyhow::anyhow!("internal error: {message} (details in transcribe.log)"))
        }
    }
}

/// Turning a stopped recording into 16 kHz samples, off the UI thread.
struct Finishing {
    fraction: f32,
    secs: f64,
    result: Option<anyhow::Result<Takes>>,
}

/// A manual recording in progress: the microphone alone, or a call (the
/// microphone and the computer's sound as two tracks, see `transcribe::call`).
enum Capture {
    Mic(Recorder),
    Call(CallRecorder),
}

impl Capture {
    fn level(&self) -> f32 {
        match self {
            Capture::Mic(r) => r.level(),
            Capture::Call(c) => c.level(),
        }
    }

    /// The computer's sound, for a call.
    fn system_level(&self) -> Option<f32> {
        match self {
            Capture::Mic(_) => None,
            Capture::Call(c) => Some(c.system_level()),
        }
    }

    fn duration_secs(&self) -> f64 {
        match self {
            Capture::Mic(r) => r.duration_secs(),
            Capture::Call(c) => c.duration_secs(),
        }
    }

    fn error(&self) -> Option<String> {
        match self {
            Capture::Mic(r) => r.error(),
            Capture::Call(c) => c.error(),
        }
    }
}

/// Noticing calls and reading the calendar (see `transcribe::callwatch`
/// and `transcribe::calendar`).
#[derive(Default)]
struct Calls {
    watcher: Option<callwatch::Watcher>,
    feed: Option<calendar::Feed>,
    show: bool,
    /// The calendar link as typed, before it is loaded.
    url_input: String,
    /// A call noticed and offered for recording.
    offer: Option<Offer>,
    /// The recording in progress follows this call: it stops when the
    /// program lets go of the microphone.
    following: Option<Following>,
    /// A followed call that ended: being finished and transcribed, then
    /// filed into the history.
    filing: Option<(Filing, Following)>,
}

struct Offer {
    app: String,
    event: Option<calendar::Event>,
}

/// A call being recorded on the user's say-so.
#[derive(Clone)]
struct Following {
    app: String,
    /// The calendar's title for it, else "Zoom call".
    title: String,
    /// When recording started, `YYYY-MM-DD HH:MM`.
    date: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Filing {
    /// The recording is being resampled.
    Finishing,
    /// It is being transcribed.
    Transcribing,
}

/// Width of the Ask window.
const ASK_WIDTH: f32 = 580.0;

/// Asking questions about meetings (see `transcribe::ask`).
#[derive(Default)]
struct AskUi {
    show: bool,
    input: String,
    /// All meetings in History, rather than the transcript in the editor.
    all: bool,
    turns: Vec<Turn>,
    job: Option<Arc<Mutex<AskJob>>>,
    /// Asked before the summary model was on disk: ask once it is.
    pending: bool,
}

/// One question and its answer.
struct Turn {
    question: String,
    answer: String,
    sources: Vec<ask::Source>,
    failed: bool,
}

/// An answer being worked out on a worker thread.
#[derive(Default)]
struct AskJob {
    status: String,
    partial: String,
    result: Option<anyhow::Result<ask::Answer>>,
}

/// A finished recording at 16 kHz: one track, or a call's two.
enum Takes {
    Mono(Vec<f32>),
    Call { me: Vec<f32>, them: Vec<f32> },
}

/// An action that would throw away the current, untranscribed recording.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Discard {
    Record,
    OpenFile,
}

/// Extensions offered by the file dialogs. Containers symphonia demuxes
/// itself plus common video ones; codecs it lacks fall back to ffmpeg
/// (see `transcribe::decode_to_mono_16k`).
const AUDIO_EXTENSIONS: &[&str] = &["mp3", "m4a", "aac", "wav", "flac", "ogg", "oga", "opus", "wma"];
const VIDEO_EXTENSIONS: &[&str] = &["mkv", "webm", "mp4", "m4v", "mov", "avi", "ts", "wmv"];
const MEDIA_EXTENSIONS: &[&str] = &[
    "mp3", "m4a", "aac", "wav", "flac", "ogg", "oga", "opus", "wma", "mkv", "webm", "mp4", "m4v",
    "mov", "avi", "ts", "wmv",
];

/// What gets transcribed: a loaded file or an in-memory recording.
enum Source {
    File(PathBuf),
    /// `them` is the computer's sound of a call recording; `samples` is
    /// then the microphone.
    Recording { samples: Arc<Vec<f32>>, them: Option<Arc<Vec<f32>>>, secs: f64 },
}

impl Source {
    fn label(&self) -> String {
        match self {
            Source::File(path) => path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            // Past tense: this is the finished take sitting in memory. The
            // live counter while the mic is open says "recording" instead,
            // and the two were indistinguishable.
            Source::Recording { secs, them: None, .. } => {
                format!("recorded ({})", format_mmss(*secs))
            }
            Source::Recording { secs, them: Some(_), .. } => {
                format!("recorded call ({})", format_mmss(*secs))
            }
        }
    }
}

/// State written by the worker thread and read by the UI each frame.
#[derive(Default)]
struct Job {
    status: String,
    percent: Option<i32>,
    /// When whisper started decoding — basis for the ETA.
    transcribe_started: Option<std::time::Instant>,
    /// Segments streamed while whisper is still decoding; replaced by the
    /// authoritative formatted transcript when the job finishes.
    live: String,
    result: Option<anyhow::Result<Transcript>>,
}

/// State of a model download running in a background thread.
struct Download {
    /// What is being fetched, as shown in the status line, e.g.
    /// "model tiny" or "speaker detection models".
    what: String,
    started: std::time::Instant,
    done: u64,
    total: Option<u64>,
    result: Option<anyhow::Result<()>>,
}

struct App {
    source: Option<Source>,
    devices: Vec<String>,
    device: Option<String>, // None = system default input
    recorder: Option<Capture>,
    /// Record the computer's sound too, as the other side of a call.
    record_call: bool,
    /// Whether this machine can record its own sound at all; the call
    /// toggle is only offered then.
    system_audio: bool,
    /// Recent levels of the computer's sound while recording a call.
    system_level_history: VecDeque<f32>,
    calls: Calls,
    /// A stopped recording being resampled on a worker thread.
    finishing: Option<Arc<Mutex<Finishing>>>,
    diarize: bool,
    timestamps: bool,
    transcript: String,
    status: String,
    job: Option<Arc<Mutex<Job>>>,
    // Resolved at startup: a bundled .app launches with cwd = "/",
    // so relative model paths would not work there.
    models_dir: Option<PathBuf>,
    vocabulary: String,
    vocabulary_path: PathBuf,
    show_vocabulary: bool,
    /// Free-form notes about the current recording (meeting name, speakers,
    /// topics) — folded into the whisper prompt for this transcription only.
    context: String,
    model: String,
    /// Recent input levels, newest last — see [`level_meter`].
    level_history: VecDeque<f32>,
    /// Whether the window was minimized or covered last frame, so the
    /// change is logged once rather than every frame.
    hidden: bool,
    /// Chat model the Summarize button runs, by name in [`SUMMARY_MODELS`].
    summary_model: String,
    download: Option<Arc<Mutex<Download>>>,
    show_speakers: bool,
    /// How many people are in the recording (None = automatic, up to 8).
    /// Junk clusters fold into the real speakers when this is set right.
    max_speakers: Option<usize>,
    profiles: Vec<SpeakerProfile>,
    speakers_path: PathBuf,
    enroll_name: String,
    enroll_recorder: Option<Recorder>,
    enroll_from: String,
    enroll_to: String,
    enroll_job: Option<Arc<Mutex<Enroll>>>,
    /// Speakers of the last finished transcript, for post-hoc renaming.
    speaker_voices: Vec<SpeakerVoice>,
    rename_inputs: Vec<String>,
    show_rename: bool,
    enroll_on_rename: bool,
    summary: String,
    show_summary: bool,
    summary_job: Option<Arc<Mutex<Summary>>>,
    /// Summarize was clicked before the summary model was on disk; start
    /// summarizing as soon as its download finishes.
    summarize_pending: bool,
    /// Whether the current source has been transcribed. A recording that
    /// hasn't been would be lost by recording or opening something else,
    /// so those ask first.
    source_transcribed: bool,
    /// Whether the transcript in the editor has been saved since it last
    /// changed; recording or opening something else clears it.
    transcript_saved: bool,
    /// Which action is waiting for the user to confirm discarding an
    /// untranscribed recording.
    confirm_discard: Option<Discard>,
    /// Auto mode: listening for meetings on its own.
    auto: Auto,
    show_history: bool,
    /// History search: what was typed, and the matches (path and the line
    /// that matched) while it is not empty.
    history_query: String,
    history_found: Option<Vec<(PathBuf, String)>>,
    ask: AskUi,
    /// Meetings auto mode has filed, newest first; re-read when the
    /// history window opens and whenever a new one is saved.
    history: Vec<transcripts::Saved>,
    transcripts_dir: PathBuf,
    /// What carries over to the next run (the chosen model).
    settings: settings::Settings,
    settings_path: PathBuf,
    /// GPUs this build can run the models on; empty in a CPU-only build,
    /// which then shows no device picker at all.
    gpus: Vec<device::Gpu>,
    /// Where the speech and summary models run.
    compute: Device,
}

/// Auto mode's side of the app: the capture stream on this thread, the
/// worker that turns it into filed meetings, and what it reports back.
#[derive(Default)]
struct Auto {
    /// Set while the toggle is on. The worker can still be finishing a
    /// meeting after this goes false.
    on: bool,
    /// Capture stream. Lives here because a cpal stream can't move
    /// between threads, and it owns the channel to the worker — so
    /// dropping it both stops the input and tells the worker to finish.
    recorder: Option<Recorder>,
    worker: Option<std::thread::JoinHandle<()>>,
    status: Arc<Mutex<auto::Status>>,
    /// Last live transcript mirrored into the editor, so the editor is
    /// only overwritten when the worker actually produced new text.
    mirrored: String,
    /// Silence that ends a meeting, in seconds.
    gap_secs: f64,
    /// Meetings filed this session, to notice when to re-read the history.
    saved: usize,
}

/// A file-based enrollment running in a background thread (decoding and
/// VAD over a long recording can take a while).
struct Enroll {
    name: String,
    result: Option<anyhow::Result<Vec<f32>>>,
}

/// A summarization running in a background thread.
struct Summary {
    /// Partial summary text, streamed in as it generates.
    live: String,
    result: Option<anyhow::Result<String>>,
}

impl App {
    fn new() -> Self {
        // Fall back to the per-user directory so a released app that lives
        // outside the repo can still download models into a known place.
        let models_dir = transcribe::find_models_dir().or_else(transcribe::default_models_dir);
        let vocabulary_path = transcribe::vocabulary_path();
        let speakers_path = transcribe::speakers_path();
        let profiles = transcribe::load_speaker_profiles(&speakers_path).unwrap_or_default();
        // Pick up where the last run left off.
        let settings_path = settings::settings_path();
        let settings = settings::load(&settings_path);
        let model = remembered_model(&settings);
        let summary_model = remembered_summary_model(&settings);
        // Not in tests: the screenshots must not depend on the hardware
        // they are rendered on.
        let gpus = if cfg!(test) { Vec::new() } else { device::gpus() };
        let compute = remembered_device(&settings, &gpus);
        let system_audio = !cfg!(test) && recorder::system_audio_available();
        log::info!("compute device {compute}; {} GPU(s) usable", gpus.len());
        log::info!("models dir {models_dir:?}; {} enrolled speaker(s)", profiles.len());
        let status = match &models_dir {
            None => "error: models/ directory not found — run the download \
                scripts and keep the app inside the repo (or put a models/ \
                folder next to it)"
                .into(),
            Some(_) => String::new(),
        };
        let mut app = Self {
            source: None,
            devices: recorder::input_devices(),
            device: None,
            recorder: None,
            record_call: settings.record_call && system_audio,
            system_audio,
            system_level_history: VecDeque::new(),
            calls: Calls {
                url_input: settings.calendar_url.clone().unwrap_or_default(),
                ..Calls::default()
            },
            finishing: None,
            diarize: false,
            timestamps: false,
            transcript: String::new(),
            status,
            job: None,
            models_dir,
            vocabulary: std::fs::read_to_string(&vocabulary_path).unwrap_or_default(),
            vocabulary_path,
            show_vocabulary: false,
            context: String::new(),
            model,
            level_history: VecDeque::new(),
            hidden: false,
            summary_model,
            download: None,
            show_speakers: false,
            max_speakers: None,
            profiles,
            speakers_path,
            enroll_name: String::new(),
            enroll_recorder: None,
            enroll_from: String::new(),
            enroll_to: String::new(),
            enroll_job: None,
            speaker_voices: Vec::new(),
            rename_inputs: Vec::new(),
            show_rename: false,
            enroll_on_rename: true,
            summary: String::new(),
            show_summary: false,
            summary_job: None,
            summarize_pending: false,
            source_transcribed: false,
            transcript_saved: true,
            confirm_discard: None,
            auto: Auto {
                gap_secs: auto::Config::default().gap_secs,
                ..Auto::default()
            },
            show_history: false,
            history_query: String::new(),
            history_found: None,
            ask: AskUi { all: true, ..AskUi::default() },
            history: Vec::new(),
            transcripts_dir: transcripts::transcripts_dir(),
            settings,
            settings_path,
            gpus,
            compute,
        };
        // A fresh install has no model yet: fetch the default one right
        // away instead of waiting for the user to pick one.
        app.start_download_if_missing();
        app
    }

    /// Enroll from an existing audio file, optionally restricted to a
    /// time range where only this person speaks.
    fn start_file_enrollment(&mut self, path: PathBuf) {
        let Some(dir) = self.models_dir.clone() else {
            self.status = "error: models/ directory not found".into();
            return;
        };
        let from = match parse_time(&self.enroll_from) {
            Err(input) => {
                self.status = format!("error: can't parse start time \"{input}\" — use mm:ss");
                return;
            }
            Ok(t) => t,
        };
        let to = match parse_time(&self.enroll_to) {
            Err(input) => {
                self.status = format!("error: can't parse end time \"{input}\" — use mm:ss");
                return;
            }
            Ok(t) => t,
        };

        let job = Arc::new(Mutex::new(Enroll {
            name: self.enroll_name.trim().to_owned(),
            result: None,
        }));
        self.enroll_job = Some(job.clone());
        std::thread::spawn(move || {
            let result = guarded(|| {
                let samples = transcribe::decode_to_mono_16k(&path)?;
                let rate = 16_000f64;
                let lo = (from.unwrap_or(0.0) * rate) as usize;
                let hi = to.map_or(samples.len(), |t| (t * rate) as usize).min(samples.len());
                anyhow::ensure!(lo < hi, "the time range contains no audio");
                transcribe::diarize::voice_embedding(
                    &samples[lo..hi],
                    16_000,
                    &dir.join("segmentation-3.0.onnx"),
                    &dir.join("wespeaker_en_voxceleb_CAM++.onnx"),
                )
            });
            job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
        });
    }

    /// Collect a finished file enrollment; returns whether one is running.
    fn poll_enrollment(&mut self) -> bool {
        let Some(job) = self.enroll_job.clone() else {
            return false;
        };
        let mut job = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match job.result.take() {
            Some(Ok(embedding)) => {
                self.profiles.retain(|p| p.name != job.name);
                self.profiles.push(SpeakerProfile {
                    name: job.name.clone(),
                    embedding,
                });
                match transcribe::save_speaker_profiles(&self.speakers_path, &self.profiles) {
                    Ok(()) => {
                        self.status = format!("enrolled {}", job.name);
                        self.enroll_name.clear();
                        self.enroll_from.clear();
                        self.enroll_to.clear();
                    }
                    Err(e) => self.status = format!("error: {e:#}"),
                }
                self.enroll_job = None;
                false
            }
            Some(Err(e)) => {
                log::error!("enrollment failed: {e:#}");
                self.status = format!("error: enrollment failed: {e:#}");
                self.enroll_job = None;
                false
            }
            None => true,
        }
    }

    /// Keep the chosen model for the next run. A settings file that can't
    /// be written is worth a line in the log, not an error in the user's
    /// face — nothing about this run depends on it.
    fn remember_model(&mut self) {
        if self.settings.model.as_deref() == Some(self.model.as_str()) {
            return;
        }
        self.settings.model = Some(self.model.clone());
        if let Err(e) = settings::save(&self.settings_path, &self.settings) {
            log::error!("could not save settings: {e:#}");
        }
    }

    /// The summary-model dropdown. It belongs beside the speech-model one
    /// rather than in the Summary window: that window only opens once a
    /// summary is already running, so a picker inside it could not be
    /// reached until after the first summary had downloaded and run with
    /// whatever the default was.
    fn summary_model_picker(&mut self, ui: &mut egui::Ui, enabled: bool) {
        ui.add_enabled_ui(enabled, |ui| {
            let mut picked = false;
            ui.label("summary");
            egui::ComboBox::from_id_salt("summary-model")
                .selected_text(&self.summary_model)
                .width(170.0)
                .show_ui(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for m in SUMMARY_MODELS {
                        let installed = self
                            .models_dir
                            .as_ref()
                            .is_some_and(|dir| dir.join(m.file).exists());
                        let icon = if installed { CHECK } else { DOWNLOAD_SIMPLE };
                        let label =
                            format!("{icon} {}  ({} · {})", m.name, m.size_label(), m.note);
                        if ui
                            .selectable_label(self.summary_model == m.name, label)
                            .clicked()
                        {
                            self.summary_model = m.name.to_owned();
                            picked = true;
                        }
                    }
                })
                .response
                .on_hover_text(
                    "which model writes the summary and the titles auto mode files \
                     meetings under — the bigger ones keep the numbers and tradeoffs \
                     a decision turned on, and 35b-a3b is faster than 9b despite its \
                     size, because only ~3B of it runs per token",
                );
            if picked {
                self.remember_summary_model();
            }
        });
    }

    /// Where the models run. Only shown when the build can use a GPU at
    /// all; otherwise there is nothing to choose.
    fn device_picker(&mut self, ui: &mut egui::Ui, enabled: bool) {
        if self.gpus.is_empty() {
            return;
        }
        ui.add_enabled_ui(enabled, |ui| {
            let before = self.compute;
            ui.label("device");
            let label = |device: Device, gpus: &[device::Gpu]| match device {
                Device::Auto => "auto".to_owned(),
                Device::Cpu => "CPU".to_owned(),
                Device::Gpu(n) => gpus
                    .get(n.unwrap_or(0))
                    .map_or("GPU".to_owned(), |gpu| gpu.description.clone()),
            };
            egui::ComboBox::from_id_salt("compute-device")
                .selected_text(label(self.compute, &self.gpus))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.compute, Device::Auto, "auto");
                    ui.selectable_value(&mut self.compute, Device::Cpu, "CPU");
                    for gpu in &self.gpus {
                        let memory = if gpu.memory_total > 0 {
                            format!("  ({})", device::format_bytes(gpu.memory_total))
                        } else {
                            String::new()
                        };
                        ui.selectable_value(
                            &mut self.compute,
                            Device::Gpu(Some(gpu.index)),
                            format!("{}{memory}", gpu.description),
                        );
                    }
                })
                .response
                .on_hover_text(
                    "where the speech and summary models run — auto uses a \
                     dedicated graphics card when there is one and falls back \
                     to the CPU if it cannot take the model",
                );
            if self.compute != before {
                self.settings.device = Some(self.compute.to_string());
                if let Err(e) = settings::save(&self.settings_path, &self.settings) {
                    log::error!("could not save settings: {e:#}");
                }
            }
        });
    }

    /// Keep the chosen summary model for the next run, like
    /// [`Self::remember_model`].
    fn remember_summary_model(&mut self) {
        if self.settings.summary_model.as_deref() == Some(self.summary_model.as_str()) {
            return;
        }
        self.settings.summary_model = Some(self.summary_model.clone());
        if let Err(e) = settings::save(&self.settings_path, &self.settings) {
            log::error!("could not save settings: {e:#}");
        }
    }

    fn model_path(&self) -> Option<PathBuf> {
        let model = model_by_name(&self.model)?;
        self.models_dir.as_ref().map(|dir| dir.join(model.file))
    }

    /// Whether the selected model takes the vocabulary/context prompt
    /// (only Whisper does).
    fn prompt_supported(&self) -> bool {
        model_by_name(&self.model)
            .is_none_or(|m| Engine::for_model(Path::new(m.file)) == Engine::Whisper)
    }

    /// Fetch `url` into `path` in the background, shown in the status bar
    /// as `what`. Only one download runs at a time.
    fn start_file_download(&mut self, what: String, url: String, path: PathBuf) {
        if self.download.is_some() {
            return;
        }
        log::info!("downloading {what} from {url} to {}", path.display());
        let download = Arc::new(Mutex::new(Download {
            what,
            started: std::time::Instant::now(),
            done: 0,
            total: None,
            result: None,
        }));
        self.download = Some(download.clone());
        std::thread::spawn(move || {
            let progress = {
                let download = download.clone();
                move |done, total| {
                    let mut download = download.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    download.done = done;
                    download.total = total;
                }
            };
            let result = guarded(|| transcribe::download::download(&url, &path, progress));
            download.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
        });
    }

    /// Fetch the selected model in the background if it isn't on disk yet.
    fn start_download_if_missing(&mut self) {
        let Some(path) = self.model_path() else { return };
        let Some(model) = model_by_name(&self.model) else { return };
        if path.exists() {
            return;
        }
        self.start_file_download(format!("model {}", self.model), model.url.to_owned(), path);
    }

    /// Whether the speaker-detection (diarization) models are on disk.
    fn diarization_models_ready(&self) -> bool {
        self.models_dir
            .as_ref()
            .is_some_and(|dir| DIARIZATION_MODELS.iter().all(|m| dir.join(m.file).exists()))
    }

    /// Fetch any missing speaker-detection models in the background, so a
    /// released binary works without the repo's download scripts.
    fn start_diarization_download_if_missing(&mut self) {
        let Some(dir) = self.models_dir.clone() else { return };
        if self.download.is_some() {
            return;
        }
        let missing: Vec<(PathBuf, &'static str)> = DIARIZATION_MODELS
            .iter()
            .filter(|m| !dir.join(m.file).exists())
            .map(|m| (dir.join(m.file), m.url))
            .collect();
        if missing.is_empty() {
            return;
        }
        let download = Arc::new(Mutex::new(Download {
            what: "speaker detection models".into(),
            started: std::time::Instant::now(),
            done: 0,
            total: None,
            result: None,
        }));
        self.download = Some(download.clone());
        std::thread::spawn(move || {
            let worker = download.clone();
            let result = guarded(move || {
                for (path, url) in missing {
                    // Cumulative progress across both files; the combined size
                    // isn't known up front, so `total` stays None and the status
                    // line shows a plain MB counter.
                    let base = worker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).done;
                    let progress = {
                        let download = worker.clone();
                        move |done, _total| {
                            download.lock().unwrap_or_else(std::sync::PoisonError::into_inner).done =
                                base + done
                        }
                    };
                    transcribe::download::download(url, &path, progress)?;
                }
                Ok(())
            });
            download.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
        });
    }

    fn summary_model_path(&self) -> Option<PathBuf> {
        let model = summary_model_by_name(&self.summary_model)?;
        self.models_dir.as_ref().map(|dir| dir.join(model.file))
    }

    /// Summarize the transcript with the local chat model, fetching the
    /// model first if it isn't on disk yet.
    fn start_summarization(&mut self) {
        let Some(path) = self.summary_model_path() else { return };
        let Some(model) = summary_model_by_name(&self.summary_model) else { return };
        if !path.exists() {
            self.summarize_pending = true;
            self.start_file_download(
                format!("summary model {}", model.name),
                model.url.to_owned(),
                path,
            );
            return;
        }
        let job = Arc::new(Mutex::new(Summary {
            live: String::new(),
            result: None,
        }));
        self.summary_job = Some(job.clone());
        self.summary.clear();
        self.show_summary = true;
        let transcript = self.transcript.clone();
        let context = self.context.clone();
        let vocabulary = self.vocabulary.clone();
        let compute = self.compute;
        std::thread::spawn(move || {
            let progress = {
                let job = job.clone();
                move |text: &str| job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).live = text.to_owned()
            };
            let result = guarded(|| {
                transcribe::summarize::summarize(&path, &transcript, &context, &vocabulary, compute, &progress)
            });
            job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
        });
    }

    /// Collect summary updates; returns whether one is running.
    fn poll_summary(&mut self) -> bool {
        let Some(job) = self.summary_job.clone() else {
            return false;
        };
        let mut job = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match job.result.take() {
            Some(Ok(summary)) => {
                if log_text() {
                    log::info!("summary with {} follows:\n{summary}", self.summary_model);
                }
                self.summary = summary;
                self.status = "summary ready".into();
                self.summary_job = None;
                false
            }
            Some(Err(e)) => {
                log::error!("summarization failed: {e:#}");
                self.status = format!("error: summarization failed: {e:#}");
                self.summary_job = None;
                false
            }
            None => {
                self.summary = job.live.clone();
                true
            }
        }
    }

    /// Collect download updates; returns the in-flight progress, if any.
    fn poll_download(&mut self) -> Option<(String, Option<f32>, Option<String>)> {
        let download = self.download.clone()?;
        let mut download = download.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match download.result.take() {
            Some(Ok(())) => {
                log::info!("{} downloaded", download.what);
                self.status = format!("{} downloaded", download.what);
                self.download = None;
                // A "speakers" request made while this download was running
                // was skipped (one download at a time) — pick it up now.
                if self.diarize {
                    self.start_diarization_download_if_missing();
                }
                if self.summarize_pending
                    && self.summary_model_path().is_some_and(|p| p.exists())
                {
                    self.summarize_pending = false;
                    self.start_summarization();
                }
                if self.ask.pending && self.summary_model_path().is_some_and(|p| p.exists()) {
                    self.ask.pending = false;
                    self.start_ask();
                }
                None
            }
            Some(Err(e)) => {
                log::error!("downloading {} failed: {e:#}", download.what);
                self.status = format!("error: downloading {} failed: {e:#}", download.what);
                self.download = None;
                self.summarize_pending = false;
                self.ask.pending = false;
                None
            }
            None => {
                let fraction = download.total.map(|t| download.done as f32 / t as f32);
                let remaining =
                    fraction.and_then(|f| eta(download.started, f as f64));
                Some((
                    format!(
                        "downloading {} — {} MB",
                        download.what,
                        download.done >> 20
                    ),
                    fraction,
                    remaining,
                ))
            }
        }
    }

    fn start_transcription(&mut self) {
        let Some(source) = &self.source else { return };
        let Some(models_dir) = self.models_dir.clone() else {
            self.status = "error: models/ directory not found — cannot transcribe".into();
            return;
        };
        let job = Arc::new(Mutex::new(Job {
            status: match source {
                Source::File(_) => "decoding ...".into(),
                Source::Recording { .. } => "transcribing ...".into(),
            },
            ..Job::default()
        }));
        self.job = Some(job.clone());
        self.transcript.clear();
        self.status.clear();
        self.speaker_voices.clear();
        self.rename_inputs.clear();
        self.show_rename = false;

        let Some(model_path) = self.model_path() else {
            return;
        };
        log::info!(
            "transcribing {} with {} (timestamps {}, speakers {})",
            source.label(),
            self.model,
            self.timestamps,
            self.diarize
        );
        let vad_model = models_dir.join(VAD_MODEL_FILE);
        let mut opts = Options {
            model: model_path,
            vad_model: Some(vad_model.clone()),
            prompt: transcribe::build_prompt(&self.vocabulary, &self.context),
            known_speakers: self.profiles.iter().map(|p| p.name.clone()).collect(),
            context: format!("{}\n{}", self.context, self.vocabulary),
            timestamps: self.timestamps,
            diarize: self.diarize.then(|| DiarizeModels {
                segmentation_model: models_dir.join("segmentation-3.0.onnx"),
                embedding_model: models_dir.join("wespeaker_en_voxceleb_CAM++.onnx"),
                profiles: self.profiles.clone(),
                max_speakers: self.max_speakers.unwrap_or(8),
                ..DiarizeModels::default()
            }),
            device: self.compute,
            ..Options::default()
        };
        enum Input {
            File(PathBuf),
            Samples(Arc<Vec<f32>>),
            Call(Arc<Vec<f32>>, Arc<Vec<f32>>),
        }
        let input = match source {
            Source::File(path) => Input::File(path.clone()),
            Source::Recording { samples, them: None, .. } => Input::Samples(samples.clone()),
            Source::Recording { samples, them: Some(them), .. } => {
                Input::Call(samples.clone(), them.clone())
            }
        };
        std::thread::spawn(move || {
            // The VAD model is tiny; fetch it inline on first use. If that
            // fails (offline), transcribe without it rather than giving up.
            if !vad_model.exists() {
                job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).status = "downloading voice activity model ...".into();
                if transcribe::download::download(VAD_MODEL_URL, &vad_model, |_, _| {}).is_err() {
                    opts.vad_model = None;
                }
            }
            let progress = {
                let job = job.clone();
                move |progress: Progress| {
                    let mut job = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    match progress {
                        Progress::Decoded { audio_secs, .. } => {
                            job.status = format!("decoded {audio_secs:.0}s of audio");
                        }
                        Progress::DetectingSpeakers => job.status = "detecting speakers ...".into(),
                        Progress::Diarized { segments, .. } => {
                            job.status = format!("diarized {segments} speech segments");
                        }
                        Progress::Transcribing { percent } => {
                            job.status = "transcribing ...".into();
                            job.percent = Some(percent);
                            job.transcribe_started.get_or_insert_with(std::time::Instant::now);
                        }
                        Progress::Segment { text } => {
                            job.live.push_str(&text);
                            job.live.push('\n');
                        }
                        Progress::Transcribed { .. } => job.percent = Some(100),
                    }
                }
            };
            let result = guarded(|| match input {
                Input::File(path) => transcribe::transcribe(&path, &opts, progress),
                Input::Samples(samples) => {
                    transcribe::transcribe_samples((*samples).clone(), &opts, progress)
                }
                Input::Call(me, them) => transcribe::call::transcribe_call(
                    (*me).clone(),
                    (*them).clone(),
                    &opts,
                    &transcribe::call::Labels::default(),
                    progress,
                ),
            });
            job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
        });
    }

    /// Start listening: open the input and hand it to an [`auto`] worker
    /// that groups what it hears into meetings and files each one.
    fn start_auto(&mut self) {
        if !mic_usage_declared() {
            self.status = MIC_PLIST_ERROR.into();
            self.auto.on = false;
            return;
        }
        let Some(models_dir) = self.models_dir.clone() else {
            self.status = "error: models/ directory not found — cannot listen".into();
            self.auto.on = false;
            return;
        };
        match self.model_path() {
            Some(path) if path.exists() => {}
            _ => {
                self.status = format!(
                    "the {} model is still downloading — auto mode starts once it's here",
                    self.model
                );
                self.start_download_if_missing();
                self.auto.on = false;
                return;
            }
        }
        // The capture stream feeds the worker directly, so audio keeps
        // flowing even when this window isn't being drawn.
        let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
        let recorder = match Recorder::start_streaming(self.device.as_deref(), tx) {
            Ok(recorder) => recorder,
            Err(e) => {
                self.status = format!("error: {e:#}");
                self.auto.on = false;
                return;
            }
        };
        let rate = recorder.sample_rate();
        let status = Arc::new(Mutex::new(auto::Status::default()));
        let settings = auto::Settings {
            cfg: auto::Config {
                gap_secs: self.auto.gap_secs,
                ..auto::Config::default()
            },
            model: self.model_path().unwrap_or_default(),
            vad_model: Some(models_dir.join(VAD_MODEL_FILE)),
            language: Options::default().language,
            prompt: transcribe::build_prompt(&self.vocabulary, &self.context),
            context: format!("{}\n{}", self.context, self.vocabulary),
            summary_model: self.summary_model_path(),
            vocabulary: self.vocabulary.clone(),
            dir: self.transcripts_dir.clone(),
            device: self.compute,
        };
        log::info!(
            "auto mode on: {} Hz from {:?}, {} model, {:.0}s gap",
            rate,
            self.device,
            self.model,
            self.auto.gap_secs
        );
        let worker_status = status.clone();
        let worker = std::thread::spawn(move || {
            // A panic in here must not take the app down with it.
            if let Err(e) = guarded(|| {
                auto::run(&rx, rate, settings, &worker_status);
                Ok(())
            }) {
                log::error!("auto worker died: {e:#}");
                let mut status = worker_status
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                status.error = Some(format!("{e:#}"));
                status.phase = auto::Phase::Stopped;
            }
        });
        self.auto.recorder = Some(recorder);
        self.auto.worker = Some(worker);
        self.auto.status = status;
        self.auto.mirrored.clear();
        self.auto.saved = 0;
        self.auto.on = true;
        self.status.clear();
    }

    /// Stop listening. Dropping the recorder stops the stream and closes
    /// the channel with it; the worker then transcribes and files the
    /// meeting it was in the middle of, which is what the "finishing"
    /// status in the bar is about.
    fn stop_auto(&mut self) {
        self.auto.recorder = None;
        self.auto.on = false;
        self.status = "auto mode off".into();
        log::info!("auto mode off");
    }

    /// Mirror what the worker reports into the UI. Returns the line to
    /// show in the status bar while auto mode is running (or finishing).
    fn poll_auto(&mut self) -> Option<String> {
        // A device that dies mid-meeting would otherwise listen to
        // silence forever.
        if let Some(error) = self.auto.recorder.as_ref().and_then(|r| r.error()) {
            self.stop_auto();
            self.status = format!("error: recording failed: {error}");
            return None;
        }
        // Reap a finished worker so the toggle can be used again.
        if self.auto.worker.as_ref().is_some_and(|w| w.is_finished()) {
            self.auto.worker = None;
        }
        if self.auto.worker.is_none() && !self.auto.on {
            return None;
        }

        let status = self.auto.status.clone();
        let status = status.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(error) = &status.error {
            let error = error.clone();
            drop(status);
            self.stop_auto();
            self.status = format!("error: auto mode stopped: {error}");
            return None;
        }
        // Show the meeting as it is transcribed. Only new text replaces
        // what's in the editor, so a transcript opened from the history
        // stays until the next meeting actually says something.
        if !status.transcript.is_empty() && status.transcript != self.auto.mirrored {
            self.auto.mirrored.clone_from(&status.transcript);
            self.transcript.clone_from(&status.transcript);
            // Auto mode files its own transcripts; nothing to lose here.
            self.transcript_saved = true;
            self.speaker_voices.clear();
            self.rename_inputs.clear();
        }
        if status.saved.len() != self.auto.saved {
            self.auto.saved = status.saved.len();
            self.history = transcripts::list(&self.transcripts_dir);
        }
        let note = if status.note.is_empty() {
            String::new()
        } else {
            format!(" — {}", status.note)
        };
        Some(match status.phase {
            auto::Phase::Listening if !self.auto.on => "finishing the last meeting ...".into(),
            auto::Phase::Listening => format!(
                "{EAR} listening for a meeting{}",
                if status.saved.is_empty() {
                    String::new()
                } else {
                    format!(" — {} filed", status.saved.len())
                }
            ),
            auto::Phase::Recording => format!(
                "{BROADCAST} meeting running {}{}",
                format_mmss(status.meeting_secs),
                note
            ),
            auto::Phase::Transcribing => format!("{BROADCAST} meeting{note}"),
            auto::Phase::Saving => format!("naming and filing the meeting{note}"),
            auto::Phase::Stopped => return None,
        })
    }

    /// Collect the resampling worker's progress; returns the status to show
    /// while it runs, and adopts the recording as the source when it's done.
    fn poll_finishing(&mut self) -> Option<(String, f32)> {
        let finishing = self.finishing.clone()?;
        let mut finishing = finishing.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let secs = finishing.secs;
        match finishing.result.take() {
            // Whisper hallucinates phrases like "Thank you." on silence,
            // so refuse to transcribe a recording with no signal in it.
            Some(Ok(takes)) if takes.is_silent() => {
                self.finishing = None;
                self.status = "error: the recording contains no audio signal — \
                    check that the input device isn't muted and that this app has \
                    microphone access (System Settings → Privacy & Security → Microphone)"
                    .into();
                None
            }
            Some(Ok(takes)) => {
                self.finishing = None;
                self.source = Some(match takes {
                    Takes::Mono(samples) => {
                        Source::Recording { samples: Arc::new(samples), them: None, secs }
                    }
                    Takes::Call { me, them } => Source::Recording {
                        samples: Arc::new(me),
                        them: Some(Arc::new(them)),
                        secs,
                    },
                });
                self.source_transcribed = false;
                self.status = format!("recorded {}", format_mmss(secs));
                None
            }
            Some(Err(e)) => {
                log::error!("finishing the recording failed: {e:#}");
                self.finishing = None;
                self.status = format!("error: {e:#}");
                None
            }
            None => Some((
                format!("finishing the {} recording ...", format_mmss(secs)),
                finishing.fraction,
            )),
        }
    }

    /// Collect worker updates; returns the current in-flight status, if any.
    fn poll_job(&mut self) -> Option<(String, Option<i32>, Option<String>)> {
        let job = self.job.clone()?;
        let mut job = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match job.result.take() {
            Some(Ok(transcript)) => {
                log::info!(
                    "transcription done: {} chars, speakers {:?}",
                    transcript.text.len(),
                    transcript.speakers
                );
                if log_text() {
                    log::info!("transcript follows:\n{}", transcript.text);
                }
                self.source_transcribed = true;
                self.transcript_saved = false;
                self.transcript = transcript.text;
                self.speaker_voices = transcript.speaker_voices;
                self.rename_inputs = vec![String::new(); self.speaker_voices.len()];
                let mut status = match transcript.speakers {
                    Some(n) => format!("done — {n} speaker(s) detected"),
                    None => "done".into(),
                };
                // A transcript with holes in it must not look finished.
                if transcript.incomplete > 0 {
                    status.push_str(&format!(
                        " — warning: {} stretch(es) ran past what {} can decode in one go \
                         and are missing words; a Whisper model handles those better",
                        transcript.incomplete, self.model
                    ));
                }
                if !transcript.speaker_matches.is_empty() {
                    let names: Vec<String> = transcript
                        .speaker_matches
                        .iter()
                        .map(|(name, s)| format!("{name} ({s:.2})"))
                        .collect();
                    status.push_str(&format!(", recognized: {}", names.join(", ")));
                }
                if !transcript.weak_matches.is_empty() {
                    let names: Vec<String> = transcript
                        .weak_matches
                        .iter()
                        .map(|(name, s)| format!("{name} ({s:.2})"))
                        .collect();
                    status.push_str(&format!(
                        " — {} matched too weakly and stayed numbered; consider re-enrolling",
                        names.join(", ")
                    ));
                }
                self.status = status;
                self.job = None;
                None
            }
            Some(Err(e)) => {
                log::error!("transcription failed: {e:#}");
                self.status = format!("error: {e:#}");
                self.job = None;
                None
            }
            None => {
                // Mirror streamed segments into the transcript view live.
                if self.transcript.len() != job.live.len() {
                    self.transcript = job.live.clone();
                }
                let remaining = match (job.percent, job.transcribe_started) {
                    (Some(p), Some(t0)) => eta(t0, p as f64 / 100.0),
                    _ => None,
                };
                Some((job.status.clone(), job.percent, remaining))
            }
        }
    }

    /// Start or finish recording an enrollment sample. On finish, the
    /// sample becomes a voice fingerprint stored under the entered name,
    /// persisted to speakers.json for all future transcriptions.
    fn toggle_enrollment(&mut self) {
        match self.enroll_recorder.take() {
            None if !mic_usage_declared() => {
                self.status = MIC_PLIST_ERROR.into();
            }
            None => match Recorder::start(self.device.as_deref()) {
                Ok(recorder) => self.enroll_recorder = Some(recorder),
                Err(e) => self.status = format!("error: {e:#}"),
            },
            Some(recorder) => {
                let result = recorder.stop().into_16k(&mut |_| {}).and_then(|samples| {
                    let Some(dir) = &self.models_dir else {
                        anyhow::bail!("models/ directory not found");
                    };
                    transcribe::diarize::voice_embedding(
                        &samples,
                        16_000,
                        &dir.join("segmentation-3.0.onnx"),
                        &dir.join("wespeaker_en_voxceleb_CAM++.onnx"),
                    )
                });
                match result {
                    Ok(embedding) => {
                        let name = self.enroll_name.trim().to_owned();
                        // Re-enrolling an existing name replaces their voice.
                        self.profiles.retain(|p| p.name != name);
                        self.profiles.push(SpeakerProfile { name, embedding });
                        match transcribe::save_speaker_profiles(&self.speakers_path, &self.profiles)
                        {
                            Ok(()) => {
                                self.status = format!("enrolled {}", self.enroll_name.trim());
                                self.enroll_name.clear();
                            }
                            Err(e) => self.status = format!("error: {e:#}"),
                        }
                    }
                    Err(e) => self.status = format!("error: enrollment failed: {e:#}"),
                }
            }
        }
    }

    /// What recording or opening something else would throw away: an
    /// in-memory recording nothing has been transcribed from, an unsaved
    /// transcript, or both. None when nothing would be lost.
    fn discard_would_lose(&self) -> Option<String> {
        let recording = match &self.source {
            Some(Source::Recording { secs, .. }) if !self.source_transcribed => {
                Some(format!("the {} recording, which hasn't been transcribed", format_mmss(*secs)))
            }
            _ => None,
        };
        let transcript = (!self.transcript.trim().is_empty() && !self.transcript_saved)
            .then_some("the transcript, which hasn't been saved");
        match (recording, transcript) {
            (Some(r), Some(t)) => Some(format!("{r}, and {t}")),
            (Some(r), None) => Some(r),
            (None, Some(t)) => Some(t.to_owned()),
            (None, None) => None,
        }
    }

    /// Pick an audio or video file and make it the source.
    fn open_audio_file(&mut self) {
        if let Some(file) = rfd::FileDialog::new()
            .add_filter("audio & video", MEDIA_EXTENSIONS)
            .add_filter("audio", AUDIO_EXTENSIONS)
            .add_filter("video", VIDEO_EXTENSIONS)
            .pick_file()
        {
            self.source = Some(Source::File(file));
            self.source_transcribed = false;
            self.transcript.clear();
            self.status.clear();
        }
    }

    /// Modal asking whether to throw away the untranscribed recording
    /// and/or the unsaved transcript.
    fn show_discard_dialog(&mut self, ctx: &egui::Context) {
        let Some(action) = self.confirm_discard else { return };
        let Some(at_risk) = self.discard_would_lose() else {
            self.confirm_discard = None;
            return;
        };
        let (verb, confirm) = match action {
            Discard::Record => ("Starting a new recording", format!("{RECORD} Record anyway")),
            Discard::OpenFile => ("Opening a file", format!("{FOLDER_OPEN} Open anyway")),
        };
        let modal = egui::Modal::new(egui::Id::new("discard-recording"))
            .frame(card().inner_margin(egui::Margin::same(20)))
            .show(ctx, |ui| {
                ui.set_max_width(380.0);
                ui.heading(format!("{WARNING} Discard the current work?"));
                ui.add_space(6.0);
                ui.label(format!("{verb} throws away {at_risk}."));
                ui.add_space(14.0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(filled_button(confirm, RED)).clicked() {
                        self.confirm_discard = None;
                        match action {
                            Discard::Record => self.toggle_recording(),
                            Discard::OpenFile => self.open_audio_file(),
                        }
                    }
                    if ui.button("Keep it").clicked() {
                        self.confirm_discard = None;
                    }
                });
            });
        if modal.should_close() {
            self.confirm_discard = None;
        }
    }

    /// Load a filed meeting into the editor.
    fn open_saved(&mut self, path: &Path) {
        match transcripts::read(path) {
            Ok((meta, body)) => {
                self.transcript = body;
                self.transcript_saved = true;
                self.source = None;
                self.speaker_voices.clear();
                self.rename_inputs.clear();
                self.summary.clone_from(&meta.summary);
                // Don't let the live meeting overwrite what was
                // just opened.
                self.auto.mirrored.clear();
                self.status = format!("opened \"{}\"", meta.title);
            }
            Err(e) => self.status = format!("error: {e:#}"),
        }
    }

    /// Ask the question typed into the Ask window, fetching the summary
    /// model first if it is not on disk.
    fn start_ask(&mut self) {
        let question = self.ask.input.trim().to_owned();
        if question.is_empty() || self.ask.job.is_some() {
            return;
        }
        let Some(model) = self.summary_model_path() else { return };
        let Some(models_dir) = self.models_dir.clone() else { return };
        if !model.exists() {
            if let Some(m) = summary_model_by_name(&self.summary_model) {
                self.ask.pending = true;
                self.start_file_download(format!("summary model {}", m.name), m.url.to_owned(), model);
            }
            return;
        }
        // Meaning search needs the embedding model; until it is here, the
        // search is by words, which answers most questions too.
        let embed = models_dir.join(transcribe::embed::EMBED_MODEL_FILE);
        if !embed.exists() && self.download.is_none() {
            self.start_file_download(
                format!("search model ({} MB)", transcribe::embed::EMBED_MODEL_MB),
                transcribe::embed::EMBED_MODEL_URL.to_owned(),
                embed.clone(),
            );
        }
        let mut docs = Vec::new();
        if self.ask.all {
            docs = library::load_dir(&self.transcripts_dir);
        }
        // The transcript in the editor, unless it is one of those already.
        let editing = !self.transcript.trim().is_empty() && !self.transcript_saved;
        if !self.ask.all || editing {
            docs.insert(
                0,
                library::Document {
                    path: None,
                    title: "the transcript in the editor".into(),
                    date: String::new(),
                    summary: String::new(),
                    text: self.transcript.clone(),
                },
            );
        }
        let history: Vec<(String, String)> = self
            .ask
            .turns
            .iter()
            .filter(|t| !t.failed)
            .map(|t| (t.question.clone(), t.answer.clone()))
            .collect();
        self.ask.turns.push(Turn {
            question: question.clone(),
            answer: String::new(),
            sources: Vec::new(),
            failed: false,
        });
        self.ask.input.clear();
        log::info!("asking about {} meeting(s)", docs.len());
        let job = Arc::new(Mutex::new(AskJob { status: "searching ...".into(), ..AskJob::default() }));
        self.ask.job = Some(job.clone());
        let cache = self.transcripts_dir.join(transcribe::embed::CACHE_FILE);
        let device = self.compute;
        std::thread::spawn(move || {
            let lock = || job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let result = guarded(|| {
                ask::ask(
                    ask::Request {
                        question: &question,
                        history: &history,
                        docs,
                        model: &model,
                        embed_model: embed.exists().then_some(embed.as_path()),
                        cache: Some(cache.clone()),
                        device,
                    },
                    &|progress| {
                        let mut job = lock();
                        match progress {
                            ask::Progress::Reading { done, total } => {
                                job.status = format!("reading the meetings ({done}/{total}) ...");
                            }
                            ask::Progress::Thinking => job.status = "thinking ...".into(),
                            ask::Progress::Answer(text) => {
                                job.status = "answering ...".into();
                                job.partial = text.to_owned();
                            }
                        }
                    },
                )
            });
            lock().result = Some(result);
        });
    }

    /// Collect the answer being worked out; returns its status while it is.
    fn poll_ask(&mut self) -> Option<String> {
        let job = self.ask.job.clone()?;
        let mut job = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let turn = self.ask.turns.last_mut()?;
        match job.result.take() {
            Some(Ok(answer)) => {
                turn.answer = ask::plain(&answer.text);
                turn.sources = answer.sources;
                self.ask.job = None;
                None
            }
            Some(Err(e)) => {
                log::error!("asking failed: {e:#}");
                turn.answer = format!("error: {e:#}");
                turn.failed = true;
                self.ask.job = None;
                None
            }
            None => {
                turn.answer = ask::plain(&job.partial);
                Some(job.status.clone())
            }
        }
    }

    /// The Ask window: a conversation about the meetings.
    fn ask_window(&mut self, ctx: &egui::Context, asking: Option<String>) {
        let mut show = self.ask.show;
        let mut open: Option<PathBuf> = None;
        // Fixed size: content that fills the space it is given (the input,
        // the scroll area) would otherwise grow the window every frame.
        egui::Window::new("Ask")
            .open(&mut show)
            .default_pos([130.0, 90.0])
            .resizable(false)
            .min_width(ASK_WIDTH)
            .max_width(ASK_WIDTH)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("about");
                    ui.radio_value(&mut self.ask.all, true, "all meetings in History");
                    ui.add_enabled_ui(!self.transcript.trim().is_empty(), |ui| {
                        ui.radio_value(&mut self.ask.all, false, "this transcript");
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_clear = !self.ask.turns.is_empty() && self.ask.job.is_none();
                        if ui.add_enabled(can_clear, egui::Button::new("New conversation")).clicked() {
                            self.ask.turns.clear();
                        }
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(380.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.ask.turns.is_empty() {
                            ui.weak(
                                "Ask anything the meetings answer — \"When do we go live with \
                                 Acme?\", \"What did we decide about hosting?\", \"Who promised \
                                 to send the offer?\". Answers come from the local summary model \
                                 and name the meetings they are from; follow-up questions \
                                 build on the ones before.",
                            );
                        }
                        for turn in &self.ask.turns {
                            ui.label(egui::RichText::new(&turn.question).strong());
                            if turn.failed {
                                ui.colored_label(ui.visuals().warn_fg_color, &turn.answer);
                            } else {
                                ui.label(&turn.answer);
                            }
                            for source in &turn.sources {
                                ui.horizontal(|ui| {
                                    ui.weak(format!("[{}] {}", source.n, source.label))
                                        .on_hover_text(&source.excerpt);
                                    if let Some(path) = &source.path
                                        && ui.small_button("Open").clicked()
                                    {
                                        open = Some(path.clone());
                                    }
                                });
                            }
                            ui.add_space(10.0);
                        }
                        if let Some(status) = &asking {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.weak(status);
                            });
                        }
                    });
                ui.horizontal(|ui| {
                    let input = ui.add(
                        egui::TextEdit::singleline(&mut self.ask.input)
                            .hint_text("ask about your meetings")
                            .desired_width(ASK_WIDTH - 60.0),
                    );
                    let enter = input.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let can_ask = self.ask.job.is_none() && !self.ask.input.trim().is_empty();
                    if (ui.add_enabled(can_ask, egui::Button::new("Ask")).clicked() || enter) && can_ask {
                        self.start_ask();
                        input.request_focus();
                    }
                });
            });
        self.ask.show = show;
        if let Some(path) = open {
            self.open_saved(&path);
        }
    }

    /// Keep the call watch and the calendar running as the settings say,
    /// act on calls starting and ending, and carry a finished call through
    /// transcription into the history.
    fn poll_calls(&mut self, ctx: &egui::Context) {
        let watch = self.settings.watch_calls && callwatch::supported() && !cfg!(test);
        match (watch, self.calls.watcher.is_some()) {
            (true, false) => {
                let ctx = ctx.clone();
                self.calls.watcher = Some(callwatch::Watcher::start(move || ctx.request_repaint()));
            }
            (false, true) => self.calls.watcher = None,
            _ => {}
        }
        let url = self.settings.calendar_url.clone().filter(|u| !u.trim().is_empty());
        match (url, self.calls.feed.is_some()) {
            (Some(url), false) if !cfg!(test) => {
                self.calls.feed = Some(calendar::Feed::start(url));
            }
            (None, true) => self.calls.feed = None,
            _ => {}
        }

        let events = self.calls.watcher.as_ref().map(|w| w.take_events()).unwrap_or_default();
        for event in events {
            match event {
                callwatch::CallEvent::Started { app } => {
                    let idle = self.recorder.is_none()
                        && !self.auto.on
                        && self.job.is_none()
                        && self.finishing.is_none()
                        && self.enroll_recorder.is_none();
                    if idle {
                        let event = self.calls.feed.as_ref().and_then(|f| f.event_now());
                        log::info!("call noticed: {app}");
                        self.calls.offer = Some(Offer { app, event });
                        ctx.send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(
                            egui::UserAttentionType::Informational,
                        ));
                    }
                }
                callwatch::CallEvent::Ended { app } => {
                    if self.calls.offer.as_ref().is_some_and(|o| o.app == app) {
                        self.calls.offer = None;
                    }
                    let followed = self.calls.following.as_ref().is_some_and(|f| f.app == app);
                    if followed && self.recorder.is_some() && !self.settings.keep_recording_after_call {
                        log::info!("call ended: {app}; stopping the recording");
                        let following = self.calls.following.take().expect("checked");
                        self.toggle_recording();
                        self.status = format!("the {app} call ended — transcribing it ...");
                        self.calls.filing = Some((Filing::Finishing, following));
                    }
                }
            }
        }
        // A followed recording stopped by hand is the user's to handle.
        if self.recorder.is_none() && self.confirm_discard.is_none() {
            self.calls.following = None;
        }

        match self.calls.filing.clone() {
            Some((Filing::Finishing, following)) if self.finishing.is_none() => {
                let ready = matches!(self.source, Some(Source::Recording { .. }))
                    && !self.source_transcribed;
                if ready && self.job.is_none() {
                    self.start_transcription();
                    self.calls.filing = Some((Filing::Transcribing, following));
                } else {
                    // Finishing failed (or came out silent); its status says why.
                    self.calls.filing = None;
                }
            }
            Some((Filing::Transcribing, following)) if self.job.is_none() => {
                self.calls.filing = None;
                if self.source_transcribed {
                    self.file_call(&following);
                }
            }
            _ => {}
        }
    }

    /// Put a transcribed call into the history, named after the meeting.
    fn file_call(&mut self, following: &Following) {
        let secs = match &self.source {
            Some(Source::Recording { secs, .. }) => *secs,
            _ => 0.0,
        };
        let meta = transcripts::Meta {
            title: following.title.clone(),
            date: following.date.clone(),
            duration: transcribe::format_duration(secs),
            summary: String::new(),
        };
        match transcripts::save(&self.transcripts_dir, &meta, &self.transcript) {
            Ok(path) => {
                log::info!("filed the call as {}", path.display());
                self.transcript_saved = true;
                self.status = format!("{} — filed \"{}\" in History", self.status, meta.title);
                self.history = transcripts::list(&self.transcripts_dir);
            }
            Err(e) => self.status = format!("error: filing the call failed: {e:#}"),
        }
    }

    /// Record the call that was offered: both sides if the computer's
    /// sound can be recorded, with the meeting's title and attendees as
    /// context.
    fn record_offered_call(&mut self) {
        let Some(offer) = self.calls.offer.take() else { return };
        if let Some(event) = &offer.event {
            let context = event.context();
            if self.context.trim().is_empty() {
                self.context = context;
            } else if !self.context.contains(&context) {
                self.context = format!("{}\n{context}", self.context.trim_end());
            }
        }
        self.record_call = self.system_audio;
        self.calls.following = Some(Following {
            title: offer
                .event
                .as_ref()
                .map_or_else(|| format!("{} call", offer.app), |e| e.title.clone()),
            app: offer.app,
            date: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        });
        if self.discard_would_lose().is_some() {
            self.confirm_discard = Some(Discard::Record);
        } else {
            self.toggle_recording();
        }
    }

    /// The offer to record a call that was noticed, as a strip under the
    /// controls.
    fn call_offer(&mut self, ui: &mut egui::Ui) {
        let Some(offer) = &self.calls.offer else { return };
        let what = match &offer.event {
            Some(event) => format!(
                "{PHONE} {} is using the microphone — \"{}\" ({})",
                offer.app,
                event.title,
                event.time_range()
            ),
            None => format!("{PHONE} {} is using the microphone — a call?", offer.app),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(what).strong());
            let both = if self.system_audio { " (both sides)" } else { "" };
            if ui.add(filled_button(format!("{RECORD} Record call{both}"), RED)).clicked() {
                self.record_offered_call();
            }
            if ui.button("Not now").clicked() {
                self.calls.offer = None;
            }
        });
    }

    /// The Calls window: noticing calls, and the calendar link.
    fn calls_window(&mut self, ctx: &egui::Context) {
        let mut show = self.calls.show;
        egui::Window::new("Calls")
            .open(&mut show)
            .default_width(480.0)
            // Below the controls, where an offer to record would show.
            .default_pos([360.0, 240.0])
            .show(ctx, |ui| {
                let mut changed = false;
                ui.add_enabled_ui(callwatch::supported(), |ui| {
                    changed |= toggle(ui, &mut self.settings.watch_calls, "notice calls").changed();
                });
                ui.label(if callwatch::supported() {
                    "When another program — Zoom, Teams, a browser with Meet — starts using \
                     the microphone, offer to record the call."
                } else {
                    "Noticing calls needs PulseAudio or PipeWire on Linux, or macOS 14.2 \
                     and later; it is not available on this system."
                });
                if let Some(error) = self.calls.watcher.as_ref().and_then(|w| w.error()) {
                    ui.colored_label(ui.visuals().warn_fg_color, format!("{WARNING} {error}"));
                } else if let Some(watcher) = &self.calls.watcher {
                    let active = watcher.active();
                    if !active.is_empty() {
                        ui.weak(format!("in a call now: {}", active.join(", ")));
                    }
                }
                ui.add_space(6.0);
                let mut stop = !self.settings.keep_recording_after_call;
                if toggle(ui, &mut stop, "stop with the call").changed() {
                    self.settings.keep_recording_after_call = !stop;
                    changed = true;
                }
                ui.label(
                    "When the call program lets go of the microphone, stop recording, \
                     transcribe the call and file it in History under the meeting's name.",
                );
                ui.separator();
                ui.label(egui::RichText::new("Calendar").strong());
                ui.label(
                    "A private ICS link to your calendar names the calls you record and puts \
                     the attendees' names and companies into the context, so they are \
                     spelled right. Google Calendar: Settings → your calendar → \"Secret \
                     address in iCal format\". Outlook: Settings → Calendar → Shared \
                     calendars → Publish a calendar → ICS link.",
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.calls.url_input)
                            .password(true)
                            .hint_text("https://…/basic.ics")
                            .desired_width(300.0),
                    );
                    let url = self.calls.url_input.trim().to_owned();
                    let saved = self.settings.calendar_url.clone().unwrap_or_default();
                    if ui.add_enabled(!url.is_empty(), egui::Button::new("Load")).clicked() {
                        if url == saved {
                            if let Some(feed) = &self.calls.feed {
                                feed.refresh();
                            }
                        } else {
                            self.settings.calendar_url = Some(url);
                            self.calls.feed = None;
                            changed = true;
                        }
                    }
                    if !saved.is_empty() && ui.button("Remove").clicked() {
                        self.settings.calendar_url = None;
                        self.calls.url_input.clear();
                        changed = true;
                    }
                });
                if let Some(feed) = &self.calls.feed {
                    ui.weak(feed.status());
                }
                if changed && let Err(e) = settings::save(&self.settings_path, &self.settings) {
                    log::error!("could not save settings: {e:#}");
                }
            });
        self.calls.show = show;
    }

    /// Open the input for a manual recording: the chosen microphone, plus
    /// the computer's sound when recording a call.
    fn start_capture(&self) -> anyhow::Result<Capture> {
        if self.record_call {
            Ok(Capture::Call(CallRecorder::start(self.device.as_deref())?))
        } else {
            Ok(Capture::Mic(Recorder::start(self.device.as_deref())?))
        }
    }

    fn toggle_recording(&mut self) {
        match self.recorder.take() {
            None if !mic_usage_declared() => {
                self.status = MIC_PLIST_ERROR.into();
            }
            None => match self.start_capture() {
                Ok(recorder) => {
                    // The meeting on now, if the calendar knows it: its title
                    // and attendees are what the context box is for.
                    if self.context.trim().is_empty()
                        && let Some(event) = self.calls.feed.as_ref().and_then(|f| f.event_now())
                    {
                        self.context = event.context();
                    }
                    log::info!(
                        "recording from {:?}{}",
                        self.device,
                        if self.record_call { " and the computer's sound" } else { "" }
                    );
                    self.recorder = Some(recorder);
                    self.source = None;
                    self.transcript.clear();
                    self.status.clear();
                }
                Err(e) => self.status = format!("error: {e:#}"),
            },
            Some(recorder) => {
                // Stopping is cheap; resampling a long recording is not, so
                // that runs on a worker and the status bar shows its progress.
                enum Stopped {
                    Mic(recorder::Recording),
                    Call(recorder::CallRecording),
                }
                let (recording, secs) = match recorder {
                    Capture::Mic(r) => {
                        let r = r.stop();
                        let secs = r.duration_secs();
                        (Stopped::Mic(r), secs)
                    }
                    Capture::Call(c) => {
                        let c = c.stop();
                        let secs = c.duration_secs();
                        (Stopped::Call(c), secs)
                    }
                };
                let finishing = Arc::new(Mutex::new(Finishing {
                    fraction: 0.0,
                    secs,
                    result: None,
                }));
                self.finishing = Some(finishing.clone());
                self.status.clear();
                std::thread::spawn(move || {
                    let result = guarded(|| {
                        let mut progress = |fraction| {
                            finishing.lock().unwrap_or_else(std::sync::PoisonError::into_inner).fraction =
                                fraction;
                        };
                        match recording {
                            Stopped::Mic(r) => r.into_16k(&mut progress).map(Takes::Mono),
                            Stopped::Call(c) => c
                                .into_16k(&mut progress)
                                .map(|(me, them)| Takes::Call { me, them }),
                        }
                    });
                    finishing.lock().unwrap_or_else(std::sync::PoisonError::into_inner).result = Some(result);
                });
            }
        }
    }
}

impl eframe::App for App {
    /// The lavender ground the panel cards float on.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        GROUND.to_normalized_gamma_f32()
    }

    /// Closing the window while auto mode is listening would otherwise
    /// throw away the meeting in progress: stop capturing, then give the
    /// worker time to transcribe and file what it already has.
    fn on_exit(&mut self) {
        if self.auto.on {
            self.stop_auto();
        }
        let Some(worker) = self.auto.worker.take() else { return };
        log::info!("waiting for the auto worker to file the last meeting");
        // Bounded: a wedged worker must not keep the app from closing.
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        while !worker.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if worker.is_finished() {
            let _ = worker.join();
        } else {
            log::error!("the auto worker did not finish in time; exiting anyway");
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Painted here too (not only via clear_color) so off-screen renders
        // such as the snapshot test show the ground instead of transparency.
        ui.painter().rect_filled(ui.ctx().content_rect(), 0.0, GROUND);
        let running = self.poll_job();
        let finishing = self.poll_finishing();
        let downloading = self.poll_download();
        let enrolling = self.poll_enrollment();
        let summarizing = self.poll_summary();
        let asking = self.poll_ask();
        let listening = self.poll_auto();
        self.poll_calls(&ui.ctx().clone());
        // A dead input device would otherwise record silence forever.
        if let Some(error) = self.recorder.as_ref().and_then(|r| r.error()) {
            self.recorder = None;
            self.status = format!("error: recording failed: {error}");
        }
        let working = running.is_some()
            || finishing.is_some()
            || downloading.is_some()
            || enrolling
            || summarizing
            || asking.is_some()
            || listening.is_some()
            || self.recorder.is_some()
            || self.enroll_recorder.is_some();
        // One sample per frame, paced by the repaint below. Auto mode and
        // manual recording never hold the input at the same time, so one
        // buffer serves both; whoever has it clears it when they let go.
        let live_level = if self.auto.on {
            self.auto.recorder.as_ref().map(Recorder::level)
        } else {
            self.recorder.as_ref().map(Capture::level)
        };
        match live_level {
            Some(level) => push_level(&mut self.level_history, level),
            None => self.level_history.clear(),
        }
        match self.recorder.as_ref().and_then(Capture::system_level) {
            Some(level) if !self.auto.on => push_level(&mut self.system_level_history, level),
            _ => self.system_level_history.clear(),
        }

        // Minimized or fully covered, nobody can see any of this, and
        // drawing it is what keeps the frame loop hot: every `Spinner` on
        // screen calls `request_repaint()` with no delay ("because it is
        // animated"), and the app shows one whenever it is transcribing,
        // summarizing, downloading or listening. A visible window's vsync
        // caps that at the refresh rate. A minimized one has no frame
        // callbacks to block on, so the render thread free-runs and burns
        // a core behind the user's back, on top of whatever the worker
        // threads are already doing. Keep polling so background work
        // still chains, and leave the drawing until someone looks.
        let hidden = ui.ctx().input(|i| {
            let viewport = i.viewport();
            viewport.minimized == Some(true) || viewport.occluded == Some(true)
        });
        if hidden != self.hidden {
            self.hidden = hidden;
            log::info!(
                "window {}; {} the ui",
                if hidden { "hidden" } else { "visible" },
                if hidden { "pausing" } else { "resuming" },
            );
        }
        if hidden {
            if working {
                ui.ctx().request_repaint_after(Duration::from_millis(500));
            }
            return;
        }
        if working {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        let recording = self.recorder.is_some();
        // Auto mode owns the input and the transcript view while it runs,
        // so everything manual waits for it.
        let busy =
            running.is_some() || recording || finishing.is_some() || listening.is_some();

        // Each panel is a white card floating on the lavender ground.
        let top_frame =
            card().outer_margin(egui::Margin { left: 16, right: 16, top: 16, bottom: 10 });
        egui::Panel::top("controls")
            .frame(top_frame)
            .show_separator_line(false)
            .show(ui, |ui| {
            // One row: record from a device, or open a file; then what's loaded.
            ui.horizontal_wrapped(|ui| {
                let record_button = if recording {
                    filled_button(format!("{STOP} Stop"), RED)
                } else {
                    egui::Button::new(format!("{RECORD} Record"))
                };
                let can_record = running.is_none()
                    && finishing.is_none()
                    && self.enroll_recorder.is_none()
                    && listening.is_none();
                if ui.add_enabled(can_record, record_button).clicked() {
                    if self.discard_would_lose().is_some() {
                        self.confirm_discard = Some(Discard::Record);
                    } else {
                        self.toggle_recording();
                    }
                }
                ui.label("from");
                let selected = self.device.clone().unwrap_or_else(|| "default input".into());
                egui::ComboBox::from_id_salt("device")
                    .selected_text(selected)
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.device, None, "default input");
                        for name in &self.devices {
                            ui.selectable_value(&mut self.device, Some(name.clone()), name);
                        }
                    });
                if ui.button(ARROWS_CLOCKWISE).on_hover_text("refresh device list").clicked() {
                    self.devices = recorder::input_devices();
                }
                if self.system_audio {
                    let call_toggle = ui
                        .add_enabled_ui(!recording, |ui| {
                            toggle(ui, &mut self.record_call, "+ computer sound")
                        })
                        .inner
                        .on_hover_text(
                            "record a call: the computer's sound (the other side) as a \
                             second track next to the microphone. Lines are labelled \
                             Me and Them, and what the microphone picks up from the \
                             speakers is left out",
                        );
                    if call_toggle.changed() {
                        self.settings.record_call = self.record_call;
                        if let Err(e) = settings::save(&self.settings_path, &self.settings) {
                            log::error!("could not save settings: {e:#}");
                        }
                    }
                }
                // Auto mode can't be flipped back on until the worker has
                // finished filing the meeting it was in the middle of.
                let auto_settling = !self.auto.on && self.auto.worker.is_some();
                let can_auto = !recording && running.is_none() && finishing.is_none()
                    && self.enroll_recorder.is_none()
                    && !auto_settling;
                let mut want_auto = self.auto.on;
                let auto_toggle = ui
                    .add_enabled_ui(can_auto, |ui| toggle(ui, &mut want_auto, "auto"))
                    .inner
                    .on_hover_text(
                        "listen continuously, group what it hears into meetings, \
                         and file each one transcribed and named",
                    );
                if auto_toggle.changed() {
                    // Both set `auto.on` themselves — starting can fail
                    // (no microphone, no model) and then it stays off.
                    if want_auto {
                        self.start_auto();
                    } else {
                        self.stop_auto();
                    }
                }
                if self.auto.on {
                    let selected = format!("ends after {}", format_gap(self.auto.gap_secs));
                    egui::ComboBox::from_id_salt("auto-gap")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            for secs in [30.0, 60.0, 120.0, 300.0] {
                                ui.selectable_value(
                                    &mut self.auto.gap_secs,
                                    secs,
                                    format!("ends after {} of silence", format_gap(secs)),
                                );
                            }
                        })
                        .response
                        .on_hover_text(
                            "how long a silence ends a meeting — a pause shorter \
                             than this keeps it running (takes effect next time \
                             auto mode is switched on)",
                        );
                }
                if ui
                    .add_enabled(!busy, egui::Button::new(format!("{FOLDER_OPEN} Open file…")))
                    .clicked()
                {
                    if self.discard_would_lose().is_some() {
                        self.confirm_discard = Some(Discard::OpenFile);
                    } else {
                        self.open_audio_file();
                    }
                }
                match (&self.source, self.recorder.as_ref()) {
                    // Auto mode owns the input: the live level plus whether
                    // the gate hears anyone, so a dead or misrouted input
                    // is obvious at a glance. What is "loaded" means
                    // nothing here — the status bar says what it is doing.
                    _ if self.auto.on => {
                        if self.auto.recorder.is_some() {
                            let voiced = self
                                .auto
                                .status
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .voiced;
                            level_meter(
                                ui,
                                &self.level_history,
                                if voiced { RED } else { GREEN },
                            )
                            .on_hover_text(
                                "input level, last couple of seconds — red while \
                                 someone is talking",
                            );
                        }
                    }
                    (_, Some(recorder)) => {
                        ui.label(
                            egui::RichText::new(format!(
                                "{MICROPHONE} recording {}",
                                format_mmss(recorder.duration_secs())
                            ))
                            .monospace()
                            .color(RED),
                        );
                        // Live input level, so a dead source (muted mic, missing
                        // permission, unrouted loopback) is visible immediately.
                        let level = recorder.level();
                        level_meter(ui, &self.level_history, GREEN)
                            .on_hover_text("input level, last couple of seconds");
                        // No "no signal" warning for this one: the other
                        // side of a call is often quiet for a while.
                        if recorder.system_level().is_some() {
                            ui.label(SPEAKER_HIGH);
                            level_meter(ui, &self.system_level_history, GREEN).on_hover_text(
                                "the computer's sound (the other side of the call), \
                                 last couple of seconds",
                            );
                        }
                        if level == 0.0 && recorder.duration_secs() > 2.0 {
                            ui.colored_label(ui.visuals().warn_fg_color, format!("{WARNING} no signal!"));
                        }
                    }
                    _ if finishing.is_some() => {
                        ui.weak("finishing the recording ...");
                    }
                    (Some(source), _) => {
                        ui.monospace(source.label());
                    }
                    (None, _) => {
                        ui.weak("no audio loaded");
                    }
                };
            });
            self.call_offer(ui);
            let prompt_supported = self.prompt_supported();
            let no_prompt_reason = format!(
                "{} takes no prompt, so vocabulary and context are ignored — \
                 they only apply to Whisper models",
                self.model
            );
            // Shared by both control rows below.
            let model_enabled =
                self.models_dir.is_some() && running.is_none() && self.download.is_none();
            ui.horizontal_wrapped(|ui| {
                let mut picked = false;
                ui.add_enabled_ui(model_enabled, |ui| {
                    egui::ComboBox::from_id_salt("model")
                        .selected_text(&self.model)
                        .width(230.0)
                        // Tall enough for every model without scrolling.
                        .height(600.0)
                        .show_ui(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            model_rows_header(ui);
                            for m in SPEECH_MODELS {
                                let installed = self
                                    .models_dir
                                    .as_ref()
                                    .is_some_and(|dir| dir.join(m.file).exists());
                                if model_row(ui, m, self.model == m.name, installed).clicked() {
                                    self.model = m.name.to_owned();
                                    picked = true;
                                }
                            }
                        });
                });
                if picked {
                    self.remember_model();
                    self.start_download_if_missing();
                }
                toggle(ui, &mut self.timestamps, "timestamps");
                if toggle(ui, &mut self.diarize, "speakers").changed() && self.diarize {
                    self.start_diarization_download_if_missing();
                }
                if self.diarize {
                    let selected = self
                        .max_speakers
                        .map_or("count: auto".to_owned(), |n| format!("count: {n}"));
                    egui::ComboBox::from_id_salt("max-speakers")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.max_speakers, None, "auto (up to 8)");
                            for n in 2..=8 {
                                ui.selectable_value(&mut self.max_speakers, Some(n), n.to_string());
                            }
                        })
                        .response
                        .on_hover_text(
                            "how many people are in the recording — setting it avoids \
                             phantom extra speakers",
                        );
                }
            });
            // A row of its own: the summary picker and the panels are
            // about the app rather than about this one recording, and
            // wrapping them in with the transcription controls left the
            // speaker count clipped at narrow widths.
            ui.horizontal_wrapped(|ui| {
                self.summary_model_picker(ui, model_enabled);
                self.device_picker(ui, model_enabled);
                if ui
                    .add_enabled(prompt_supported, egui::Button::new(format!("{BOOK_OPEN} Vocabulary…")))
                    .on_hover_text("terms Whisper should spell correctly — product names, people, acronyms")
                    .on_disabled_hover_text(&no_prompt_reason)
                    .clicked()
                {
                    self.show_vocabulary = !self.show_vocabulary;
                }
                if ui
                    .button(format!("{USERS} Speakers…"))
                    .on_hover_text("enroll voices so speakers are named in the transcript")
                    .clicked()
                {
                    self.show_speakers = !self.show_speakers;
                }
                if ui
                    .button(format!("{CLOCK_COUNTER_CLOCKWISE} History…"))
                    .on_hover_text("meetings auto mode has recorded and filed")
                    .clicked()
                {
                    self.show_history = !self.show_history;
                    if self.show_history {
                        self.history = transcripts::list(&self.transcripts_dir);
                    }
                }
                if ui
                    .button(format!("{CHAT} Ask…"))
                    .on_hover_text("ask questions about your meetings, answered with sources")
                    .clicked()
                {
                    self.ask.show = !self.ask.show;
                }
                if ui
                    .button(format!("{PHONE} Calls…"))
                    .on_hover_text("notice calls and offer to record them; your calendar")
                    .clicked()
                {
                    self.calls.show = !self.calls.show;
                }
                if !self.speaker_voices.is_empty()
                    && ui
                        .button(format!("{NOTE_PENCIL} Rename…"))
                        .on_hover_text("give the detected speakers real names")
                        .clicked()
                {
                    self.show_rename = !self.show_rename;
                }
            });
            let context_hint = if prompt_supported {
                "context for this recording — meeting name, speakers, topics, notes \
                 (sent to Whisper along with the vocabulary)"
                    .to_owned()
            } else {
                no_prompt_reason.clone()
            };
            ui.add_enabled(
                prompt_supported,
                egui::TextEdit::multiline(&mut self.context)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    // Same breathing room as the transcript card.
                    .margin(egui::Margin::symmetric(14, 12))
                    .hint_text(context_hint),
            )
            .on_disabled_hover_text(&no_prompt_reason);
        });

        let bottom_frame = card()
            .inner_margin(egui::Margin::symmetric(14, 10))
            .outer_margin(egui::Margin { left: 16, right: 16, top: 10, bottom: 16 });
        egui::Panel::bottom("status")
            .frame(bottom_frame)
            .show_separator_line(false)
            .show(ui, |ui| {
            // Transcribe sits bottom-right; the status fills the space left of it.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can_start = self.source.is_some()
                    && !busy
                    && self.download.is_none()
                    && self.model_path().is_some_and(|p| p.exists())
                    && (!self.diarize || self.diarization_models_ready());
                // Violet only when actionable — a filled fill() would
                // otherwise override the disabled look.
                let transcribe = if can_start {
                    primary_button("Transcribe".into())
                } else {
                    egui::Button::new("Transcribe")
                };
                if ui.add_enabled(can_start, transcribe).clicked() {
                    self.start_transcription();
                }
                // Only once there is something to save.
                if !self.transcript.is_empty()
                    && ui
                        .add_enabled(!busy, egui::Button::new(format!("{FLOPPY_DISK} Save transcript…")))
                        .clicked()
                {
                    let name = match &self.source {
                        Some(Source::File(path)) => path
                            .file_stem()
                            .map_or("transcript".into(), |s| s.to_string_lossy().into_owned()),
                        _ => "transcript".into(),
                    };
                    // Same shape the automatic saves use, so a folder holding
                    // both sorts by when it was said. The colon is dropped
                    // because Windows forbids it in a file name.
                    let stamp = chrono::Local::now().format("%Y-%m-%d %H%M");
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name(format!("{stamp} {name}.txt"))
                        .add_filter("text", &["txt"])
                        .save_file()
                    {
                        self.status = match std::fs::write(&path, &self.transcript) {
                            Ok(()) => {
                                self.transcript_saved = true;
                                format!("saved to {}", path.display())
                            }
                            Err(e) => format!("error: failed to save: {e}"),
                        };
                    }
                }
                // Summarize sits left of Save, likewise only once there is a transcript.
                if !self.transcript.is_empty() {
                    let summary_model_missing =
                        self.summary_model_path().is_none_or(|p| !p.exists());
                    let can_summarize = !self.transcript.trim().is_empty()
                        && !busy
                        && self.summary_job.is_none()
                        && self.download.is_none()
                        && self.models_dir.is_some();
                    let size = summary_model_by_name(&self.summary_model)
                        .map_or_else(String::new, |m| m.size_label());
                    let summarize_hover = if summary_model_missing {
                        format!(
                            "summarize the transcript with {} — first use \
                             downloads it ({size})",
                            self.summary_model,
                        )
                    } else {
                        format!("summarize the transcript with {}", self.summary_model)
                    };
                    if ui
                        .add_enabled(
                            can_summarize,
                            egui::Button::new(format!("{LIST_BULLETS} Summarize")),
                        )
                        .on_hover_text(summarize_hover)
                        .clicked()
                    {
                        self.start_summarization();
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    if let Some((status, fraction)) = &finishing {
                        ui.add(egui::Spinner::new().color(ACCENT));
                        ui.label(status);
                        ui.add(progress_bar(*fraction).fill(ACCENT).show_percentage());
                        return;
                    }
                    match (&running, &downloading) {
                        (Some((status, percent, remaining)), _) => {
                            ui.add(egui::Spinner::new().color(ACCENT));
                            ui.label(status);
                            if let Some(percent) = percent {
                                let mut bar =
                                    progress_bar(*percent as f32 / 100.0).fill(ACCENT);
                                bar = match remaining {
                                    Some(eta) => bar.text(format!("{percent}% — {eta}")),
                                    None => bar.show_percentage(),
                                };
                                ui.add(bar);
                            }
                        }
                        (None, Some((status, fraction, remaining))) => {
                            ui.add(egui::Spinner::new().color(ACCENT));
                            ui.label(status);
                            if let Some(fraction) = fraction {
                                let mut bar = progress_bar(*fraction).fill(ACCENT);
                                bar = match remaining {
                                    Some(eta) => {
                                        bar.text(format!("{:.0}% — {eta}", fraction * 100.0))
                                    }
                                    None => bar.show_percentage(),
                                };
                                ui.add(bar);
                            }
                        }
                        (None, None) => {
                            if let Some(listening) = &listening {
                                // Auto mode's own line: it is the app's
                                // state while it runs, not a passing job.
                                if self.auto.on {
                                    ui.label(
                                        egui::RichText::new(listening).color(ACCENT),
                                    );
                                } else {
                                    ui.add(egui::Spinner::new().color(ACCENT));
                                    ui.label(listening);
                                }
                            } else if !self.status.is_empty() {
                                ui.label(&self.status);
                            } else {
                                ui.weak("open an audio or video file or record one, then hit Transcribe");
                            }
                        }
                    }
                });
            });
        });

        let central_frame =
            card().outer_margin(egui::Margin { left: 16, right: 16, top: 6, bottom: 6 });
        egui::CentralPanel::default().frame(central_frame).show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .stick_to_bottom(running.is_some())
                .show(ui, |ui| {
                    // Frameless, so the transcript sits directly on the card.
                    let edited = ui
                        .add_sized(
                            ui.available_size(),
                            egui::TextEdit::multiline(&mut self.transcript)
                                .font(egui::TextStyle::Monospace)
                                .frame(egui::Frame::NONE)
                                .hint_text("transcript appears here"),
                        )
                        .changed();
                    if edited {
                        self.transcript_saved = false;
                    }
                });
        });

        let mut show_history = self.show_history;
        egui::Window::new("History")
            .open(&mut show_history)
            .default_size([540.0, 470.0])
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("Meetings recorded and filed, newest first.");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(format!("{FOLDER_OPEN} Open folder"))
                            .on_hover_text(self.transcripts_dir.display().to_string())
                            .clicked()
                        {
                            let _ = std::fs::create_dir_all(&self.transcripts_dir);
                            reveal(&self.transcripts_dir);
                        }
                        if ui.button(ARROWS_CLOCKWISE).on_hover_text("refresh").clicked() {
                            self.history = transcripts::list(&self.transcripts_dir);
                        }
                    });
                });
                ui.add_space(6.0);
                if self.history.is_empty() {
                    ui.weak(
                        "nothing here yet — switch auto mode on and it files \
                         every meeting it hears",
                    );
                    return;
                }
                let search = ui.add(
                    egui::TextEdit::singleline(&mut self.history_query)
                        .hint_text(format!("{MAGNIFYING_GLASS} search — words that all appear"))
                        .desired_width(f32::INFINITY),
                );
                if search.changed() {
                    self.history_found = (!self.history_query.trim().is_empty()).then(|| {
                        let docs = library::load_dir(&self.transcripts_dir);
                        library::find(&docs, &self.history_query)
                            .into_iter()
                            .filter_map(|f| Some((docs[f.doc].path.clone()?, f.snippet)))
                            .collect()
                    });
                }
                if self.history_found.as_ref().is_some_and(Vec::is_empty) {
                    ui.weak("no meeting has all of these words");
                }
                ui.add_space(4.0);
                let mut open: Option<PathBuf> = None;
                let mut delete: Option<PathBuf> = None;
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    for saved in &self.history {
                        let snippet = match &self.history_found {
                            None => None,
                            Some(found) => match found.iter().find(|(p, _)| *p == saved.path) {
                                Some((_, snippet)) => Some(snippet.clone()),
                                None => continue,
                            },
                        };
                        card()
                            .inner_margin(egui::Margin::symmetric(12, 10))
                            .fill(FIELD)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(&saved.meta.title).strong(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .button(TRASH)
                                                .on_hover_text("delete this transcript")
                                                .clicked()
                                            {
                                                delete = Some(saved.path.clone());
                                            }
                                            if ui.button("Open").clicked() {
                                                open = Some(saved.path.clone());
                                            }
                                        },
                                    );
                                });
                                let when = [saved.meta.date.as_str(), saved.meta.duration.as_str()]
                                    .iter()
                                    .filter(|s| !s.is_empty())
                                    .copied()
                                    .collect::<Vec<_>>()
                                    .join(" · ");
                                if !when.is_empty() {
                                    ui.weak(when);
                                }
                                if !saved.meta.summary.is_empty() {
                                    ui.label(&saved.meta.summary);
                                }
                                if let Some(snippet) = snippet.filter(|s| !s.is_empty()) {
                                    ui.label(egui::RichText::new(format!("“{snippet}”")).italics());
                                }
                            });
                        ui.add_space(6.0);
                    }
                });
                if let Some(path) = open {
                    self.open_saved(&path);
                }
                if let Some(path) = delete {
                    match std::fs::remove_file(&path) {
                        Ok(()) => {
                            self.status = format!("deleted {}", path.display());
                            self.history = transcripts::list(&self.transcripts_dir);
                        }
                        Err(e) => self.status = format!("error: failed to delete: {e}"),
                    }
                }
            });
        self.show_history = show_history;
        self.calls_window(ui.ctx());
        self.ask_window(ui.ctx(), asking);

        let mut show_vocabulary = self.show_vocabulary;
        self.show_discard_dialog(ui.ctx());

        egui::Window::new("Vocabulary")
            .open(&mut show_vocabulary)
            .default_size([420.0, 320.0])
            .show(ui.ctx(), |ui| {
                ui.label(
                    "Terms Whisper would otherwise misspell — product names, \
                     people, acronyms — one per line. The transcription is \
                     biased toward these spellings.",
                );
                ui.weak(format!("saved to {}", self.vocabulary_path.display()));
                ui.add_space(4.0);
                let edit = egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        ui.add_sized(
                            ui.available_size(),
                            egui::TextEdit::multiline(&mut self.vocabulary)
                                .font(egui::TextStyle::Monospace)
                                .hint_text("# Vocabulary\n- Kubernetes\n- Grafana\n- OKR"),
                        )
                    })
                    .inner;
                if edit.changed()
                    && let Err(e) = std::fs::write(&self.vocabulary_path, &self.vocabulary)
                {
                    self.status = format!("error: failed to save vocabulary: {e}");
                }
            });
        self.show_vocabulary = show_vocabulary;

        let mut show_summary = self.show_summary;
        egui::Window::new("Summary")
            .open(&mut show_summary)
            .default_size([480.0, 360.0])
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    if summarizing {
                        ui.add(egui::Spinner::new().color(ACCENT));
                        ui.label("summarizing ...");
                    } else if ui
                        .add_enabled(
                            !self.summary.is_empty(),
                            egui::Button::new(format!("{COPY} Copy")),
                        )
                        .clicked()
                    {
                        ui.ctx().copy_text(self.summary.clone());
                    }
                });
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .stick_to_bottom(summarizing)
                    .show(ui, |ui| {
                        ui.add_sized(
                            ui.available_size(),
                            egui::TextEdit::multiline(&mut self.summary)
                                .hint_text("the summary appears here"),
                        );
                    });
            });
        self.show_summary = show_summary;

        let mut show_speakers = self.show_speakers;
        egui::Window::new("Speakers")
            .open(&mut show_speakers)
            .default_size([380.0, 260.0])
            .show(ui.ctx(), |ui| {
                ui.label(
                    "Enroll a voice once and that person is named in every \
                     future transcript instead of \"Speaker N\".",
                );
                ui.weak(format!("saved to {}", self.speakers_path.display()));
                ui.add_space(6.0);

                let mut remove: Option<usize> = None;
                for (i, profile) in self.profiles.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("{USERS} {}", profile.name));
                        if ui.button(TRASH).on_hover_text("remove this voice").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    self.profiles.remove(i);
                    if let Err(e) =
                        transcribe::save_speaker_profiles(&self.speakers_path, &self.profiles)
                    {
                        self.status = format!("error: {e:#}");
                    }
                }
                if self.profiles.is_empty() {
                    ui.weak("no voices enrolled yet");
                }

                ui.add_space(12.0);
                ui.label("Enroll a new voice — enter the name, then record \
                    ~10 seconds of them speaking, or pick a recording where \
                    only they speak (optionally a time range of it):");
                let models_ready = self.diarization_models_ready();
                if !models_ready {
                    ui.horizontal(|ui| {
                        if self.download.is_some() {
                            ui.add(egui::Spinner::new().color(ACCENT));
                            ui.label("downloading ...");
                        } else if ui
                            .button(format!(
                                "{DOWNLOAD_SIMPLE} Download speaker detection models (34 MB)"
                            ))
                            .clicked()
                        {
                            self.start_diarization_download_if_missing();
                        }
                    });
                    ui.add_space(6.0);
                }
                let can_enroll = models_ready
                    && !self.enroll_name.trim().is_empty()
                    && self.recorder.is_none()
                    && !enrolling;
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.enroll_name)
                            .desired_width(140.0)
                            .hint_text("name"),
                    );
                    match &self.enroll_recorder {
                        None => {
                            let button = egui::Button::new(format!("{RECORD} Record sample"));
                            let response = ui.add_enabled(can_enroll, button);
                            if !models_ready {
                                response.on_hover_text(
                                    "speaker detection models missing — download them above",
                                );
                            } else if response.clicked() {
                                self.toggle_enrollment();
                            }
                        }
                        Some(recorder) => {
                            ui.add(
                                progress_bar((recorder.level() * 4.0).min(1.0))
                                    .desired_width(60.0)
                                    .fill(GREEN),
                            );
                            ui.monospace(format_mmss(recorder.duration_secs()));
                            if ui
                                .add(filled_button(format!("{STOP} Stop & enroll"), RED))
                                .clicked()
                            {
                                self.toggle_enrollment();
                            }
                        }
                    }
                });
                ui.horizontal(|ui| {
                    if enrolling {
                        ui.add(egui::Spinner::new().color(ACCENT));
                        ui.label("enrolling from file ...");
                    } else {
                        let button =
                            egui::Button::new(format!("{FOLDER_OPEN} From file…"));
                        let can_file =
                            can_enroll && self.enroll_recorder.is_none();
                        if ui.add_enabled(can_file, button).clicked()
                            && let Some(file) = rfd::FileDialog::new()
                                .add_filter("audio & video", MEDIA_EXTENSIONS)
                                .add_filter("audio", AUDIO_EXTENSIONS)
                                .add_filter("video", VIDEO_EXTENSIONS)
                                .pick_file()
                        {
                            self.start_file_enrollment(file);
                        }
                        ui.label("from");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.enroll_from)
                                .desired_width(48.0)
                                .hint_text("0:00"),
                        );
                        ui.label("to");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.enroll_to)
                                .desired_width(48.0)
                                .hint_text("end"),
                        );
                    }
                });
            });
        self.show_speakers = show_speakers;

        let mut show_rename = self.show_rename;
        egui::Window::new("Rename speakers")
            .open(&mut show_rename)
            .default_size([360.0, 240.0])
            .show(ui.ctx(), |ui| {
                ui.label("Give the voices from this transcript real names:");
                ui.add_space(4.0);
                for (voice, input) in self.speaker_voices.iter().zip(&mut self.rename_inputs) {
                    ui.horizontal(|ui| {
                        ui.label(format!("{} →", voice.label));
                        ui.add(
                            egui::TextEdit::singleline(input)
                                .desired_width(160.0)
                                .hint_text("new name"),
                        );
                    });
                }
                ui.add_space(4.0);
                toggle(
                    ui,
                    &mut self.enroll_on_rename,
                    "also enroll these voices for future transcripts",
                );
                if ui.add(primary_button(format!("{CHECK} Apply"))).clicked() {
                    let mut renamed = 0;
                    for (voice, input) in
                        self.speaker_voices.iter_mut().zip(&mut self.rename_inputs)
                    {
                        let new_name = input.trim().to_owned();
                        if new_name.is_empty() || new_name == voice.label {
                            continue;
                        }
                        self.transcript =
                            transcribe::rename_speaker(&self.transcript, &voice.label, &new_name);
                        if self.enroll_on_rename {
                            self.profiles.retain(|p| p.name != new_name);
                            self.profiles.push(SpeakerProfile {
                                name: new_name.clone(),
                                embedding: voice.embedding.clone(),
                            });
                        }
                        voice.label = new_name;
                        input.clear();
                        renamed += 1;
                    }
                    if renamed > 0 {
                        self.status = if self.enroll_on_rename {
                            match transcribe::save_speaker_profiles(
                                &self.speakers_path,
                                &self.profiles,
                            ) {
                                Ok(()) => format!(
                                    "renamed and enrolled {renamed} speaker(s) — future \
                                     transcripts will use these names"
                                ),
                                Err(e) => format!("renamed, but enrolling failed: {e:#}"),
                            }
                        } else {
                            format!("renamed {renamed} speaker(s)")
                        };
                    }
                }
            });
        self.show_rename = show_rename;
    }
}

/// The model to start with: the one the last run left behind, unless it
/// isn't offered any more (renamed between versions, or a settings file
/// from another build) — starting on a model that can't be loaded would
/// be worse than starting on the default.
fn remembered_model(settings: &settings::Settings) -> String {
    match settings.model.as_deref() {
        Some(name) if model_by_name(name).is_some() => name.to_owned(),
        Some(name) => {
            log::warn!("remembered model {name:?} is not offered any more; using the default");
            DEFAULT_MODEL.to_owned()
        }
        None => DEFAULT_MODEL.to_owned(),
    }
}

/// Whether to write transcripts and summaries into the log verbatim.
/// Off by default — the log is the file a user sends when something goes
/// wrong, and what was said in a meeting does not belong in it unless
/// they ask. `TRANSCRIBE_LOG_TEXT=1` asks.
fn log_text() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(std::env::var("TRANSCRIBE_LOG_TEXT").as_deref(), Ok("1") | Ok("true"))
    })
}

/// Same as [`remembered_model`], for the summary model.
/// The device picked last time, if it still exists; auto otherwise (a
/// first run, a card that was removed, a settings file from elsewhere).
fn remembered_device(settings: &settings::Settings, gpus: &[device::Gpu]) -> Device {
    match settings.device.as_deref().and_then(|d| d.parse().ok()) {
        Some(Device::Gpu(n)) if n.unwrap_or(0) >= gpus.len() => Device::Auto,
        Some(device) => device,
        None => Device::Auto,
    }
}

fn remembered_summary_model(settings: &settings::Settings) -> String {
    match settings.summary_model.as_deref() {
        Some(name) if summary_model_by_name(name).is_some() => name.to_owned(),
        Some(name) => {
            log::warn!("remembered summary model {name:?} is not offered any more; using the default");
            DEFAULT_SUMMARY_MODEL.to_owned()
        }
        None => DEFAULT_SUMMARY_MODEL.to_owned(),
    }
}

/// "30 s" / "1 min" / "5 min", for the silence-gap picker.
fn format_gap(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.0} s")
    } else {
        format!("{} min", (secs / 60.0).round() as i64)
    }
}

/// Show a directory in the system file manager.
fn reveal(path: &Path) {
    #[cfg(target_os = "macos")]
    let command = "open";
    #[cfg(target_os = "windows")]
    let command = "explorer";
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let command = "xdg-open";
    if let Err(e) = std::process::Command::new(command).arg(path).spawn() {
        log::error!("failed to open {}: {e}", path.display());
    }
}

fn format_mmss(secs: f64) -> String {
    let s = secs as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// "1 minute 2 seconds remaining" from an estimated remaining duration.
fn format_eta(secs: f64) -> String {
    let s = secs.ceil().max(0.0) as u64;
    let plural = |n: u64| if n == 1 { "" } else { "s" };
    if s >= 3600 {
        let (h, m) = (s / 3600, (s % 3600) / 60);
        format!("{h} hour{} {m} minute{} remaining", plural(h), plural(m))
    } else if s >= 60 {
        let (m, r) = (s / 60, s % 60);
        format!("{m} minute{} {r} second{} remaining", plural(m), plural(r))
    } else {
        format!("{s} second{} remaining", plural(s))
    }
}

/// Remaining time extrapolated from elapsed time and completed fraction.
fn eta(started: std::time::Instant, fraction: f64) -> Option<String> {
    if !(0.01..1.0).contains(&fraction) {
        return None;
    }
    let elapsed = started.elapsed().as_secs_f64();
    // Too early to extrapolate meaningfully.
    if elapsed < 2.0 {
        return None;
    }
    Some(format_eta(elapsed * (1.0 - fraction) / fraction))
}

/// Parse "mm:ss", "h:mm:ss", or plain seconds. Empty input is Ok(None);
/// unparseable input is returned as the error.
fn parse_time(s: &str) -> Result<Option<f64>, &str> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let mut total = 0.0;
    for part in s.split(':') {
        match part.parse::<f64>() {
            Ok(v) if v >= 0.0 => total = total * 60.0 + v,
            _ => return Err(s),
        }
    }
    Ok(Some(total))
}

/// macOS kills a bundled app the moment it opens the microphone if its
/// Info.plist lacks NSMicrophoneUsageDescription — which happens when the
/// bundle is built with plain `cargo bundle` instead of ./bundle.sh.
/// Detect that here so recording can refuse with an explanation instead.
fn mic_usage_declared() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return true;
    };
    // …/Transcribe.app/Contents/MacOS/transcribe-gui → …/Contents/Info.plist
    let Some(contents) = exe.parent().and_then(|dir| dir.parent()) else {
        return true;
    };
    if contents.file_name().and_then(|n| n.to_str()) != Some("Contents") {
        return true; // not running from an .app bundle
    }
    match std::fs::read(contents.join("Info.plist")) {
        // The key name appears as plain ASCII in both XML and binary plists.
        Ok(bytes) => {
            let key = b"NSMicrophoneUsageDescription";
            bytes.windows(key.len()).any(|w| w == key)
        }
        Err(_) => true,
    }
}

/// True when there's no usable signal anywhere in the recording. Even a
/// quiet room leaves a mic noise floor well above this; only a dead input
/// (muted, no permission, unrouted loopback) stays this low throughout.
fn is_silent(samples: &[f32]) -> bool {
    samples.iter().all(|s| s.abs() < 1e-4)
}

impl Takes {
    /// Nothing at all came in. For a call either track is enough: a call
    /// where only the other side spoke is still worth transcribing.
    fn is_silent(&self) -> bool {
        match self {
            Takes::Mono(samples) => is_silent(samples),
            Takes::Call { me, them } => is_silent(me) && is_silent(them),
        }
    }
}

/// Add a level to a rolling history of [`LEVEL_HISTORY`] entries.
fn push_level(history: &mut VecDeque<f32>, level: f32) {
    if history.len() == LEVEL_HISTORY {
        history.pop_front();
    }
    history.push_back(level);
}

#[cfg(test)]
mod tests {
    use eframe::egui;

    use super::parse_time;

    /// A models directory with a fixed set of (empty) model files, so the
    /// installed/download icons in snapshots don't depend on what happens
    /// to be downloaded on the machine running the tests.
    fn fixture_models_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("transcribe-snapshot-models");
        std::fs::create_dir_all(&dir).unwrap();
        for file in [
            "ggml-large-v3-turbo.bin",
            "parakeet-ultra-Q8_0.gguf",
            "Qwen3-ASR-0.6B-Q8_0.gguf",
            "segmentation-3.0.onnx",
            "wespeaker_en_voxceleb_CAM++.onnx",
        ] {
            std::fs::write(dir.join(file), b"").unwrap();
        }
        dir
    }

    /// Renders the main view off-screen and stores it under
    /// tests/snapshots/ as a regression check, then dresses the same render
    /// up with window chrome and a drop shadow as assets/screenshot.png for
    /// the README. Ignored by default because it needs a GPU (or a
    /// software Vulkan driver such as lavapipe); run with
    /// `cargo test --bin transcribe-gui -- --ignored`, and set
    /// UPDATE_SNAPSHOTS=force to regenerate the baseline image.
    #[test]
    #[ignore = "needs a GPU; run with --ignored to check/update the UI snapshot"]
    fn ui_screenshot() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 640.0))
            // kittest defaults to dark and overrides the app's preference.
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                // Not whatever models this machine last picked: both come
                // from settings.json, so a real one would leak into the
                // snapshot and fail the test on the developer's machine.
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                app.source = Some(super::Source::File("standup-2026-09-05.m4a".into()));
                app.diarize = true;
                app.context = "Weekly standup — Anna, Ben, Chris. Topics: \
                    release 0.3, onboarding, GPU builds."
                    .into();
                app.transcript = "\
                    Anna: Morning everyone, let's keep it short today.\n\
                    Ben: Release 0.3 is tagged, the bundle script now signs the app.\n\
                    Anna: Nice. Anything blocking the GPU builds?\n\
                    Chris: The Metal path is fine, I'm still chasing the Vulkan validation warning.\n\
                    Ben: I can pair on that after lunch.\n\
                    Anna: Perfect. Onboarding doc review moves to Thursday then.\n"
                    .into();
                app.status = "done — 3 speaker(s) detected, recognized: Anna (0.84)".into();
                app
            });
        harness.run();
        harness.snapshot("transcribe-gui");

        let app = harness.render().unwrap();
        let chrome = render_window_chrome(app.width() as f32);
        readme_screenshot(&chrome, &app).save("assets/screenshot.png").unwrap();
    }

    /// A call recorded as two tracks: the call toggle on, lines labelled
    /// Me and Them.
    #[test]
    #[ignore]
    fn ui_screenshot_call() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 480.0))
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                // Not the spinner of a model download this machine may start.
                app.download = None;
                app.system_audio = true;
                app.record_call = true;
                app.source = Some(super::Source::Recording {
                    samples: Default::default(),
                    them: Some(Default::default()),
                    secs: 754.0,
                });
                app.source_transcribed = true;
                app.transcript = "\
                    Them: Hi, thanks for making the time. Can you hear me okay?\n\
                    Me: Yes, loud and clear. Shall we start with the rollout plan?\n\
                    Them: Sure. We'd like to go live in the second week of March.\n\
                    Me: That works for us if the test system is ready by February.\n"
                    .into();
                app.status = "done".into();
                app
            });
        harness.run();
        harness.snapshot("transcribe-gui-call");
    }

    /// A call noticed: the offer to record it under the controls, and the
    /// Calls window with the calendar.
    #[test]
    #[ignore]
    fn ui_screenshot_call_offer() {
        use chrono::TimeZone;
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 640.0))
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                app.download = None;
                app.system_audio = true;
                app.calls.offer = Some(super::Offer {
                    app: "Zoom".into(),
                    event: Some(transcribe::calendar::Event {
                        title: "Rollout plan".into(),
                        start: chrono::Local.with_ymd_and_hms(2026, 12, 3, 10, 0, 0).unwrap().into(),
                        end: chrono::Local.with_ymd_and_hms(2026, 12, 3, 10, 30, 0).unwrap().into(),
                        people: Vec::new(),
                    }),
                });
                app.settings.watch_calls = true;
                app.calls.url_input = "https://calendar.example/private.ics".into();
                app.calls.show = true;
                app
            });
        harness.run();
        harness.snapshot("transcribe-gui-call-offer");
    }

    /// A macOS-style title bar (traffic lights, centered title) on the
    /// app's ground color, rendered with the app's own fonts.
    fn render_window_chrome(width: f32) -> image::RgbaImage {
        use egui::{Align2, FontFamily, FontId, pos2, vec2};

        const HEIGHT: f32 = 44.0;
        let mut themed = false;
        let mut harness = egui_kittest::Harness::builder()
            .with_size(vec2(width, HEIGHT))
            .with_theme(egui::Theme::Light)
            .build_ui(move |ui| {
                if !themed {
                    // Fonts apply from the next frame on; run() repeats.
                    super::setup_theme(ui.ctx());
                    themed = true;
                    return;
                }
                let rect = ui.ctx().content_rect();
                let painter = ui.painter();
                painter.rect_filled(rect, 0.0, super::GROUND);
                let lights = [(0xff, 0x5f, 0x57), (0xfe, 0xbc, 0x2e), (0x28, 0xc8, 0x40)];
                for (i, (r, g, b)) in lights.into_iter().enumerate() {
                    let center = pos2(rect.left() + 20.0 + 20.0 * i as f32, rect.center().y);
                    painter.circle_filled(center, 6.0, egui::Color32::from_rgb(r, g, b));
                }
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Transcribe",
                    FontId::new(13.0, FontFamily::Name("plex-medium".into())),
                    super::TEXT,
                );
            });
        harness.run();
        harness.render().unwrap()
    }

    /// Stacks chrome over the app render, rounds the window corners, and
    /// floats it on a transparent canvas with a soft drop shadow.
    fn readme_screenshot(chrome: &image::RgbaImage, app: &image::RgbaImage) -> image::RgbaImage {
        use image::{Rgba, RgbaImage, imageops};

        const RADIUS: f32 = 12.0;
        const MARGIN: u32 = 48;
        const SHADOW_OFFSET: u32 = 14;
        const SHADOW_BLUR: f32 = 14.0;
        const SHADOW_ALPHA: f32 = 0.4;

        let (w, h) = (app.width(), chrome.height() + app.height());
        let mut window = RgbaImage::new(w, h);
        imageops::overlay(&mut window, chrome, 0, 0);
        imageops::overlay(&mut window, app, 0, chrome.height() as i64);

        // Anti-aliased rounded corners: coverage falls off across the
        // pixel that straddles the corner arc.
        let (fw, fh) = (w as f32, h as f32);
        for (x, y, pixel) in window.enumerate_pixels_mut() {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let cx = px.clamp(RADIUS, fw - RADIUS);
            let cy = py.clamp(RADIUS, fh - RADIUS);
            let distance = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - RADIUS;
            let coverage = (0.5 - distance).clamp(0.0, 1.0);
            pixel[3] = (pixel[3] as f32 * coverage).round() as u8;
        }

        let mut shadow = RgbaImage::from_pixel(w + 2 * MARGIN, h + 2 * MARGIN, Rgba([0, 0, 0, 0]));
        for (x, y, pixel) in window.enumerate_pixels() {
            let alpha = (pixel[3] as f32 * SHADOW_ALPHA).round() as u8;
            shadow.put_pixel(x + MARGIN, y + MARGIN + SHADOW_OFFSET, Rgba([0, 0, 0, alpha]));
        }
        let mut canvas = imageops::blur(&shadow, SHADOW_BLUR);
        imageops::overlay(&mut canvas, &window, MARGIN as i64, MARGIN as i64);
        canvas
    }

    /// Auto mode mid-meeting: the toggle on, the silence-gap picker
    /// beside it, the transcript arriving as it is decoded, and the
    /// listening line in the status bar.
    #[test]
    #[ignore = "needs a GPU; run with --ignored to check/update the UI snapshot"]
    fn ui_screenshot_auto() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 640.0))
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                // Not whatever models this machine last picked: both come
                // from settings.json, so a real one would leak into the
                // snapshot and fail the test on the developer's machine.
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                app.auto.on = true;
                *app.auto.status.lock().unwrap() = transcribe::auto::Status {
                    phase: transcribe::auto::Phase::Recording,
                    meeting_secs: 942.0,
                    voiced: true,
                    note: "transcribing the last 45s (60%)".into(),
                    saved: vec!["2026-09-17 0930 Vendor contract review.txt".into()],
                    ..transcribe::auto::Status::default()
                };
                app.transcript = "\
                    Morning everyone, thanks for joining the quarterly planning call.\n\
                    Today we need to settle the budget for the new data centre.\n\
                    Sarah has prepared the cost breakdown, so let's agree a number.\n"
                    .into();
                app
            });
        // Auto mode asks for a repaint every frame, so this can't be run
        // to quiescence the way the static views are — the fonts need two
        // frames, and a third settles the layout.
        harness.run_steps(3);
        harness.snapshot("transcribe-gui-auto");
    }

    /// The history window: what auto mode has filed, each meeting under
    /// the name and one-line summary the model gave it.
    #[test]
    #[ignore = "needs a GPU; run with --ignored to check/update the UI snapshot"]
    fn ui_screenshot_history() {
        fn saved(title: &str, date: &str, duration: &str, summary: &str) -> super::transcripts::Saved {
            super::transcripts::Saved {
                path: format!("{date} {title}.txt").into(),
                meta: super::transcripts::Meta {
                    title: title.into(),
                    date: date.into(),
                    duration: duration.into(),
                    summary: summary.into(),
                },
                bytes: 4096,
                modified: std::time::SystemTime::UNIX_EPOCH,
            }
        }
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 640.0))
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                // Not whatever models this machine last picked: both come
                // from settings.json, so a real one would leak into the
                // snapshot and fail the test on the developer's machine.
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                app.show_history = true;
                app.history = vec![
                    saved(
                        "Data centre budget and migration ownership",
                        "2026-09-17 14:32",
                        "48:12",
                        "The team settled on 400,000 euros and gave Sarah the migration, \
                         with vendor contracts due at the end of the month.",
                    ),
                    saved(
                        "Onboarding doc review",
                        "2026-09-16 09:05",
                        "21:40",
                        "Chris walked through the onboarding guide; the GPU build section \
                         needs rewriting before it goes out.",
                    ),
                    saved(
                        "Vendor contract review",
                        "2026-09-15 16:20",
                        "12:03",
                        "Two of the three quotes came back under budget.",
                    ),
                ];
                app
            });
        harness.run();
        harness.snapshot("transcribe-gui-history");
    }

    /// The model picker opened, so its rows and bars are checked too.
    #[test]
    #[ignore = "needs a GPU; run with --ignored to check/update the UI snapshot"]
    fn ui_screenshot_model_picker() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(860.0, 640.0))
            .with_theme(egui::Theme::Light)
            .build_eframe(|cc| {
                super::setup_theme(&cc.egui_ctx);
                let mut app = super::App::new();
                app.models_dir = Some(fixture_models_dir());
                // Not whatever models this machine last picked: both come
                // from settings.json, so a real one would leak into the
                // snapshot and fail the test on the developer's machine.
                app.model = super::DEFAULT_MODEL.to_owned();
                app.summary_model = super::DEFAULT_SUMMARY_MODEL.to_owned();
                app.source = Some(super::Source::File("standup-2026-09-05.m4a".into()));
                app
            });
        harness.run();
        // Click the model dropdown (second row, left), then move the
        // pointer off the list so no row shows a hover highlight.
        let dropdown = egui::pos2(145.0, 91.0);
        for pressed in [true, false] {
            harness.input_mut().events.push(egui::Event::PointerMoved(dropdown));
            harness.input_mut().events.push(egui::Event::PointerButton {
                pos: dropdown,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            });
            harness.run();
        }
        harness.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(700.0, 400.0)));
        harness.run();
        harness.snapshot("transcribe-gui-model-picker");
    }



    /// What the mic row actually looks like: the monospace counter with
    /// its icon, and the level meter over a synthetic couple of seconds.
    /// Neither can be reached from `App` in a test — a live `Recorder`
    /// needs a real audio device — so they are rendered directly.
    #[test]
    #[ignore = "needs a GPU; run with --ignored to check/update the UI snapshot"]
    fn ui_screenshot_level_meter() {
        use std::collections::VecDeque;

        let history: VecDeque<f32> = (0..super::LEVEL_HISTORY)
            .map(|i| {
                // A couple of words with a gap between them.
                let t = i as f32 / super::LEVEL_HISTORY as f32;
                (((t * 9.0).sin().abs() * 0.22) + 0.01) * if (7..11).contains(&i) { 0.1 } else { 1.0 }
            })
            .collect();
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(320.0, 80.0))
            .with_theme(egui::Theme::Light)
            .build_ui(move |ui| {
                super::setup_theme(ui.ctx());
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{} recording 00:12", super::MICROPHONE))
                            .monospace()
                            .color(super::RED),
                    );
                    super::level_meter(ui, &history, super::GREEN);
                });
            });
        harness.run();
        harness.snapshot("transcribe-gui-level-meter");
    }

    /// Every family that renders an icon must carry the icon font.
    /// egui-phosphor's `add_to_fonts` adds it to `Proportional` and
    /// nothing else, so each other family is appended by hand — and when
    /// one was missed the icon came out as a tofu square: first on the
    /// filled buttons ("{STOP} Stop"), then on the monospace recording
    /// counter ("{MICROPHONE} recording 00:12"). An upgrade that changes
    /// what `add_to_fonts` touches should fail here, not on screen.
    #[test]
    fn every_icon_family_has_the_icon_font() {
        use egui::FontFamily;

        let fonts = super::font_definitions();
        for family in [
            FontFamily::Proportional,
            FontFamily::Monospace,
            FontFamily::Name("plex-medium".into()),
        ] {
            let keys = fonts.families.get(&family).unwrap_or_else(|| {
                panic!("font family {family:?} is not defined");
            });
            assert!(
                keys.iter().any(|k| k == "phosphor"),
                "font family {family:?} cannot render icons: {keys:?}"
            );
        }
    }

    /// The model dropdown picks up where the last run left off — but a
    /// remembered name that no longer exists must not strand the app on a
    /// model it cannot load.
    #[test]
    fn the_last_picked_model_is_restored() {
        use transcribe::settings::Settings;

        let remembered = |model: Option<&str>| {
            super::remembered_model(&Settings {
                model: model.map(str::to_owned),
                ..Settings::default()
            })
        };
        assert_eq!(remembered(None), super::DEFAULT_MODEL, "first run");
        assert_eq!(remembered(Some("parakeet-ultra")), "parakeet-ultra");
        assert_eq!(remembered(Some("tiny")), "tiny");
        // Dropped when parakeet-ultra replaced it: anyone who had it
        // selected lands on the default rather than on a dead name.
        assert_eq!(remembered(Some("parakeet-tdt-0.6b-v3")), super::DEFAULT_MODEL);
        assert_eq!(remembered(Some("ggml-whisper-from-2023")), super::DEFAULT_MODEL);
        assert_eq!(remembered(Some("")), super::DEFAULT_MODEL);
    }

    /// Same for the summary model: the three sizes are a user's choice to
    /// keep, and a name from another build must not strand them on a
    /// model that isn't offered.
    #[test]
    fn the_last_picked_device_is_restored_if_it_still_exists() {
        use transcribe::settings::Settings;
        let remembered = |device: Option<&str>| {
            super::remembered_device(
                &Settings { device: device.map(str::to_owned), ..Settings::default() },
                &[],
            )
        };
        assert_eq!(remembered(None), super::Device::Auto, "first run");
        assert_eq!(remembered(Some("cpu")), super::Device::Cpu);
        assert_eq!(remembered(Some("gpu:0")), super::Device::Auto, "the card is gone");
        assert_eq!(remembered(Some("nonsense")), super::Device::Auto);
    }

    #[test]
    fn the_last_picked_summary_model_is_restored() {
        use transcribe::settings::Settings;

        let remembered = |model: Option<&str>| {
            super::remembered_summary_model(&Settings {
                summary_model: model.map(str::to_owned),
                ..Settings::default()
            })
        };
        assert_eq!(remembered(None), super::DEFAULT_SUMMARY_MODEL, "first run");
        assert_eq!(remembered(Some("qwen3.5-35b-a3b")), "qwen3.5-35b-a3b");
        assert_eq!(remembered(Some("qwen3.5-9b")), "qwen3.5-9b");
        // What the single hard-coded model was called before this list.
        assert_eq!(remembered(Some("Qwen3.5-4B-Q4_K_M.gguf")), super::DEFAULT_SUMMARY_MODEL);
        assert_eq!(remembered(Some("")), super::DEFAULT_SUMMARY_MODEL);
    }

    #[test]
    fn parses_enrollment_time_ranges() {
        assert_eq!(parse_time("  "), Ok(None));
        assert_eq!(parse_time("90"), Ok(Some(90.0)));
        assert_eq!(parse_time("1:30"), Ok(Some(90.0)));
        assert_eq!(parse_time("1:02:03"), Ok(Some(3723.0)));
        assert_eq!(parse_time("abc"), Err("abc"));
        assert_eq!(parse_time("1:-2"), Err("1:-2"));
    }
}
