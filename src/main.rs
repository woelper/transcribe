use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use transcribe::device::{self, Device};
use transcribe::download::{VAD_MODEL_FILE, VAD_MODEL_URL};
use transcribe::{DiarizeModels, Options, Progress};

/// Transcribe an audio or video file locally with Whisper or Parakeet (Metal-accelerated).
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Input audio or video file (mp3, m4a, wav, flac, ogg, mp4, mkv, webm,
    /// ...). Codecs the built-in decoder lacks, such as Opus and AC-3, are
    /// handed to ffmpeg if it is installed
    #[arg(required_unless_present_any = ["serve", "devices"])]
    audio: Option<PathBuf>,
    /// Keep the model loaded and transcribe one file per line read from stdin; prints one
    /// JSON line per file ({"text": …} or {"error": …}). For callers that transcribe often
    /// (e.g. a phone assistant): the model is loaded once instead of for every file.
    #[arg(long)]
    serve: bool,

    /// The other side of a call, recorded as its own track (what the
    /// computer played); AUDIO is then the microphone. Lines are labelled
    /// "Me" and "Them", and words the microphone picked up from the
    /// speakers are dropped from its track
    #[arg(long, value_name = "AUDIO")]
    them: Option<PathBuf>,

    /// Label for the microphone's lines with --them
    #[arg(long, default_value = "Me", requires = "them")]
    me_label: String,

    /// Label for the other side's lines with --them (with --diarize and
    /// several voices there, they are told apart instead)
    #[arg(long, default_value = "Them", requires = "them")]
    them_label: String,

    /// Where to run the model: "auto" (a discrete GPU if this build can use
    /// one, else the CPU; falls back to the CPU if the GPU fails), "cpu",
    /// "gpu" (the first GPU; failing to use it is an error) or "gpu:<n>"
    /// (see --devices). A build without a GPU backend always uses the CPU
    #[arg(long, env = device::DEVICE_ENV, default_value = "auto")]
    device: Device,

    /// List the devices this build can use, and exit
    #[arg(long)]
    devices: bool,

    /// Path to a speech model: a ggml Whisper .bin, or the Parakeet .gguf
    /// (see download-model.sh)
    #[arg(short, long, default_value = "models/ggml-large-v3-turbo.bin")]
    model: PathBuf,

    /// Write the transcript to this file instead of stdout
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Language spoken in the audio ("auto" to detect)
    #[arg(short, long, default_value = "auto")]
    language: String,

    /// Use beam search with this width instead of greedy decoding
    /// (slightly more accurate, slower)
    #[arg(short, long)]
    beam_size: Option<i32>,

    /// Prefix each segment with [HH:MM:SS.mmm --> HH:MM:SS.mmm] timestamps
    #[arg(short, long)]
    timestamps: bool,

    /// Keep filler words and false starts (models with clean/verbatim mode, e.g. Cohere Transcribe 2)
    #[arg(long)]
    verbatim: bool,

    /// Translate the transcript to English
    #[arg(long)]
    translate: bool,

    /// Number of CPU threads (default: min(8, available cores))
    #[arg(long)]
    threads: Option<i32>,

    /// Initial prompt to bias style/vocabulary (e.g. names, jargon).
    /// Default: a punctuation nudge, plus the terms from vocabulary.md
    /// if that file exists (see README)
    #[arg(short, long)]
    prompt: Option<String>,

    /// Decode silence and noise too, instead of skipping them with voice
    /// activity detection (the VAD model is fetched on first use)
    #[arg(long)]
    no_vad: bool,

    /// Detect speakers and prefix each segment with "Speaker N:"
    /// (needs the diarization models, see download-diarization-models.sh)
    #[arg(short, long)]
    diarize: bool,

    /// Path to the pyannote segmentation ONNX model
    #[arg(long, default_value = "models/segmentation-3.0.onnx")]
    segmentation_model: PathBuf,

    /// Path to the wespeaker embedding ONNX model
    #[arg(long, default_value = "models/wespeaker_en_voxceleb_CAM++.onnx")]
    embedding_model: PathBuf,

    /// Maximum number of distinct speakers to detect
    #[arg(long, default_value_t = 8)]
    max_speakers: usize,

    /// Similarity threshold for matching a voice to a known speaker
    /// (lower merges speakers, higher splits them)
    #[arg(long, default_value_t = 0.5)]
    speaker_threshold: f32,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.devices {
        return list_devices();
    }
    if args.device == Device::Cpu {
        // Pinned to the CPU for the life of the process: keep the GPU
        // drivers from being loaded at all.
        device::keep_gpus_out();
    }
    if !args.model.exists() {
        bail!(
            "model not found at {}\nrun ./download-model.sh to fetch it",
            args.model.display()
        );
    }
    if args.diarize {
        for path in [&args.segmentation_model, &args.embedding_model] {
            if !path.exists() {
                bail!(
                    "diarization model not found at {}\nrun ./download-diarization-models.sh to fetch it",
                    path.display()
                );
            }
        }
    }

    let vocabulary = match args.prompt {
        Some(_) => String::new(),
        None => {
            let path = transcribe::vocabulary_path();
            match std::fs::read_to_string(&path) {
                Ok(vocabulary) => {
                    eprintln!("using vocabulary from {}", path.display());
                    vocabulary
                }
                Err(_) => String::new(),
            }
        }
    };
    let prompt = match args.prompt {
        Some(prompt) => prompt,
        None if vocabulary.is_empty() => transcribe::DEFAULT_PROMPT.into(),
        None => transcribe::prompt_with_vocabulary(&vocabulary),
    };

    let vad_model = if args.no_vad {
        None
    } else {
        let path = args
            .model
            .parent()
            .map_or_else(|| PathBuf::from(VAD_MODEL_FILE), |dir| dir.join(VAD_MODEL_FILE));
        if !path.exists() {
            eprintln!("downloading voice activity model to {} ...", path.display());
            transcribe::download::download(VAD_MODEL_URL, &path, |_, _| {})
                .context("failed to download the VAD model (pass --no-vad to skip it)")?;
        }
        Some(path)
    };

    let speakers_path = transcribe::speakers_path();
    let profiles = transcribe::load_speaker_profiles(&speakers_path)?;
    if args.diarize && !profiles.is_empty() {
        eprintln!(
            "using {} enrolled speaker profile(s) from {}",
            profiles.len(),
            speakers_path.display()
        );
    }

    let opts = Options {
        model: args.model,
        language: args.language,
        beam_size: args.beam_size,
        translate: args.translate,
        threads: args.threads,
        prompt,
        timestamps: args.timestamps,
        known_speakers: profiles.iter().map(|p| p.name.clone()).collect(),
        context: vocabulary,
        vad_model,
        device: args.device,
        verbatim: args.verbatim,
        diarize: args.diarize.then_some(DiarizeModels {
            segmentation_model: args.segmentation_model,
            embedding_model: args.embedding_model,
            max_speakers: args.max_speakers,
            threshold: args.speaker_threshold,
            profiles,
        }),
    };

    if args.serve {
        return serve(&opts);
    }
    let audio = args.audio.expect("required unless --serve");
    let report = |progress| match progress {
        Progress::Decoded { audio_secs, took_secs } => {
            eprintln!("decoded {audio_secs:.1}s of audio in {took_secs:.1}s");
        }
        Progress::DetectingSpeakers => eprintln!("detecting speakers ..."),
        Progress::Diarized { segments, took_secs } => {
            eprintln!("diarized {segments} speech segment(s) in {took_secs:.1}s");
        }
        Progress::Transcribing { percent } => eprint!("\rtranscribing... {percent}%"),
        Progress::Segment { .. } => {}
        Progress::Transcribed { took_secs, realtime_factor } => {
            eprintln!("\rtranscribed in {took_secs:.1}s ({realtime_factor:.1}x realtime)");
        }
    };
    let transcript = match &args.them {
        None => {
            eprintln!("decoding {} ...", audio.display());
            transcribe::transcribe(&audio, &opts, report)?
        }
        Some(them) => {
            eprintln!("decoding {} and {} ...", audio.display(), them.display());
            let me = transcribe::decode_to_mono_16k(&audio)?;
            let them = transcribe::decode_to_mono_16k(them)?;
            let labels = transcribe::call::Labels { me: args.me_label, them: args.them_label };
            transcribe::call::transcribe_call(me, them, &opts, &labels, report)?
        }
    };
    if let Some(speakers) = transcript.speakers {
        eprintln!("{speakers} speaker(s) in the transcript");
    }
    if transcript.incomplete > 0 {
        eprintln!(
            "warning: {} stretch(es) ran past what this model can decode in one go and \
             are missing words (see transcribe.log); a Whisper model handles those better",
            transcript.incomplete
        );
    }
    let similarities = |matches: &[(String, f32)]| -> String {
        matches
            .iter()
            .map(|(name, s)| format!("{name} ({s:.2})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !transcript.speaker_matches.is_empty() {
        eprintln!("recognized voices: {}", similarities(&transcript.speaker_matches));
    }
    if !transcript.weak_matches.is_empty() {
        eprintln!(
            "too weak to apply: {} — consider re-enrolling from this recording's audio",
            similarities(&transcript.weak_matches)
        );
    }

    match &args.output {
        Some(path) => {
            std::fs::write(path, &transcript.text)
                .with_context(|| format!("failed to write {}", path.display()))?;
            eprintln!("transcript written to {}", path.display());
        }
        None => print!("{}", transcript.text),
    }

    Ok(())
}

/// `--serve`: one file path per stdin line → one JSON line on stdout. The model stays loaded.
fn serve(opts: &Options) -> Result<()> {
    use std::io::{BufRead, Write};
    transcribe::keep_models(true);
    let mut out = std::io::stdout().lock();
    // Loads the model, so that a GPU that cannot take it is known (and
    // given up for the CPU) before the first caller is waiting.
    let on = transcribe::prepare(opts)?;
    eprintln!("serving on {on}: one audio file path per line");
    for line in std::io::stdin().lock().lines() {
        let path = line?;
        let path = path.trim();
        if path.is_empty() {
            continue;
        }
        let reply = match transcribe::transcribe(std::path::Path::new(path), opts, |_| {}) {
            Ok(t) => serde_json::json!({ "text": t.text.split_whitespace().collect::<Vec<_>>().join(" ") }),
            Err(e) => serde_json::json!({ "error": format!("{e:#}") }),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}

/// `--devices`: what `--device` can choose from in this build.
fn list_devices() -> Result<()> {
    let gpus = device::gpus();
    println!("cpu");
    for gpu in &gpus {
        let memory = if gpu.memory_total > 0 {
            format!(
                ", {} ({} free)",
                device::format_bytes(gpu.memory_total),
                device::format_bytes(gpu.memory_free)
            )
        } else {
            String::new()
        };
        let integrated = if gpu.integrated { ", integrated" } else { "" };
        println!("gpu:{}  {gpu}{integrated}{memory}", gpu.index);
    }
    if gpus.is_empty() {
        if cfg!(any(feature = "vulkan", feature = "cuda", target_os = "macos")) {
            eprintln!("no GPU: no driver offers a device to this build's GPU backend");
        } else {
            eprintln!(
                "no GPU: this build has no GPU backend \
                 (build with `--features vulkan` or `--features cuda`)"
            );
        }
    } else if cfg!(target_os = "macos") {
        eprintln!("auto uses gpu:0");
    } else {
        match gpus.iter().find(|gpu| !gpu.integrated) {
            Some(gpu) => eprintln!("auto uses gpu:{}", gpu.index),
            None => eprintln!("auto uses the cpu: integrated GPUs are only used when asked for"),
        }
    }
    Ok(())
}
