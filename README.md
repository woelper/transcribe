# Transcribe

![Transcribe](assets/screenshot.png)

<p align="center">
  <a href="https://github.com/woelper/transcribe/releases/latest"><img src="https://img.shields.io/badge/Download-macOS%20%7C%20Linux%20%7C%20Windows-6c5ce7?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest release"></a>
</p>

Local, offline speech-to-text for meetings and recordings. Runs OpenAI's
Whisper via [whisper.cpp](https://github.com/ggerganov/whisper.cpp), and
NVIDIA's Parakeet, Cohere's Transcribe 2, and Alibaba's Qwen3-ASR via
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp),
Metal-accelerated, with speaker detection, voice enrollment (so speakers get
real names), and local transcript summaries. Nothing leaves your machine.

Prebuilt apps for macOS, Linux, and Windows are on the
[releases page](https://github.com/woelper/transcribe/releases). A released
app downloads the models it needs into `~/.transcribe/models` on first use,
starting with the default speech model. It keeps a log, `transcribe.log`,
next to the executable (for the macOS app: in `~/.transcribe/`) — if the
app ever closes on its own, that file says why.

## The app

- **Open file…** loads an audio file (mp3, m4a, wav, flac, ogg) or a video
  (mp4, mov, mkv, webm) — the soundtrack is decoded in Rust via symphonia, no
  ffmpeg needed. Codecs symphonia lacks (Opus in webm/mkv screen recordings,
  AC-3 in movie rips, avi) are handed to `ffmpeg` if it is installed. Or hit
  **Record** to capture from any audio input device — with
  **+ computer sound** on, a call is recorded as two tracks (see
  [Recording calls](#recording-calls)).
- **auto** listens by itself and files every meeting it hears, named after
  what was said (see [Auto mode](#auto-mode)). **History…** lists what it
  has filed.
- **Model dropdown** switches between models and downloads missing ones
  automatically. Whisper large-v3-turbo is the default: 99 languages, the
  best accuracy/speed tradeoff (~19x realtime on an M2 Pro), and the only
  kind that takes the vocabulary and context notes. distil-large-v3.5 is
  faster and slightly more accurate but English-only. **parakeet-tdt-0.6b-v3**
  is more accurate than any Whisper on English and an order of magnitude
  faster, at a third of the size, but covers 25 European languages only.
  **cohere-transcribe-2** (and the smaller **cohere-transcribe-2-nano**)
  leads on its 14 languages (including English and German) with 10 ms word
  timestamps.
  **qwen3-asr-1.7b** covers 52 languages and is by far the most robust to
  background noise. None of the transcribe.cpp models take the
  vocabulary/context prompt (see [Models](#models)).
- Silence and background noise are skipped with a voice-activity model
  (Silero, fetched on first use), so Whisper no longer invents sentences for
  the quiet parts of long recordings.
- **timestamps** / **speakers** toggles add `[HH:MM:SS.mmm --> HH:MM:SS.mmm]` prefixes and
  `Speaker N:` labels; the **count:** dropdown pins the number of people in
  the recording, which avoids phantom extra speakers.
- **Context box** for the meeting name, attendees, and topics of the current
  recording — sent to whisper alongside the vocabulary so names and jargon
  are spelled right.
- **Vocabulary…** edits `vocabulary.md`, a permanent list of terms whisper
  should know (see below).
- **Speakers…** enrolls voices so future transcripts label them by name;
  **Rename…** relabels `Speaker 1` in a finished transcript and enrolls that
  voice in one step (see below).
- **Summarize** writes the minutes — overview, discussion, decisions, open
  questions, action items — with a local language model, using the context
  notes and vocabulary too (downloaded on first use). The **summary** picker
  in the toolbar offers four sizes of Qwen3.5, so the app stays usable on an
  old laptop and gets good on a big machine: **2b** (1.2 GB, the floor — it
  gets the shape of a meeting right but misattributes some action items),
  **4b** (2.6 GB, the default), **9b** (5.4 GB), and **35b-a3b** (15.8 GB,
  the best by a wide margin). The last is a mixture of experts — 35B
  parameters but only ~3B of them run per token — so on a CPU it generates
  *faster* than the dense 9b while keeping the numbers and tradeoffs a
  decision turned on. Give it ~18 GB of RAM.
- **Ask…** answers questions about your meetings, citing the ones the
  answer comes from (see [Asking about your meetings](#asking-about-your-meetings)).
- The transcript is editable in place; **Save transcript…** writes it via a
  file dialog.

### Auto mode

Switch **auto** on and the app listens on its own. It waits for someone to
start talking, records what follows as a meeting, transcribes it in pieces
while it is still running — so the text appears as people speak — and when
the room goes quiet for good, names the meeting after its contents and files
it away. Then it goes back to waiting. You never press Record.

A meeting survives its pauses. Silence only ends one after the gap set
beside the toggle (**1 minute** by default, up to 5), so reading a document,
waiting for someone to join, or a break between agenda items keeps the same
meeting running rather than scattering it across a dozen files. A cough, a
door, or a passing "back in five" never starts one: it takes over a second
of speech to begin, and under eight seconds of talking in total is thrown
away as noise rather than filed.

Finished meetings go to **`transcripts/`** (next to `models/`, or
`~/.transcribe/transcripts` for a released app), one text file each:

```
Title: Q3 data centre budget and migration ownership
Date: 2026-09-17 14:32
Duration: 48:12
Summary: The team settled on 400,000 euros and gave Sarah the migration,
with vendor contracts due at the end of the month.

----------------------------------------------------------------

Good morning everyone, thanks for joining the quarterly planning call.
...
```

The title and the summary line come from whichever local model the
**Summarize** button is set to. Without it downloaded, meetings are
still recorded and filed — just under their date alone. **History…** lists
everything filed, newest first, and opens any of them back into the editor;
its search field finds the meetings that mention all the words typed, with
the line they appear in.

Auto mode holds only the audio it hasn't transcribed yet, so listening all
day costs a bounded amount of memory and writes no audio files. Speaker
detection stays off while it runs (it needs the whole recording to tell
voices apart); run a finished transcript through **Transcribe** with
**speakers** on if you need labels. Closing the window while a meeting is in
progress finishes and files it first.

### Naming speakers (voice enrollment)

Speaker detection labels voices as `Speaker 1`, `Speaker 2`, … To get real
names, enroll each person once: open **Speakers…**, type the name, and either
record ~10 seconds of them talking naturally or pick an existing recording
with **From file…** — optionally with a `from`/`to` time range
(`mm:ss`) pointing at a stretch where only that person speaks, e.g. their
monologue in a meeting recording. The voice fingerprint is stored permanently
in **`speakers.json`** and used by every future transcription — app and CLI —
so whoever's voice matches is labeled by name:

```
[00:01:39.640 --> 00:01:43.280]  Jane: Yeah, that's part of the problem...
```

The easiest enrollment path is after the fact: once a transcript is done, hit
**Rename…**, declare who "Speaker 1" actually is, and Apply — the transcript
is relabeled, and (unless you untick the checkbox) that voice is enrolled
under the new name using its fingerprint from this very recording, so future
transcripts name them automatically.

Re-enrolling the same name replaces that voice. Enrollment quality matters: a
sample recorded with the same mic/setup as your meetings matches best.
Unrecognized voices keep their `Speaker N` numbering. Speaker labels are
reliable for distinct voices and clean turn-taking; heavy crosstalk or very
similar voices can still be confused. Setting the speaker **count** helps
most.

### Vocabulary

The app and the CLI both read **`vocabulary.md`** (editable via the
**Vocabulary…** button) and fold its terms into the whisper prompt, biasing
recognition toward your names and jargon — e.g. listing `Kubernetes` stops it
from being transcribed as "communities". One term per line; markdown
headings, list markers, and `<!-- comments -->` are ignored:

```markdown
## Projects
- Kubernetes
- Grafana

## People
- Jane Doe
```

### Recording calls

Switch on **+ computer sound** next to the device picker and hit **Record**:
the app records the microphone and what the computer plays (the other side
of a Zoom, Teams or Meet call, a video) as two separate tracks, and
transcribes each on its own:

```
Them: Hi, thanks for making the time. Can you hear me okay?
Me: Yes, loud and clear. Shall we start with the rollout plan?
```

- Your own lines are labelled **Me** without any voice detection; with
  **speakers** on, only the other side's voices are told apart (`Speaker 1`,
  `Speaker 2`, enrolled names), and a single voice there stays **Them**.
- Without headphones the microphone hears the speakers too, so the other
  side's words turn up a second time in your track. Those lines are found
  by their words — the same words, said by the other side at the same time —
  and left out; a line where the echo runs straight into your reply loses
  only the echoed words. Short replies ("okay", "thanks") are only dropped
  as echo once the call has shown that the microphone echoes at all.
- The two tracks are kept aligned to the clock: a sound server that pauses
  the computer's sound while nothing plays leaves silence there, not a shift.

Where it works:

- **Linux**: with PulseAudio, or PipeWire with `pipewire-pulse` (the default
  on current desktops) — the default output's monitor is recorded, nothing
  to set up. The app talks to the sound server itself, so no libpulse is
  needed. A system with only ALSA has no toggle.
- **Windows**: the default output is recorded as a loopback.
- **macOS 14.6 and later**: the default output is recorded through a
  process tap; macOS asks once for permission to record system audio
  (`./bundle.sh` puts the usage text into Info.plist).

The CLI does the same for two files recorded elsewhere, e.g. by a call
recorder that keeps the sides apart:

```sh
./target/release/transcribe -t me.wav --them them.wav
```

and `cargo run --release --example record-call -- 30 models/ggml-base.bin`
records 30 seconds of a call and transcribes it.

### Noticing calls, and the calendar

**Calls…** sets up two helpers for calls:

- **notice calls** — when another program (Zoom, Teams, Slack, a browser
  with Meet or Jitsi) starts using the microphone, a strip under the
  controls offers **Record call** (both sides, if the computer's sound can
  be recorded) and the window asks for attention. With **stop with the
  call** on (the default), the recording stops a few seconds after the
  program lets go of the microphone, and the call is transcribed and filed
  in **History** under the meeting's name. Level meters, screen recorders
  taking the computer's sound and the app itself don't count as calls.
  Works on Linux (PulseAudio/PipeWire), macOS 14.2+ (CoreAudio), and
  Windows (WASAPI).
- **Calendar** — paste a private ICS link of your calendar (Google
  Calendar: Settings → your calendar → *Secret address in iCal format*;
  Outlook: Settings → Calendar → Shared calendars → *Publish a calendar* →
  ICS link). It is read every 15 minutes. When a call is recorded during a
  meeting, the meeting's title names it, and the title, attendees and their
  companies (from their mail domains, leaving out gmail.com and the like) go
  into the context box, so Whisper spells them right and the summary knows
  who was there. Recurring meetings, moved or cancelled occurrences and
  Outlook's Windows time zone names are understood. The link is a password
  to your calendar: it is kept in `settings.json` and never logged.

`cargo run --release --example calendar -- '<ICS link>'` shows what the app
reads from a calendar, and `cargo run --release --example watch-calls -- 60`
prints which programs use the microphone and when calls start and end.

### Recording system audio with a loopback driver (older macOS)

Before macOS 14.6, macOS doesn't expose "what's playing" to apps, so
capturing system audio needs a loopback driver such as [BlackHole](https://github.com/ExistentialAudio/BlackHole):

```sh
brew install blackhole-2ch
```

Then in **Audio MIDI Setup**, create a *Multi-Output Device* with both your
speakers/headphones and BlackHole, and set it as the system output (so you
still hear the audio). In the app, pick **BlackHole 2ch** as the recording
device, hit **Record**, play the video/call, then **Stop** and
**Transcribe**.

To capture both sides of a call (their audio *and* your voice), create an
*Aggregate Device* combining BlackHole and your microphone in Audio MIDI
Setup, and record from that instead.

### Asking about your meetings

**Ask…** opens a conversation about what was said: "When do we go live with
Acme?", "What did we decide about hosting?", "Who promised to send the
offer?". It asks about every meeting in **History**, or just the transcript
in the editor, and follow-up questions ("And who trains their staff?") build
on the ones before.

The app finds the passages that answer the question two ways — by its words
(BM25, so names and numbers count) and by meaning (embeddings from
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF),
so "go-live" finds "launch date", in German too) — and hands the best ten to
the summary model, which answers from those alone and cites them as `[n]`.
Under each answer are the meetings it comes from, with an **Open** button.
Everything runs locally: the search model is a one-time 610 MB download,
fetched in the background the first time you ask (until then the search is
by words only), and each meeting is embedded once, into
`.embeddings.json` in the transcripts folder. Answers use the summary model
picked under **Summarize**; Qwen3.5-4B gets facts and sums right where the
2B model slips. On a CPU an answer takes about half a minute to a minute.

`cargo run --release --example ask -- <transcripts dir> "question" "follow-up"`
asks from the command line (`TRANSCRIBE_ASK_MODEL` picks the model).

## Models

| Model | Engine | Languages | Size | English WER* | Notes |
|---|---|---|---|---|---|
| large-v3-turbo (default) | whisper.cpp | 99 | 1.6 GB | 7.8% | vocabulary/context prompt, translation |
| large-v3 | whisper.cpp | 99 | 2.9 GB | 7.4% | most accurate Whisper, slowest |
| distil-large-v3.5 | whisper.cpp | English | 1.5 GB | ≈ large-v3 | ~5x faster than large-v3 |
| parakeet-tdt-0.6b-v3 | transcribe.cpp | 25 European | 705 MB | 6.3% | ~20x faster than large-v3, no prompt, no translation |
| cohere-transcribe-2 | transcribe.cpp | 14 (incl. EN, DE) | 2.4 GB | 4.4% | highest accuracy on EN/DE, 10 ms word timestamps, no prompt |
| cohere-transcribe-2-nano | transcribe.cpp | 14 (incl. EN, DE) | 528 MB | ~5.0% | fastest & smallest high-accuracy model, 10 ms word timestamps, no prompt |
| qwen3-asr-1.7b | transcribe.cpp | 52 | 2.1 GB | ≈ large-v3, far better in noise | no prompt, no translation, segments timed by the VAD |
| qwen3-asr-0.6b | transcribe.cpp | 52 | 811 MB | slightly worse | small; same limits as 1.7b |
| tiny … medium | whisper.cpp | 99 | 75 MB – 1.5 GB | worse | quick drafts |

\*Average word error rate on the Hugging Face Open ASR leaderboard; lower is
better (Qwen3-ASR is not on it; on Whisper's own multilingual and
noisy-speech benchmarks it beats large-v3 clearly). Parakeet's 25
languages are Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian,
Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian,
Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish,
Swedish, and Ukrainian. Because it has no prompt, jargon-heavy meetings
where the vocabulary list matters are better served by a Whisper model.
Long recordings are fed to Parakeet in chunks of a few minutes cut at
silences, so memory stays flat and progress is reported. Qwen3-ASR produces
no timestamps of its own, so each stretch of speech between silences (up to
20 seconds) is decoded on its own and timed by the voice-activity model;
timestamps and speaker labels work as usual, at that granularity.

## Building from source

```sh
./download-model.sh                # fetches ggml-large-v3-turbo (~1.6 GB) into models/
./download-model.sh parakeet       # optional: Parakeet-TDT-0.6B-v3 (~705 MB)
./download-model.sh cohere         # optional: Cohere Transcribe 2 (~2.4 GB) or cohere-nano (~528 MB)
./download-model.sh qwen3-asr      # optional: Qwen3-ASR-1.7B (~2.1 GB)
./download-diarization-models.sh   # optional: speaker-detection models (~35 MB)
cargo build --release
cargo run --release                # starts the app
```

Other Whisper models: `./download-model.sh small` (`tiny`, `base`, `small`,
`medium`, `large-v3`, and `.en` variants). Launch from the repo root so the
app finds `models/`, `vocabulary.md`, and `speakers.json`. A first build
needs CMake (whisper.cpp, llama.cpp, and transcribe.cpp are compiled from
source).

On Linux, `./install-linux.sh` (also included in the release tarball) puts
the binaries in `~/.local/bin` and installs a launcher and icon for the
current user, so Transcribe appears in the app menu and shows its icon in
the dock — on Wayland the icon can only come from such a desktop entry.

For a system-wide install on Debian, Ubuntu and their relatives,
`./build-deb.sh --install` builds a `.deb` (in `target/debian/`) and
installs it: both binaries in `/usr/bin`, plus the launcher and icon. The
installed app is independent of the checkout's `target/` directory and of
the Rust toolchain, so `cargo clean` doesn't take it away. Without
`--install` the script only builds the package; `sudo apt remove
transcribe` uninstalls it.

### GPU on Linux

Released builds and a plain `cargo build --release` use the CPU on Linux
and Windows. To use a graphics card, build with a GPU backend:

```sh
sudo apt install libvulkan-dev glslc spirv-headers   # Debian/Ubuntu
cargo build --release --features vulkan              # NVIDIA, AMD, Intel
cargo build --release --features cuda                # NVIDIA only; needs the CUDA toolkit
```

The backend covers all three engines: Whisper, Parakeet/Qwen3-ASR and the
summary model. Which device is used is decided when the program runs:

| `--device` | |
|---|---|
| `auto` (default) | a dedicated graphics card if there is one, else the CPU. If the card cannot take the model (no driver, not enough memory), one line on stderr says so and the CPU is used |
| `cpu` | the CPU. The GPU drivers are not even loaded |
| `gpu` | the first GPU. Failing to use it is an error, so a wrong setup shows |
| `gpu:<n>` | GPU number `n` from `transcribe --devices` |

`TRANSCRIBE_DEVICE` sets the default for `--device`, so a program that
starts `transcribe` can pin the device without passing new arguments. The
app has the same choice as a **device** picker next to the summary model,
shown only when the build can use a GPU.

`auto` leaves integrated graphics alone: they share the CPU's memory and
are usually slower than the CPU itself (on an Intel UHD 770, Parakeet took
0.6 s for five seconds of speech against 0.37 s on the CPU). Ask for one
with `--device gpu` if you want to try. Software renderers such as
llvmpipe are never offered.

Things to know about a Vulkan build:

- It needs the Vulkan loader (`libvulkan1`) at run time, even to run on the
  CPU.
- `CUDA_VISIBLE_DEVICES=` does not hide a card from Vulkan. To keep a
  process off the GPU, set `TRANSCRIBE_DEVICE=cpu`.
- Each `transcribe` process loads its own copy of the model into GPU
  memory.
- A summary written on the GPU can be worded differently from one written
  on the CPU; transcripts came out identical in testing.

A build is tuned for the processor it is built on: copied to an older
machine, it stops with "Illegal instruction". For a binary that runs on
any x86-64 processor from about 2015 on (AVX2) at full speed, build with

```sh
TRANSCRIBE_CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON" \
  cargo build --release --features vulkan
```

`-DGGML_NATIVE=OFF` alone turns off every vector instruction and is about
five times slower.

`transcribe --serve` names the device it loaded the model on when it
starts, e.g. `serving on Vulkan0 (NVIDIA GeForce RTX 3060), 1.3 GB`, with
the GPU memory the model took where the driver reports it.

To get a double-clickable **Transcribe.app**, install [cargo-bundle](https://github.com/burtonageo/cargo-bundle)
and run `./bundle.sh` (not `cargo bundle` directly — the script picks the GUI
binary and adds the microphone usage description macOS requires). The app
finds `models/` by searching upward from its own location, so keep it inside
the repo or place a `models/` folder next to it.

## Command line

The same engine is available as a CLI for scripting and batch work (built
from source; it isn't part of the releases):

```sh
./target/release/transcribe recording.mp3                 # transcript to stdout
./target/release/transcribe -o out.txt -t recording.m4a   # to file, with timestamps
./target/release/transcribe -d -t meeting.m4a             # with speaker labels
./target/release/transcribe -t screencast.mkv             # video: the soundtrack is used
./target/release/transcribe -m models/parakeet-tdt-0.6b-v3-Q8_0.gguf talk.mp3   # Parakeet
```

The engine follows the model file: `.bin` is Whisper, `.gguf` is
transcribe.cpp (Parakeet, Qwen3-ASR).

| Flag | Effect |
|---|---|
| `-o <file>` | write transcript to file instead of stdout |
| `-t` | prefix segments with `[HH:MM:SS.mmm --> HH:MM:SS.mmm]` |
| `-d` | detect speakers, prefix segments with `Speaker N:` |
| `-l <lang>` | language code (default `auto`) |
| `-b <n>` | beam search width (slower, slightly more accurate; default greedy) |
| `-m <path>` | model path (default `models/ggml-large-v3-turbo.bin`); a `.gguf` selects transcribe.cpp |
| `--no-vad` | decode silence too instead of skipping it with the Silero VAD model |
| `-p <text>` | initial prompt — seed names/jargon or bias output style |
| `--translate` | translate to English |
| `--device <d>` | `auto`, `cpu`, `gpu` or `gpu:<n>` (default: `TRANSCRIBE_DEVICE`, else `auto`); see [GPU on Linux](#gpu-on-linux) |
| `--devices` | list the devices this build can use, and exit |
| `--serve` | keep the model loaded and transcribe one file per line read from stdin, answering each with one JSON line |
| `--them <file>` | the other side of a call as its own track; the input file is then your microphone (see [Recording calls](#recording-calls)) |
| `--me-label <s>` / `--them-label <s>` | labels for the two sides with `--them` (default `Me` / `Them`) |
| `--max-speakers <n>` | cap on distinct speakers for `-d` (default 8) |
| `--speaker-threshold <x>` | voice-similarity cutoff for `-d` (default 0.5); lower merges speakers, higher splits them |

The default initial prompt nudges whisper toward punctuated, capitalized
output (it otherwise tends to lock into an unpunctuated style when a file
starts mid-sentence). Pass `-p "..."` to override it entirely.

Voices can also be enrolled from the command line:
`cargo run --release --example enroll -- sample.m4a "Jane"`.

## Pipeline

1. Decode audio with symphonia (pure Rust); the audio track of video files
   works too, and codecs symphonia lacks fall back to ffmpeg when present
2. Downmix to mono, resample to 16 kHz (rubato FFT resampler)
3. With speaker detection: diarization (onnxruntime) — pyannote
   segmentation-3.0 splits the audio into speaker turns (including gapless
   handoffs, via the model's per-frame speaker classes), wespeaker CAM++
   embeds each turn as a voice fingerprint, and average-linkage agglomerative
   clustering groups turns into speakers
4. Voice activity detection (Silero, via whisper.cpp) marks the stretches
   that contain speech
5. Whisper models: whisper.cpp via whisper-rs, Metal-accelerated, greedy
   decoding with temperature fallback, decoding only the speech stretches.
   Parakeet: transcribe.cpp via transcribe-cpp, fed chunks of up to four
   minutes cut at silences; its word timestamps are regrouped into segments
   at pauses and sentence ends. Qwen3-ASR: the same, but one decode per
   stretch of speech, timed by the VAD boundaries
6. With speaker detection: each segment is labeled with the speaker whose
   turns overlap it most

If two speakers get merged, raise `--speaker-threshold`; if one person splits
into several labels, lower it (CLI only; the app's **count** dropdown covers
the common case).

## Releases

`./release.sh [major|minor|patch|X.Y.Z]` bumps the version in Cargo.toml,
commits, and creates an annotated tag whose body is an AI-generated
changelog (via the `claude` CLI; falls back to the raw commit list).
Pushing the tag (`git push origin HEAD --follow-tags`) triggers a GitHub
Actions workflow that builds macOS (Transcribe.app, arm64), Linux, and
Windows artifacts and attaches them to a [release](https://github.com/woelper/transcribe/releases)
whose notes are taken from the tag body. Only macOS gets Metal
acceleration; the other released builds run on the CPU (a GPU build for
Linux is built from source, see [GPU on Linux](#gpu-on-linux)).
