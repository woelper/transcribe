//! Record a call for a few seconds — the microphone and what the computer
//! plays, as two tracks — and transcribe it with "Me"/"Them" labels.
//!
//!     cargo run --release --example record-call -- 30 models/ggml-base.bin ["mic name"]
//!
//! Also writes the two tracks to me.wav and them.wav (16 kHz mono), which
//! `transcribe me.wav --them them.wav` turns into the same transcript.

use std::time::Duration;

use anyhow::Result;
use transcribe::call::{Labels, transcribe_call};
use transcribe::recorder::{self, CallRecorder};
use transcribe::{Options, WHISPER_SAMPLE_RATE};

fn main() -> Result<()> {
    recorder::init();
    let mut args = std::env::args().skip(1);
    let secs: u64 = args.next().map_or(Ok(10), |s| s.parse())?;
    let model = args.next().filter(|m| !m.is_empty());
    let mic = args.next();

    println!("computer sound available: {}", recorder::system_audio_available());
    let call = CallRecorder::start(mic.as_deref())?;
    println!("recording {secs}s ...");
    for _ in 0..secs * 4 {
        std::thread::sleep(Duration::from_millis(250));
        if let Some(e) = call.error() {
            anyhow::bail!("recording failed: {e}");
        }
        print!("\rmic {:.2}  computer {:.2}  ", call.level(), call.system_level());
        use std::io::Write;
        std::io::stdout().flush()?;
    }
    println!();
    let (me, them) = call.stop().into_16k(&mut |_| {})?;
    println!(
        "me {:.1}s (peak {:.2}), them {:.1}s (peak {:.2})",
        me.len() as f64 / WHISPER_SAMPLE_RATE as f64,
        peak(&me),
        them.len() as f64 / WHISPER_SAMPLE_RATE as f64,
        peak(&them),
    );
    write_wav("me.wav", &me)?;
    write_wav("them.wav", &them)?;

    if let Some(model) = model {
        let opts = Options { model: model.into(), timestamps: true, ..Options::default() };
        let transcript = transcribe_call(me, them, &opts, &Labels::default(), |_| {})?;
        print!("{}", transcript.text);
    }
    Ok(())
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |m, s| m.max(s.abs()))
}

/// 16 kHz mono 16-bit PCM.
fn write_wav(path: &str, samples: &[f32]) -> Result<()> {
    let data_len = (samples.len() * 2) as u32;
    let rate = WHISPER_SAMPLE_RATE as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}
