//! Ask a question about the meetings in a transcripts directory.
//!
//!     cargo run --release --example ask -- transcripts "When do we go live with Acme?"
//!
//! Uses the summary model `models/Qwen3.5-4B-Q4_K_M.gguf` (or the model in
//! TRANSCRIBE_ASK_MODEL) and, when it is there, the embedding model.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use transcribe::ask::{self, Progress, Request};
use transcribe::embed::{CACHE_FILE, EMBED_MODEL_FILE};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: ask <transcripts dir> <question>..."));
    let questions: Vec<String> = args.collect();
    let model = std::env::var("TRANSCRIBE_ASK_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models/Qwen3.5-4B-Q4_K_M.gguf"));
    let embed = Path::new("models").join(EMBED_MODEL_FILE);
    let mut history: Vec<(String, String)> = Vec::new();
    for question in questions {
        println!("\nQ: {question}");
        let started = std::time::Instant::now();
        let answer = ask::ask(
            Request {
                question: &question,
                history: &history,
                docs: transcribe::library::load_dir(&dir),
                model: &model,
                embed_model: embed.exists().then_some(embed.as_path()),
                cache: Some(dir.join(CACHE_FILE)),
                device: transcribe::device::Device::Auto,
            },
            &|p| {
                if let Progress::Reading { done, total } = p {
                    eprint!("\rreading passages {done}/{total}");
                }
            },
        )?;
        println!("A: {}", answer.text);
        for source in &answer.sources {
            println!("   [{}] {}", source.n, source.label);
        }
        println!("   ({:.1}s)", started.elapsed().as_secs_f64());
        std::io::stdout().flush()?;
        history.push((question, answer.text));
    }
    Ok(())
}
