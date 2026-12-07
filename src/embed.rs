//! Text embeddings for searching meetings by meaning (see
//! [`crate::library`]), with llama.cpp and Qwen3-Embedding-0.6B: small,
//! multilingual, and good at matching a question to the passage that
//! answers it.
//!
//! Embedding a passage takes a moment, so vectors are kept in a cache
//! file next to the transcripts, keyed by the passage's text: a meeting is
//! embedded once, however often it is searched.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use serde::{Deserialize, Serialize};

use crate::device::{self, Device, Target};

pub const EMBED_MODEL_FILE: &str = "Qwen3-Embedding-0.6B-Q8_0.gguf";
pub const EMBED_MODEL_URL: &str =
    "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf";
/// Download size, for the status line.
pub const EMBED_MODEL_MB: u32 = 610;

/// Longest passage embedded, in tokens; the rest of a longer one is cut.
const MAX_TOKENS: usize = 1024;

/// How Qwen3-Embedding wants a search phrased: the task, then the query.
/// Passages are embedded as they are.
const QUERY_TASK: &str =
    "Given a question about recorded meetings, retrieve transcript passages that answer it";

/// A loaded embedding model.
pub struct Embedder {
    model: LlamaModel,
}

impl Embedder {
    /// Load the model at `path` on `device` (the CPU if the GPU cannot
    /// take it and the device was picked automatically).
    pub fn load(path: &Path, device: Device) -> Result<Embedder> {
        let backend = crate::summarize::backend()?;
        let target = device.resolve()?;
        let load = |target: &Target| {
            LlamaModel::load_from_file(backend, path, &crate::summarize::model_params(target))
                .with_context(|| format!("failed to load {}", path.display()))
        };
        let model = match load(&target) {
            Err(e) if target.falls_back() => {
                if let Target::Gpu { gpu, .. } = &target {
                    device::fell_back(gpu, "the embedding model", &format!("{e:#}"));
                }
                load(&Target::Cpu)?
            }
            result => result?,
        };
        Ok(Embedder { model })
    }

    /// Embed passages, reporting progress as (done, total).
    pub fn passages(&self, texts: &[&str], progress: &dyn Fn(usize, usize)) -> Result<Vec<Vec<f32>>> {
        let backend = crate::summarize::backend()?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
        let params = LlamaContextParams::default()
            .with_embeddings(true)
            .with_pooling_type(LlamaPoolingType::Last)
            .with_n_ctx(std::num::NonZeroU32::new(MAX_TOKENS as u32 + 16))
            .with_n_batch(MAX_TOKENS as u32 + 16)
            .with_n_ubatch(MAX_TOKENS as u32 + 16)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = self
            .model
            .new_context(backend, params)
            .context("failed to create the embedding context")?;
        let vocab = self.model.vocab();
        let mut out = Vec::with_capacity(texts.len());
        let mut batch = LlamaBatch::new(MAX_TOKENS + 16, 1);
        for (i, text) in texts.iter().enumerate() {
            // With the end-of-text token the GGUF asks for: the last token's
            // state is the embedding.
            let mut tokens = vocab.tokenize(text.as_bytes(), true, true);
            if tokens.len() > MAX_TOKENS {
                let last = *tokens.last().expect("not empty");
                tokens.truncate(MAX_TOKENS - 1);
                tokens.push(last);
            }
            ctx.clear_kv_cache();
            batch.clear();
            for (pos, &token) in tokens.iter().enumerate() {
                batch.add(token, pos as i32, &[0], true)?;
            }
            ctx.decode(&mut batch).context("embedding failed")?;
            let vector = ctx.embeddings_seq_ith(0).context("no embedding")?;
            out.push(normalized(vector));
            progress(i + 1, texts.len());
        }
        Ok(out)
    }

    /// Embed a question for searching passages.
    pub fn query(&self, question: &str) -> Result<Vec<f32>> {
        let text = format!("Instruct: {QUERY_TASK}\nQuery: {question}");
        let mut vectors = self.passages(&[&text], &|_, _| {})?;
        vectors.pop().context("no embedding")
    }
}

fn normalized(vector: &[f32]) -> Vec<f32> {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::EPSILON);
    vector.iter().map(|x| x / norm).collect()
}

/// Cosine similarity of two normalized vectors.
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Passage vectors kept between runs, by a hash of the passage text.
#[derive(Default, Serialize, Deserialize)]
pub struct Cache {
    /// The model the vectors come from; another model's are useless.
    model: String,
    vectors: HashMap<String, Vec<f32>>,
    #[serde(skip)]
    path: Option<PathBuf>,
    #[serde(skip)]
    dirty: bool,
}

/// Cache file inside the transcripts directory.
pub const CACHE_FILE: &str = ".embeddings.json";

impl Cache {
    /// The cache at `path`, or an empty one if it is missing, unreadable
    /// or from another model.
    pub fn open(path: &Path) -> Cache {
        let cache = std::fs::read_to_string(path)
            .ok()
            .and_then(|json| serde_json::from_str::<Cache>(&json).ok())
            .filter(|c| c.model == EMBED_MODEL_FILE);
        Cache {
            model: EMBED_MODEL_FILE.into(),
            vectors: cache.map(|c| c.vectors).unwrap_or_default(),
            path: Some(path.to_owned()),
            dirty: false,
        }
    }

    pub fn get(&self, text: &str) -> Option<&Vec<f32>> {
        self.vectors.get(&key(text))
    }

    pub fn insert(&mut self, text: &str, vector: Vec<f32>) {
        self.vectors.insert(key(text), vector);
        self.dirty = true;
    }

    /// Write the cache back if anything was added. Vectors of passages no
    /// longer in `keep` (deleted meetings) are dropped on the way.
    pub fn save(&mut self, keep: &[&str]) -> Result<()> {
        let Some(path) = self.path.clone() else { bail!("cache has no file") };
        let keep: std::collections::HashSet<String> = keep.iter().map(|t| key(t)).collect();
        let before = self.vectors.len();
        self.vectors.retain(|k, _| keep.contains(k));
        if !self.dirty && self.vectors.len() == before {
            return Ok(());
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Four decimals are plenty for ranking and keep the file small.
        let rounded = Cache {
            model: self.model.clone(),
            vectors: self
                .vectors
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().map(|x| (x * 1e4).round() / 1e4).collect()))
                .collect(),
            path: None,
            dirty: false,
        };
        std::fs::write(&path, serde_json::to_string(&rounded)?)
            .with_context(|| format!("failed to write {}", path.display()))?;
        self.dirty = false;
        Ok(())
    }
}

/// FNV-1a of the text: stable across builds, unlike std's hasher.
fn key(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_keeps_vectors_for_passages_still_there() {
        let dir = std::env::temp_dir().join("transcribe-embed-cache-test");
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(CACHE_FILE);
        let mut cache = Cache::open(&path);
        cache.insert("kept", vec![0.6, 0.8]);
        cache.insert("gone", vec![1.0, 0.0]);
        cache.save(&["kept"]).unwrap();
        let cache = Cache::open(&path);
        assert_eq!(cache.get("kept"), Some(&vec![0.6, 0.8]));
        assert_eq!(cache.get("gone"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keys_are_stable() {
        assert_eq!(key(""), "cbf29ce484222325");
        assert_ne!(key("a"), key("b"));
    }
}
