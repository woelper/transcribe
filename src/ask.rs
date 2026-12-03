//! Asking questions about meetings: one, or all of them in History.
//!
//! The question picks the passages (word search, plus meaning search when
//! the embedding model is there, see [`crate::library`]); the summary
//! model answers from them and cites them by number, and the citations
//! come back as sources pointing at the meetings. Earlier questions and
//! answers ride along, so a follow-up ("and what about the budget?")
//! makes sense.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::device::Device;
use crate::embed::{self, Cache, Embedder};
use crate::library::{Document, Index};

/// Passages put before the model. Each is about 300 words, so this stays
/// well inside the answer model's context with room for the meeting list.
const PASSAGES: usize = 10;
/// Meetings listed by title, date and gist, for questions about them as
/// a whole ("when did we last talk to Acme?").
const LISTED: usize = 80;

/// What to answer from, and with what.
pub struct Request<'a> {
    pub question: &'a str,
    /// Earlier questions and answers in this conversation, oldest first.
    pub history: &'a [(String, String)],
    pub docs: Vec<Document>,
    /// The chat model that writes the answer.
    pub model: &'a Path,
    /// The embedding model, when it is on disk; without it, the search is
    /// by words alone.
    pub embed_model: Option<&'a Path>,
    /// Where embeddings are kept between runs.
    pub cache: Option<PathBuf>,
    pub device: Device,
}

/// Where the work is, for a status line.
pub enum Progress<'a> {
    /// Embedding passages not seen before.
    Reading { done: usize, total: usize },
    /// The model is reading the excerpts.
    Thinking,
    /// The answer so far.
    Answer(&'a str),
}

#[derive(Debug, Clone)]
pub struct Answer {
    pub text: String,
    /// The excerpts the answer cites (all that were given, if it cites
    /// none), in citation order.
    pub sources: Vec<Source>,
}

#[derive(Debug, Clone)]
pub struct Source {
    /// The number the answer cites it by.
    pub n: usize,
    /// "Rollout plan (2026-12-03 10:00)"
    pub label: String,
    /// The meeting's file; None for the transcript in the editor.
    pub path: Option<PathBuf>,
    pub excerpt: String,
}

pub fn ask(request: Request<'_>, progress: &dyn Fn(Progress<'_>)) -> Result<Answer> {
    anyhow::ensure!(!request.docs.is_empty(), "there are no meetings to ask about yet");
    // A follow-up searches with what came before: "and the budget?" alone
    // finds nothing.
    let search_text = match request.history.last() {
        Some((previous, _)) => format!("{previous} {}", request.question),
        None => request.question.to_owned(),
    };
    let index = Index::new(request.docs);
    let meaning = match request.embed_model {
        Some(path) if !index.passages.is_empty() => {
            match meaning_ranking(&index, path, request.cache.as_deref(), &search_text, request.device, progress) {
                Ok(ranking) => Some(ranking),
                // Words alone still answer most questions.
                Err(e) => {
                    log::warn!("ask: searching by meaning failed, by words only: {e:#}");
                    None
                }
            }
        }
        _ => None,
    };
    let mut hits = index.search(&search_text, meaning.as_deref(), PASSAGES);
    // In meeting order, so the model reads a conversation forwards.
    hits.sort_by_key(|&i| (index.passages[i].doc, i));

    let material = material(&index, &hits, request.history, request.question);
    progress(Progress::Thinking);
    let text = crate::summarize::answer(request.model, &material, request.device, &|partial| {
        progress(Progress::Answer(partial))
    })?;

    let source = |n: usize| {
        let passage = &index.passages[hits[n - 1]];
        let doc = &index.docs[passage.doc];
        Source { n, label: doc.label(), path: doc.path.clone(), excerpt: passage.text.clone() }
    };
    let mut cited = citations(&text, hits.len());
    if cited.is_empty() {
        cited = (1..=hits.len()).collect();
    }
    Ok(Answer { text, sources: cited.into_iter().map(source).collect() })
}

/// Passages ranked by similarity to the question, embedding the ones not
/// in the cache first.
fn meaning_ranking(
    index: &Index,
    model: &Path,
    cache_path: Option<&Path>,
    question: &str,
    device: Device,
    progress: &dyn Fn(Progress<'_>),
) -> Result<Vec<usize>> {
    let embedder = Embedder::load(model, device)?;
    let mut cache = match cache_path {
        Some(path) => Cache::open(path),
        None => Cache::default(),
    };
    let texts: Vec<&str> = index.passages.iter().map(|p| p.text.as_str()).collect();
    let missing: Vec<&str> = texts.iter().copied().filter(|t| cache.get(t).is_none()).collect();
    if !missing.is_empty() {
        let total = missing.len();
        // In batches, saving between them: a long first run that is
        // interrupted keeps what it did.
        for (batch, chunk) in missing.chunks(32).enumerate() {
            let vectors = embedder.passages(chunk, &|done, _| {
                progress(Progress::Reading { done: batch * 32 + done, total })
            })?;
            for (text, vector) in chunk.iter().zip(vectors) {
                cache.insert(text, vector);
            }
            if cache_path.is_some()
                && let Err(e) = cache.save(&texts)
            {
                log::warn!("ask: could not save embeddings: {e:#}");
            }
        }
    }
    let query = embedder.query(question)?;
    let mut scored: Vec<(usize, f32)> = texts
        .iter()
        .enumerate()
        .filter_map(|(i, t)| Some((i, embed::similarity(&query, cache.get(t)?))))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(scored.into_iter().map(|(i, _)| i).collect())
}

/// The user message for the answer model.
fn material(index: &Index, hits: &[usize], history: &[(String, String)], question: &str) -> String {
    let mut out = String::from("Meetings:\n");
    for doc in index.docs.iter().take(LISTED) {
        out.push_str(&format!("- {}", doc.label()));
        if !doc.summary.is_empty() {
            out.push_str(&format!(": {}", doc.summary));
        }
        out.push('\n');
    }
    if index.docs.len() > LISTED {
        out.push_str(&format!("- … and {} older ones\n", index.docs.len() - LISTED));
    }
    out.push_str("\nExcerpts:\n");
    if hits.is_empty() {
        out.push_str("(none matched the question)\n");
    }
    for (n, &i) in hits.iter().enumerate() {
        let passage = &index.passages[i];
        out.push_str(&format!(
            "\n[{}] from {}:\n{}\n",
            n + 1,
            index.docs[passage.doc].label(),
            passage.text
        ));
    }
    if !history.is_empty() {
        out.push_str("\nEarlier in this conversation:\n");
        for (q, a) in history {
            out.push_str(&format!("Q: {q}\nA: {a}\n"));
        }
    }
    out.push_str(&format!("\nQuestion: {question}\n\n"));
    // Repeated at the end, where small models still heed it.
    let language = match language(question) {
        Some(language) => format!("write in {language}, the language of the question"),
        None => "write in the language the question is asked in".to_owned(),
    };
    out.push_str(&format!(
        "Answer from the excerpts only, cite each one you use as [n], and {language}. \
         If the answer needs arithmetic, show the sum in one line. Plain text, no \
         Markdown."
    ));
    out
}

/// English or German, judged by the little words of the question. The
/// model left to judge for itself answers in the language of the
/// meetings, not of the question.
fn language(question: &str) -> Option<&'static str> {
    const GERMAN: &[&str] = &[
        "der", "die", "das", "und", "ist", "sind", "wir", "was", "wie", "wann", "wo", "wohin",
        "wer", "welche", "welcher", "nicht", "mit", "ein", "eine", "ich", "es", "auf", "für",
        "zu", "von", "den", "dem", "haben", "hat", "gibt", "noch", "auch", "warum", "bis",
    ];
    const ENGLISH: &[&str] = &[
        "the", "and", "is", "are", "we", "what", "how", "when", "where", "who", "which", "do",
        "does", "did", "with", "a", "an", "to", "of", "for", "on", "our", "their", "they", "it",
        "has", "have", "was", "were", "why", "until", "about",
    ];
    let words: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let umlauts = question.chars().any(|c| "äöüßÄÖÜ".contains(c)) as usize;
    let german = words.iter().filter(|w| GERMAN.contains(&w.as_str())).count() + umlauts;
    let english = words.iter().filter(|w| ENGLISH.contains(&w.as_str())).count();
    match german.cmp(&english) {
        std::cmp::Ordering::Greater => Some("German"),
        std::cmp::Ordering::Less => Some("English"),
        std::cmp::Ordering::Equal => None,
    }
}

/// The excerpt numbers an answer cites, in order of first citation:
/// `[2]`, `[1][3]`, `[1, 3]`, `[1-3]`.
pub fn citations(answer: &str, max: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rest = answer;
    while let Some(open) = rest.find('[') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find(']') else { break };
        let inside = &rest[..close];
        rest = &rest[close + 1..];
        let mut numbers = Vec::new();
        for part in inside.split([',', ';']) {
            let part = part.trim();
            let range = part.split_once(['-', '–']).map(|(a, b)| (a.trim().parse::<usize>(), b.trim().parse::<usize>()));
            match range {
                Some((Ok(a), Ok(b))) if a <= b && b - a < 20 => numbers.extend(a..=b),
                Some(_) => {}
                None => match part.parse::<usize>() {
                    Ok(n) => numbers.push(n),
                    Err(_) => {
                        numbers.clear();
                        break;
                    }
                },
            }
        }
        for n in numbers {
            if (1..=max).contains(&n) && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// Markdown the model writes anyway, made plain for a text label: bold
/// and italic marks out, list bullets as "•", heading marks dropped.
pub fn plain(answer: &str) -> String {
    answer
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            let indent = &line[..line.len() - trimmed.len()];
            let line = match trimmed.strip_prefix("* ").or_else(|| trimmed.strip_prefix("- ")) {
                Some(item) => format!("{indent}• {}", item.trim_start()),
                None => format!("{indent}{}", trimmed.trim_start_matches('#').trim_start()),
            };
            line.replace("**", "").replace("__", "")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Without citation brackets, for showing an answer as plain prose next
/// to its list of sources.
pub fn strip_citations(answer: &str) -> String {
    let mut out = String::new();
    let mut rest = answer;
    while let Some(open) = rest.find('[') {
        let close = rest[open..].find(']').map(|c| open + c);
        match close {
            Some(close) if !citations(&rest[open..=close], usize::MAX).is_empty() => {
                out.push_str(rest[..open].trim_end_matches(' '));
                rest = &rest[close + 1..];
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citations_are_read_in_all_usual_shapes() {
        let answer = "Live in March [2]. Acme approved it [1][3], see also [1, 4] and [5-6]. \
                      Not a citation: [sic], [99].";
        assert_eq!(citations(answer, 6), [2, 1, 3, 4, 5, 6]);
        assert!(citations("no sources", 3).is_empty());
    }

    #[test]
    fn material_lists_meetings_excerpts_and_the_conversation() {
        let doc = |title: &str, text: &str| Document {
            path: None,
            title: title.into(),
            date: "2026-12-03 10:00".into(),
            summary: "Went over the plan.".into(),
            text: text.into(),
        };
        let index = Index::new(vec![doc("Rollout plan", "Them: Live in March."), doc("Budget", "Me: Approved.")]);
        let history = [("When do we go live?".to_owned(), "In March [1].".to_owned())];
        let text = material(&index, &[0], &history, "And the budget?");
        assert!(text.contains("- Rollout plan (2026-12-03 10:00): Went over the plan.\n- Budget"));
        assert!(text.contains("[1] from Rollout plan (2026-12-03 10:00):\nThem: Live in March."));
        assert!(text.contains("Q: When do we go live?\nA: In March [1]."));
        assert!(text.contains("\nQuestion: And the budget?\n"));
    }

    #[test]
    fn the_question_says_which_language_to_answer_in() {
        assert_eq!(language("When do we go live with Acme?"), Some("English"));
        assert_eq!(language("and when?"), Some("English"));
        assert_eq!(language("Was kosten die Lizenzen?"), Some("German"));
        assert_eq!(language("Wohin ziehen wir um?"), Some("German"));
        assert_eq!(language("Hetzner?"), None);
    }

    #[test]
    fn markdown_is_made_plain() {
        assert_eq!(
            plain("## Result\nLive on **March 9th** [1].\n*   **Christian** trains\n- also this"),
            "Result\nLive on March 9th [1].\n• Christian trains\n• also this"
        );
        assert_eq!(plain("2 * 3 = 6"), "2 * 3 = 6");
    }

    #[test]
    fn citation_marks_can_be_taken_out() {
        assert_eq!(strip_citations("Live in March [2]. Done [1][3]."), "Live in March. Done.");
        assert_eq!(strip_citations("A list [sic] stays."), "A list [sic] stays.");
    }
}
