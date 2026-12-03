//! Finding things in the meetings: the transcripts in History (and the one
//! open in the editor), cut into passages and searchable by words and,
//! when the embedding model is there, by meaning.
//!
//! Word search ranks passages by BM25 over lightly stemmed words; meaning
//! search by the cosine of their embeddings (see [`crate::embed`]). The two
//! rankings are fused by reciprocal rank, so a passage that either one
//! puts near the top comes up, and one both like comes first. The best
//! passages are what [`crate::summarize::ask`] answers a question from.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::transcripts;

/// A meeting to search: a stored transcript or the one being edited.
#[derive(Debug, Clone)]
pub struct Document {
    /// Where it is stored; None for the transcript in the editor.
    pub path: Option<PathBuf>,
    pub title: String,
    /// `YYYY-MM-DD HH:MM`, or empty.
    pub date: String,
    /// The one-line summary from its header, or empty.
    pub summary: String,
    pub text: String,
}

impl Document {
    /// "Rollout plan (2026-12-03 10:00)"
    pub fn label(&self) -> String {
        let title = if self.title.is_empty() { "untitled" } else { &self.title };
        if self.date.is_empty() { title.to_owned() } else { format!("{title} ({})", self.date) }
    }
}

/// Every meeting stored in `dir`, newest first.
pub fn load_dir(dir: &Path) -> Vec<Document> {
    transcripts::list(dir)
        .into_iter()
        .filter_map(|saved| {
            let (meta, text) = transcripts::read(&saved.path).ok()?;
            let title = if meta.title.is_empty() {
                saved.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
            } else {
                meta.title
            };
            Some(Document { path: Some(saved.path), title, date: meta.date, summary: meta.summary, text })
        })
        .collect()
}

/// A passage of a document: a run of whole transcript lines.
#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    /// Index into the documents it was cut from.
    pub doc: usize,
    pub text: String,
}

/// Words per passage: enough for an exchange to make sense on its own,
/// few enough that a handful fit into the answer model's prompt.
const PASSAGE_WORDS: usize = 300;
/// Words carried over from the end of one passage into the next, so what
/// straddles a cut is whole in one of them.
const OVERLAP_WORDS: usize = 50;

/// Cut a text into passages at line ends, each about [`PASSAGE_WORDS`]
/// long; a single line longer than that (a model that does not break
/// lines) is cut between words.
pub fn passages(text: &str) -> Vec<String> {
    let mut pieces: Vec<String> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() <= PASSAGE_WORDS {
            pieces.push(line.to_owned());
        } else {
            pieces.extend(words.chunks(PASSAGE_WORDS - OVERLAP_WORDS).map(|c| c.join(" ")));
        }
    }
    let count = |s: &str| s.split_whitespace().count();
    let mut out = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut words = 0;
    for piece in pieces {
        let n = count(&piece);
        if words + n > PASSAGE_WORDS && !current.is_empty() {
            out.push(current.join("\n"));
            // Start the next one with the last lines, up to the overlap.
            let mut carried: Vec<String> = Vec::new();
            let mut carried_words = 0;
            for line in current.iter().rev() {
                let n = count(line);
                if carried_words + n > OVERLAP_WORDS {
                    break;
                }
                carried_words += n;
                carried.insert(0, line.clone());
            }
            current = carried;
            words = carried_words;
        }
        words += n;
        current.push(piece);
    }
    if !current.is_empty() {
        out.push(current.join("\n"));
    }
    out
}

/// Words too common to tell passages apart, English and German.
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "have",
    "he", "i", "if", "in", "is", "it", "me", "my", "no", "not", "of", "on", "or", "our", "she",
    "so", "that", "the", "their", "them", "there", "they", "this", "to", "was", "we", "were",
    "what", "when", "which", "who", "will", "with", "you", "your", "yes", "okay", "ok", "um", "uh",
    "just", "like", "about", "did", "does", "how", "would", "should", "could",
    "der", "die", "das", "und", "ist", "ich", "du", "er", "sie", "es", "wir", "ihr", "ein",
    "eine", "einen", "dem", "den", "des", "nicht", "mit", "von", "zu", "auf", "für", "im", "in",
    "an", "auch", "so", "dass", "da", "ja", "nein", "noch", "wie", "was", "wer", "wann", "hat",
    "haben", "sind", "war", "aber", "oder", "wenn", "mal", "also", "dann", "schon", "halt",
];

/// The searchable words of a text: lowercase, stopwords out, endings
/// trimmed so "meetings" finds "meeting" and "Lieferungen" "Lieferung".
pub fn terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .map(|w| stem(&w))
        .collect()
}

fn stem(word: &str) -> String {
    const ENDINGS: &[&str] = &["ungen", "ings", "ing", "ung", "en", "er", "es", "ed", "e", "s"];
    if word.chars().count() <= 4 || word.chars().any(|c| c.is_ascii_digit()) {
        return word.to_owned();
    }
    for ending in ENDINGS {
        if let Some(stem) = word.strip_suffix(ending)
            && stem.chars().count() >= 4
        {
            return stem.to_owned();
        }
    }
    word.to_owned()
}

/// Passages of a set of documents, indexed by their words.
pub struct Index {
    pub docs: Vec<Document>,
    pub passages: Vec<Passage>,
    /// Term counts per passage.
    counts: Vec<HashMap<String, u32>>,
    lengths: Vec<usize>,
    /// Passages each term appears in.
    df: HashMap<String, usize>,
}

impl Index {
    pub fn new(docs: Vec<Document>) -> Index {
        let mut passages = Vec::new();
        for (i, doc) in docs.iter().enumerate() {
            for text in self::passages(&doc.text) {
                passages.push(Passage { doc: i, text });
            }
        }
        let mut counts = Vec::with_capacity(passages.len());
        let mut lengths = Vec::with_capacity(passages.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        for passage in &passages {
            let mut c: HashMap<String, u32> = HashMap::new();
            // The title counts as part of every passage: "the rollout
            // meeting" should find the meeting called "Rollout plan".
            let doc = &docs[passage.doc];
            let words = terms(&format!("{} {}", doc.title, passage.text));
            lengths.push(words.len());
            for word in words {
                *c.entry(word).or_default() += 1;
            }
            for word in c.keys() {
                *df.entry(word.clone()).or_default() += 1;
            }
            counts.push(c);
        }
        Index { docs, passages, counts, lengths, df }
    }

    /// Passages ranked by BM25 for `query`, best first, those without any
    /// of its words left out.
    pub fn word_ranking(&self, query: &str) -> Vec<(usize, f32)> {
        const K1: f32 = 1.2;
        const B: f32 = 0.75;
        let mut query_terms = terms(query);
        query_terms.sort();
        query_terms.dedup();
        let n = self.passages.len() as f32;
        let average = self.lengths.iter().sum::<usize>() as f32 / n.max(1.0);
        let mut scores: Vec<(usize, f32)> = (0..self.passages.len())
            .map(|i| {
                let len = self.lengths[i] as f32;
                let score = query_terms
                    .iter()
                    .filter_map(|t| {
                        let tf = *self.counts[i].get(t)? as f32;
                        let df = *self.df.get(t)? as f32;
                        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                        Some(idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * len / average)))
                    })
                    .sum::<f32>();
                (i, score)
            })
            .filter(|(_, s)| *s > 0.0)
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores
    }

    /// The `k` best passages for `query`: the word ranking fused with
    /// `meaning` (passage indices ranked by embedding similarity, best
    /// first) when there is one.
    pub fn search(&self, query: &str, meaning: Option<&[usize]>, k: usize) -> Vec<usize> {
        let words: Vec<usize> = self.word_ranking(query).into_iter().map(|(i, _)| i).collect();
        let rankings: Vec<&[usize]> = match meaning {
            Some(meaning) => vec![&words, meaning],
            None => vec![&words],
        };
        fuse(&rankings, k)
    }
}

/// Reciprocal rank fusion: each ranking gives 1/(60 + rank) to an item.
pub fn fuse(rankings: &[&[usize]], k: usize) -> Vec<usize> {
    const C: f32 = 60.0;
    let mut scores: HashMap<usize, f32> = HashMap::new();
    for ranking in rankings {
        for (rank, &item) in ranking.iter().enumerate() {
            *scores.entry(item).or_default() += 1.0 / (C + rank as f32 + 1.0);
        }
    }
    let mut items: Vec<(usize, f32)> = scores.into_iter().collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    items.into_iter().take(k).map(|(i, _)| i).collect()
}

/// A meeting matching a history search, with a line that shows why.
#[derive(Debug, Clone)]
pub struct Found {
    pub doc: usize,
    /// The best matching line, or the summary when only the title matched.
    pub snippet: String,
}

/// History search: the documents with all of the query's words (in the
/// title, summary or transcript), most relevant first.
pub fn find(docs: &[Document], query: &str) -> Vec<Found> {
    let mut wanted = terms(query);
    wanted.sort();
    wanted.dedup();
    if wanted.is_empty() {
        return Vec::new();
    }
    let mut found: Vec<(Found, usize)> = Vec::new();
    for (i, doc) in docs.iter().enumerate() {
        let all = terms(&format!("{} {} {}", doc.title, doc.summary, doc.text));
        if !wanted.iter().all(|w| all.contains(w)) {
            continue;
        }
        let hits = all.iter().filter(|t| wanted.contains(t)).count();
        let best_line = doc
            .text
            .lines()
            .map(|line| (terms(line).iter().filter(|t| wanted.contains(t)).count(), line))
            .filter(|(n, _)| *n > 0)
            .max_by_key(|(n, _)| *n)
            .map(|(_, line)| line.trim().to_owned());
        let snippet = best_line.unwrap_or_else(|| doc.summary.clone());
        found.push((Found { doc: i, snippet }, hits));
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.1));
    found.into_iter().map(|(f, _)| f).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(title: &str, text: &str) -> Document {
        Document { path: None, title: title.into(), date: String::new(), summary: String::new(), text: text.into() }
    }

    #[test]
    fn passages_keep_lines_whole_and_overlap() {
        let line = |n: usize| format!("Me: {}", vec!["word"; n].join(" "));
        let text = (0..10).map(|_| line(99)).collect::<Vec<_>>().join("\n");
        let parts = passages(&text);
        assert!(parts.len() >= 4, "{}", parts.len());
        for part in &parts {
            assert!(part.split_whitespace().count() <= PASSAGE_WORDS + 1);
            assert!(part.lines().all(|l| l.starts_with("Me: ")), "lines stay whole");
        }
        // One line with no breaks at all is still cut.
        let long = vec!["word"; 1000].join(" ");
        assert!(passages(&long).len() >= 4);
        assert!(passages("").is_empty());
    }

    #[test]
    fn words_are_stemmed_alike() {
        assert_eq!(terms("Meetings"), terms("meeting"));
        assert_eq!(terms("Lieferungen"), terms("Lieferung"));
        assert_eq!(terms("the Q3 numbers"), ["q3", "number"]);
    }

    #[test]
    fn word_search_finds_the_passage_and_prefers_rare_words() {
        let docs = vec![
            doc("Standup", "Me: The deploy went fine.\nThem: Good, the deploy is done."),
            doc("Rollout plan", "Them: We go live with Acme in the second week of March."),
            doc("Budget", "Me: The budget for Acme is approved."),
        ];
        let index = Index::new(docs);
        let hits = index.search("When do we go live with Acme?", None, 3);
        assert_eq!(index.passages[hits[0]].doc, 1);
        let hits = index.search("rollout", None, 3);
        assert_eq!(index.passages[hits[0]].doc, 1, "found by its title");
        assert!(index.search("kangaroo", None, 3).is_empty());
    }

    #[test]
    fn fusion_rewards_agreement() {
        let words = [3, 1, 2];
        let meaning = [1, 4, 3];
        assert_eq!(fuse(&[&words, &meaning], 2), [1, 3]);
    }

    #[test]
    fn history_search_needs_every_word() {
        let docs = vec![
            doc("Rollout plan", "Them: We go live with Acme in March."),
            doc("Budget", "Me: Acme approved the budget."),
        ];
        let found = find(&docs, "acme march");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].doc, 0);
        assert_eq!(found[0].snippet, "Them: We go live with Acme in March.");
        assert_eq!(find(&docs, "acme").len(), 2);
        assert!(find(&docs, "the").is_empty(), "stopwords alone find nothing");
    }
}
