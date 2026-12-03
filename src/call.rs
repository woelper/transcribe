//! Calls recorded as two tracks: the microphone ("me") and what the
//! computer plays ("them", the other side of a Zoom/Teams/Meet call).
//!
//! Each track is transcribed on its own, so the own lines are labelled
//! without any voice detection, and speaker detection (when on) only has
//! to tell the other side's voices apart. Without headphones the
//! microphone also picks up the speakers, so the other side's words turn
//! up a second time in the "me" track, a little later and quieter; those
//! lines are found by their text and dropped ([`drop_echoes`]).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;

use crate::{Line, Options, Progress, Transcript};

/// What the two sides are called in the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Labels {
    /// The microphone's side, e.g. "Me" or the user's name.
    pub me: String,
    /// The other side, when speaker detection is off or finds one voice.
    pub them: String,
}

impl Default for Labels {
    fn default() -> Self {
        Self { me: "Me".into(), them: "Them".into() }
    }
}

/// Peak below which a track is taken to be silence and not transcribed:
/// Whisper makes up phrases ("Thank you.") on silence, and a call where
/// nothing was played (or the microphone was muted throughout) is common.
const SILENCE: f32 = 1e-3;

/// Transcribe a call recorded as two 16 kHz mono tracks of the same
/// length and start (see [`crate::recorder::CallRecorder`]). The lines of
/// both are merged by time, the microphone's labelled `labels.me`, the
/// other side's `labels.them` — or, with speaker detection on and more
/// than one voice there, "Speaker 1", "Speaker 2", enrolled names.
pub fn transcribe_call<F>(
    me: Vec<f32>,
    them: Vec<f32>,
    opts: &Options,
    labels: &Labels,
    progress: F,
) -> Result<Transcript>
where
    F: Fn(Progress) + Send + Sync + 'static,
{
    let progress = Arc::new(progress);
    // Two passes, reported as one: the first fills 0–50 %, the second the rest.
    let pass = |first: bool, label: String| {
        let progress = progress.clone();
        move |p: Progress| {
            progress(match p {
                Progress::Transcribing { percent } if first => {
                    Progress::Transcribing { percent: percent / 2 }
                }
                Progress::Transcribing { percent } => {
                    Progress::Transcribing { percent: 50 + percent / 2 }
                }
                Progress::Transcribed { .. } if first => Progress::Transcribing { percent: 50 },
                Progress::Segment { text } => Progress::Segment { text: format!("{label}: {text}") },
                other => other,
            })
        }
    };

    // The microphone: one voice, known, so no speaker detection.
    let mine = if audible(&me) {
        let own = Options { diarize: None, ..opts.clone() };
        crate::transcribe_lines(me, &own, pass(true, labels.me.clone()))?.lines
    } else {
        Vec::new()
    };
    let (theirs, decoded) = if audible(&them) {
        let mut decoded = crate::transcribe_lines(them, opts, pass(false, labels.them.clone()))?;
        let lines = std::mem::take(&mut decoded.lines);
        (lines, Some(decoded))
    } else {
        progress(Progress::Transcribing { percent: 100 });
        (Vec::new(), None)
    };

    let (mine, echoes) = drop_echoes(mine, &theirs);
    if echoes != Echoes::default() {
        log::info!(
            "microphone track: dropped {} line(s) and trimmed {} as echo of the other side",
            echoes.dropped,
            echoes.trimmed
        );
    }
    let lines = merge(mine, theirs, labels);
    let text = crate::format_lines(&lines, opts.timestamps);

    let mut transcript = match decoded {
        Some(d) => crate::finish_transcript(
            text,
            opts,
            d.diarization,
            d.speakers_seen,
            d.speaker_numbers,
            d.incomplete,
        )?,
        None => crate::finish_transcript(
            text,
            opts,
            None,
            Default::default(),
            Default::default(),
            0,
        )?,
    };
    // One voice on the other side is labelled `labels.them`, not "Speaker 1":
    // keep the voice under that label so renaming it can enroll it.
    if let [voice] = transcript.speaker_voices.as_mut_slice()
        && voice.label.starts_with("Speaker ")
    {
        voice.label = labels.them.clone();
    }
    if opts.diarize.is_some() {
        let mut seen: Vec<&str> = lines.iter().filter_map(|l| l.speaker.as_deref()).collect();
        seen.sort_unstable();
        seen.dedup();
        transcript.speakers = Some(seen.len());
    }
    Ok(transcript)
}

fn audible(samples: &[f32]) -> bool {
    samples.iter().any(|s| s.abs() >= SILENCE)
}

/// Label both sides and interleave them by start time. The other side's
/// speaker labels stay when there are several of them (speaker detection
/// told them apart); a single voice, or none detected, becomes `them`.
fn merge(mine: Vec<Line>, theirs: Vec<Line>, labels: &Labels) -> Vec<Line> {
    let mut voices: Vec<&str> = theirs.iter().filter_map(|l| l.speaker.as_deref()).collect();
    voices.sort_unstable();
    voices.dedup();
    let several = voices.len() > 1;
    let numbered = |s: &str| s.starts_with("Speaker ");
    let one_named = !several && voices.first().is_some_and(|v| !numbered(v));

    let mut lines: Vec<Line> = theirs
        .into_iter()
        .map(|mut line| {
            if !(several || one_named) {
                line.speaker = Some(labels.them.clone());
            }
            line
        })
        .chain(mine.into_iter().map(|mut line| {
            line.speaker = Some(labels.me.clone());
            line
        }))
        .collect();
    // Stable: at the same start the other side comes first.
    lines.sort_by_key(|line| line.start);
    lines
}

/// How far around a microphone line the other side's lines are searched
/// for the words it may echo, in centiseconds: the echo comes out of the
/// speakers a little after the other side said it, and segment times are
/// only roughly aligned between two separately decoded tracks.
const ECHO_WINDOW: i64 = 300;

/// What [`drop_echoes`] took out of the microphone track.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Echoes {
    /// Lines dropped whole.
    pub dropped: usize,
    /// Lines that kept the user's words but lost an echoed start or end.
    pub trimmed: usize,
}

/// A run of words at the edge of a microphone line that the other side
/// said word for word is cut off when it is at least this long — a
/// model decoding the echo and the user's reply as one line is common,
/// since the reply often follows the other side with hardly a pause.
const ECHO_RUN: usize = 3;

/// Without other evidence that the microphone echoes, an edge run has to
/// be this long to be cut.
const ECHO_RUN_ALONE: usize = 5;

/// Drop the microphone lines that are the other side heard through the
/// speakers rather than the user speaking. Judged by the words: a line
/// most of whose words the other side said around the same time is
/// echo. The longer the line, the less overlap that takes, because
/// chance agreement of many words is unlikely; short lines ("yes",
/// "okay, thanks") are dropped only when every word matches and the
/// microphone was seen to echo elsewhere in the call — otherwise both
/// sides saying "okay" would lose the user's "okay". A line that starts
/// or ends with the other side's words and has the user's own in
/// between loses just the echoed words.
pub(crate) fn drop_echoes(mine: Vec<Line>, theirs: &[Line]) -> (Vec<Line>, Echoes) {
    #[derive(PartialEq)]
    enum Verdict {
        Keep,
        Echo,
        /// Every word matches, but the line is too short to be sure.
        Maybe,
        /// This many words at the start and at the end are echo.
        Edges(usize, usize),
    }
    let theirs: Vec<(i64, i64, Vec<String>)> =
        theirs.iter().map(|l| (l.start, l.end, words(&l.text))).collect();
    let verdicts: Vec<Verdict> = mine
        .iter()
        .map(|line| {
            let own = words(&line.text);
            if own.is_empty() {
                return Verdict::Keep;
            }
            // What the other side said around this line, in order.
            let near: Vec<&str> = theirs
                .iter()
                .filter(|(start, end, _)| {
                    *start <= line.end + ECHO_WINDOW && *end >= line.start - ECHO_WINDOW
                })
                .flat_map(|(_, _, words)| words.iter().map(String::as_str))
                .collect();
            // Edge runs first: a line that is part echo and part the
            // user is trimmed rather than judged as a whole.
            let said = |run: &[String]| {
                near.windows(run.len()).any(|w| w.iter().zip(run).all(|(a, b)| *a == b))
            };
            let longest = |from_end: bool| {
                (ECHO_RUN..own.len())
                    .rev()
                    .find(|&k| {
                        let run = if from_end { &own[own.len() - k..] } else { &own[..k] };
                        said(run)
                    })
                    .unwrap_or(0)
            };
            let lead = longest(false);
            let trail = longest(true).min(own.len() - lead);
            let share = |words: &[String]| {
                let mut heard: HashMap<&str, usize> = HashMap::new();
                for word in &near {
                    *heard.entry(word).or_default() += 1;
                }
                let mut matched = 0;
                for word in words {
                    if let Some(n) = heard.get_mut(word.as_str())
                        && *n > 0
                    {
                        *n -= 1;
                        matched += 1;
                    }
                }
                matched as f32 / words.len().max(1) as f32
            };
            let middle = &own[lead..own.len() - trail];
            if lead + trail > 0 && middle.len() >= ECHO_RUN && share(middle) < 0.5 {
                return Verdict::Edges(lead, trail);
            }
            match (own.len(), share(&own)) {
                (8.., s) if s >= 0.6 => Verdict::Echo,
                (6..=7, s) if s >= 0.75 => Verdict::Echo,
                (1..=5, s) if s >= 1.0 => Verdict::Maybe,
                _ => Verdict::Keep,
            }
        })
        .collect();
    let leaks = verdicts.iter().any(|v| match v {
        Verdict::Echo => true,
        Verdict::Edges(lead, trail) => lead.max(trail) >= &ECHO_RUN_ALONE,
        _ => false,
    });
    let mut echoes = Echoes::default();
    let before = mine.len();
    let kept: Vec<Line> = mine
        .into_iter()
        .zip(verdicts)
        .filter_map(|(mut line, verdict)| match verdict {
            Verdict::Echo => None,
            Verdict::Maybe if leaks => None,
            Verdict::Edges(lead, trail) => {
                let cut = |k: usize| if leaks || k >= ECHO_RUN_ALONE { k } else { 0 };
                let (lead, trail) = (cut(lead), cut(trail));
                if lead + trail > 0 {
                    // The model gave times for the whole line only; move its
                    // ends by the share of the text cut off at each.
                    let (text, from, to) = trim_words(&line.text, lead, trail);
                    let len = line.text.len().max(1) as f64;
                    let span = (line.end - line.start) as f64;
                    line.start += (span * from as f64 / len) as i64;
                    line.end -= (span * (len - to as f64) / len) as i64;
                    line.text = text;
                    echoes.trimmed += 1;
                }
                Some(line)
            }
            _ => Some(line),
        })
        .collect();
    echoes.dropped = before - kept.len();
    (kept, echoes)
}

/// The words of a line for comparing what two tracks heard: lowercase,
/// without punctuation.
fn words(text: &str) -> Vec<String> {
    word_spans(text).into_iter().map(|(_, _, w)| w).collect()
}

/// [`words`] with where each sits in `text` (byte range).
fn word_spans(text: &str) -> Vec<(usize, usize, String)> {
    let mut spans = Vec::new();
    let mut start = None;
    let is_word = |c: char| c.is_alphanumeric() || c == '\'';
    for (i, c) in text.char_indices().chain([(text.len(), ' ')]) {
        match (start, is_word(c)) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                let word = text[s..i].trim_matches('\'').to_lowercase();
                if !word.is_empty() {
                    spans.push((s, i, word));
                }
                start = None;
            }
            _ => {}
        }
    }
    spans
}

/// `text` without its first `lead` and last `trail` words, and the byte
/// range of `text` that is left. The rest keeps its punctuation; a
/// sentence that now starts mid-way gets a capital.
fn trim_words(text: &str, lead: usize, trail: usize) -> (String, usize, usize) {
    let spans = word_spans(text);
    if lead + trail >= spans.len() {
        return (String::new(), 0, 0);
    }
    let from = spans[lead].0;
    let last = &spans[spans.len() - 1 - trail];
    // Keep the punctuation right after the last word kept ("me." not "me").
    let to = text[last.1..]
        .find(|c: char| c.is_whitespace() || c.is_alphanumeric())
        .map_or(text.len(), |i| last.1 + i);
    let rest = text[from..to].trim();
    let mut chars = rest.chars();
    let rest = match chars.next() {
        Some(first) if lead > 0 => first.to_uppercase().chain(chars).collect(),
        _ => rest.to_owned(),
    };
    (rest, from, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(start: f64, end: f64, text: &str) -> Line {
        Line {
            start: (start * 100.0) as i64,
            end: (end * 100.0) as i64,
            speaker: None,
            text: text.into(),
        }
    }

    fn texts(lines: &[Line]) -> Vec<&str> {
        lines.iter().map(|l| l.text.as_str()).collect()
    }

    #[test]
    fn words_ignore_case_and_punctuation() {
        assert_eq!(words("Okay, so — the Q3 numbers?"), ["okay", "so", "the", "q3", "numbers"]);
        assert_eq!(words("Grüße, Müller!"), ["grüße", "müller"]);
        assert!(words(" … ").is_empty());
    }

    #[test]
    fn a_long_line_the_other_side_just_said_is_echo() {
        let theirs = [line(10.0, 15.0, "We should move the launch to the second week of March.")];
        let mine = vec![
            // Picked up from the speakers, half a second late, one word misheard.
            line(10.5, 15.4, "we should move the lunch to the second week of march"),
            line(16.0, 18.0, "Sounds good to me, I'll tell the team."),
        ];
        let (kept, echoes) = drop_echoes(mine, &theirs);
        assert_eq!(texts(&kept), ["Sounds good to me, I'll tell the team."]);
        assert_eq!(echoes, Echoes { dropped: 1, trimmed: 0 });
    }

    #[test]
    fn the_same_words_much_later_are_not_echo() {
        let theirs = [line(10.0, 15.0, "We should move the launch to the second week of March.")];
        // The user repeating it a minute later is the user speaking.
        let mine = vec![line(70.0, 75.0, "We should move the launch to the second week of March.")];
        let (kept, echoes) = drop_echoes(mine, &theirs);
        assert_eq!(kept.len(), 1);
        assert_eq!(echoes, Echoes::default());
    }

    #[test]
    fn a_reply_that_shares_some_words_is_kept() {
        let theirs = [line(10.0, 15.0, "Can you send me the numbers for the second quarter?")];
        let mine = vec![line(15.5, 18.0, "Yes, I can send you the numbers tomorrow morning.")];
        let (kept, _) = drop_echoes(mine, &theirs);
        assert_eq!(kept.len(), 1);
    }

    #[test]
    fn short_lines_go_only_when_the_microphone_is_known_to_echo() {
        let theirs = [
            line(5.0, 6.0, "Okay."),
            line(10.0, 15.0, "We should move the launch to the second week of March."),
            line(20.0, 21.0, "Right, thanks."),
        ];
        // With headphones: no echo anywhere, so both sides saying "okay" is
        // just both sides saying it.
        let headphones = vec![line(5.2, 5.8, "Okay.")];
        let (kept, _) = drop_echoes(headphones, &theirs);
        assert_eq!(texts(&kept), ["Okay."]);

        // Through the speakers: the long line proves the leak, so the short
        // ones that match word for word go too; the user's own words stay.
        let speakers = vec![
            line(5.2, 5.8, "Okay."),
            line(10.4, 15.3, "we should move the launch to the second week of march"),
            line(17.0, 18.0, "Fine by me."),
            line(20.3, 21.2, "right thanks"),
        ];
        let (kept, echoes) = drop_echoes(speakers, &theirs);
        assert_eq!(texts(&kept), ["Fine by me."]);
        assert_eq!(echoes.dropped, 3);
    }

    #[test]
    fn an_echo_run_into_the_users_reply_is_cut_off() {
        let theirs = [line(2.3, 12.8, "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.")];
        let mine = vec![line(
            10.3,
            16.3,
            "Ask what you can do for your country. This is the dummy output module.",
        )];
        let (kept, echoes) = drop_echoes(mine, &theirs);
        assert_eq!(texts(&kept), ["This is the dummy output module."]);
        assert_eq!(echoes, Echoes { dropped: 0, trimmed: 1 });
        // About half the line was echo, so it starts about half-way.
        assert!((1250..1400).contains(&kept[0].start), "{}", kept[0].start);
        assert_eq!(kept[0].end, 1630);

        // And at the end of a line, keeping the user's punctuation.
        let mine = vec![line(1.0, 4.0, "Right, I agree. And so, my fellow Americans")];
        let (kept, _) = drop_echoes(mine, &theirs);
        assert_eq!(texts(&kept), ["Right, I agree."]);
    }

    #[test]
    fn a_short_shared_phrase_alone_is_not_cut() {
        // "for your country" is three words the other side said, but with no
        // other sign of echo that is not enough to touch the user's line.
        let theirs = [line(2.0, 6.0, "Ask what you can do for your country.")];
        let mine = vec![line(6.5, 9.0, "For your country, sure, but what about the budget?")];
        let (kept, echoes) = drop_echoes(mine, &theirs);
        assert_eq!(texts(&kept), ["For your country, sure, but what about the budget?"]);
        assert_eq!(echoes, Echoes::default());
    }

    #[test]
    fn trimming_keeps_the_rest_of_the_line_intact() {
        let text = |t: (String, usize, usize)| t.0;
        assert_eq!(text(trim_words("ask what you can do. This is me!", 5, 0)), "This is me!");
        assert_eq!(text(trim_words("Fine — thanks. ask not what", 0, 3)), "Fine — thanks.");
        assert_eq!(text(trim_words("all of it", 2, 1)), "");
        assert_eq!(text(trim_words("it's über-cool", 0, 0)), "it's über-cool");
    }

    #[test]
    fn both_sides_are_labelled_and_interleaved() {
        let labels = Labels::default();
        let mine = vec![line(3.0, 4.0, "Hi, can you hear me?"), line(9.0, 10.0, "Great.")];
        let theirs = vec![Line { speaker: Some("Speaker 1".into()), ..line(5.0, 8.0, "Yes, loud and clear.") }];
        let lines = merge(mine, theirs, &labels);
        let out = crate::format_lines(&lines, false);
        assert_eq!(out, "Me: Hi, can you hear me?\nThem: Yes, loud and clear.\nMe: Great.\n");
    }

    #[test]
    fn several_voices_on_the_other_side_keep_their_labels() {
        let labels = Labels { me: "Johann".into(), them: "Them".into() };
        let theirs = vec![
            Line { speaker: Some("Speaker 1".into()), ..line(1.0, 2.0, "Hello.") },
            Line { speaker: Some("Speaker 2".into()), ..line(3.0, 4.0, "Hi there.") },
        ];
        let lines = merge(vec![line(5.0, 6.0, "Morning.")], theirs, &labels);
        let speakers: Vec<_> = lines.iter().map(|l| l.speaker.as_deref().unwrap()).collect();
        assert_eq!(speakers, ["Speaker 1", "Speaker 2", "Johann"]);
    }

    #[test]
    fn one_enrolled_voice_on_the_other_side_keeps_its_name() {
        let theirs = vec![Line { speaker: Some("Christian".into()), ..line(1.0, 2.0, "Hallo.") }];
        let lines = merge(Vec::new(), theirs, &Labels::default());
        assert_eq!(lines[0].speaker.as_deref(), Some("Christian"));
    }
}
