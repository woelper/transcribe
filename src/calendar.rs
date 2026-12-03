//! The user's calendar, read from a private iCalendar (ICS) link.
//!
//! Google Calendar ("Secret address in iCal format"), Outlook/Exchange
//! ("Publish calendar" → ICS) and Nextcloud all offer one. It is fetched
//! now and then and only read: what meeting is on right now, what it is
//! called and who is in it. The title and the attendees' names and
//! companies go into the transcription prompt, so Whisper spells them
//! right, and the title names the transcript.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDate, NaiveDateTime, TimeZone, Utc};
use rrule::{RRule, RRuleSet, Tz, Unvalidated};

/// One meeting: a single event, or one occurrence of a series.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub title: String,
    pub start: DateTime<Utc>,
    pub end: DateTime<Utc>,
    /// Organizer and attendees, without rooms and other resources.
    pub people: Vec<Person>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Person {
    /// Display name; empty when the calendar gives only an address.
    pub name: String,
    pub email: String,
}

/// A calendar as read from its ICS text: single events as they are,
/// series kept as rules and expanded on demand.
#[derive(Debug, Default)]
pub struct Calendar {
    items: Vec<Item>,
}

#[derive(Debug)]
struct Item {
    title: String,
    people: Vec<Person>,
    /// Length of each occurrence.
    length: chrono::Duration,
    when: When,
}

#[derive(Debug)]
enum When {
    Once(DateTime<Utc>),
    Series(Box<RRuleSet>),
}

/// How long before its start and after its end a meeting still counts as
/// "on": people join early and calls run over.
const SLACK_MINUTES: i64 = 10;

impl Calendar {
    /// Fetch and read the calendar behind a private ICS link (`https://` or
    /// `webcal://`).
    pub fn fetch(url: &str) -> Result<Calendar> {
        let url = url.trim();
        let url = match url.strip_prefix("webcal://") {
            Some(rest) => format!("https://{rest}"),
            None => url.to_owned(),
        };
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build()
            .into();
        // The link is a password to the calendar: never log it whole.
        let host = url.split('/').nth(2).unwrap_or("?").to_owned();
        let text = agent
            .get(&url)
            .call()
            .with_context(|| format!("could not fetch the calendar from {host}"))?
            .body_mut()
            .with_config()
            .limit(50 * 1024 * 1024)
            .read_to_string()
            .with_context(|| format!("could not read the calendar from {host}"))?;
        if !text.trim_start().starts_with("BEGIN:VCALENDAR") {
            bail!("{host} did not answer with a calendar (is it the private ICS link?)");
        }
        Ok(Calendar::parse(&text))
    }

    /// Read ICS text. Events that cannot be understood are skipped, not
    /// fatal: one odd entry must not cost the whole calendar.
    pub fn parse(ics: &str) -> Calendar {
        let mut items = Vec::new();
        // Occurrences moved or cancelled one by one, per series (UID): their
        // original start, which the series must then leave out.
        let mut moved: HashMap<String, Vec<DateTime<Tz>>> = HashMap::new();
        let mut series: Vec<(String, Item)> = Vec::new();
        for event in components(ics, "VEVENT") {
            let uid = event.value("UID").unwrap_or_default().to_owned();
            if let Some(id) = event.get("RECURRENCE-ID").and_then(|p| p.time()) {
                moved.entry(uid.clone()).or_default().push(id);
            }
            if event.value("STATUS").is_some_and(|s| s.eq_ignore_ascii_case("CANCELLED")) {
                continue;
            }
            match read_event(&event) {
                Ok(Some(item)) if matches!(item.when, When::Series(_)) => series.push((uid, item)),
                Ok(Some(item)) => items.push(item),
                Ok(None) => {}
                Err(e) => log::warn!("calendar: skipping an event: {e:#}"),
            }
        }
        for (uid, mut item) in series {
            if let (When::Series(set), Some(starts)) = (&mut item.when, moved.get(&uid)) {
                for start in starts {
                    **set = std::mem::replace(&mut **set, RRuleSet::new(*start)).exdate(*start);
                }
            }
            items.push(item);
        }
        Calendar { items }
    }

    /// The meetings between `from` and `to`, by start time.
    pub fn events_between(&self, from: DateTime<Utc>, to: DateTime<Utc>) -> Vec<Event> {
        let mut out = Vec::new();
        for item in &self.items {
            let event = |start: DateTime<Utc>| Event {
                title: item.title.clone(),
                start,
                end: start + item.length,
                people: item.people.clone(),
            };
            match &item.when {
                When::Once(start) => {
                    if *start < to && *start + item.length > from {
                        out.push(event(*start));
                    }
                }
                When::Series(set) => {
                    // Occurrences that started before `from` but still run.
                    let after = (from - item.length).with_timezone(&Tz::UTC);
                    let starts = (**set).clone().after(after).before(to.with_timezone(&Tz::UTC));
                    for start in starts.all(500).dates {
                        out.push(event(start.with_timezone(&Utc)));
                    }
                }
            }
        }
        out.sort_by_key(|e| e.start);
        out
    }

    /// The meeting on at `now`, give or take a few minutes either side.
    /// With several, the one whose start is closest — the meeting just
    /// joined rather than the one running over.
    pub fn event_at(&self, now: DateTime<Utc>) -> Option<Event> {
        let slack = chrono::Duration::minutes(SLACK_MINUTES);
        self.events_between(now - slack, now + slack)
            .into_iter()
            .filter(|e| e.start - slack <= now && now <= e.end + slack)
            .min_by_key(|e| (e.start - now).num_seconds().abs())
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

impl Event {
    /// A line for the transcription prompt and the summary:
    /// `Meeting "Rollout plan" with Jane Doe, John Smith (Acme).`
    pub fn context(&self) -> String {
        let names: Vec<String> = self.people.iter().filter_map(display_name).collect();
        let companies = companies(&self.people);
        let mut out = format!("Meeting \"{}\"", self.title);
        if !names.is_empty() {
            out.push_str(&format!(" with {}", names.join(", ")));
        }
        if !companies.is_empty() {
            out.push_str(&format!(" ({})", companies.join(", ")));
        }
        out.push('.');
        out
    }

    /// "10:00–10:30" in local time.
    pub fn time_range(&self) -> String {
        let local = |t: DateTime<Utc>| t.with_timezone(&chrono::Local).format("%H:%M").to_string();
        format!("{}–{}", local(self.start), local(self.end))
    }
}

/// How often a [`Feed`] fetches the calendar again.
const REFRESH: Duration = Duration::from_secs(15 * 60);

/// A calendar kept fresh on its own thread. Stops when dropped.
pub struct Feed {
    shared: Arc<Mutex<FeedState>>,
    stop: Arc<AtomicBool>,
    refresh: Arc<AtomicBool>,
}

#[derive(Default)]
struct FeedState {
    calendar: Option<Arc<Calendar>>,
    fetched: Option<chrono::DateTime<chrono::Local>>,
    error: Option<String>,
}

impl Feed {
    /// Fetch `url` now and every quarter of an hour.
    pub fn start(url: String) -> Feed {
        let shared = Arc::new(Mutex::new(FeedState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let refresh = Arc::new(AtomicBool::new(true));
        let (state, thread_stop, thread_refresh) = (shared.clone(), stop.clone(), refresh.clone());
        std::thread::spawn(move || {
            let mut next = Instant::now();
            while !thread_stop.load(Ordering::Relaxed) {
                if thread_refresh.swap(false, Ordering::Relaxed) || Instant::now() >= next {
                    let result = Calendar::fetch(&url);
                    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
                    match result {
                        Ok(calendar) => {
                            state.calendar = Some(Arc::new(calendar));
                            state.fetched = Some(chrono::Local::now());
                            state.error = None;
                        }
                        // Keep what was read last time: a flaky network
                        // should not make the meetings disappear.
                        Err(e) => {
                            log::warn!("calendar: {e:#}");
                            state.error = Some(format!("{e:#}"));
                        }
                    }
                    next = Instant::now() + REFRESH;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        });
        Feed { shared, stop, refresh }
    }

    /// Fetch again now.
    pub fn refresh(&self) {
        self.refresh.store(true, Ordering::Relaxed);
    }

    /// The calendar as last read, if it has been.
    pub fn calendar(&self) -> Option<Arc<Calendar>> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).calendar.clone()
    }

    /// The meeting on now, see [`Calendar::event_at`].
    pub fn event_now(&self) -> Option<Event> {
        self.calendar()?.event_at(Utc::now())
    }

    /// One line on how the calendar is doing: what is on today, or why
    /// it could not be read.
    pub fn status(&self) -> String {
        let state = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let (calendar, fetched) = match (&state.calendar, state.fetched, &state.error) {
            (None, _, None) => return "loading the calendar ...".into(),
            (None, _, Some(e)) => return format!("error: {e}"),
            (Some(c), Some(f), _) => (c.clone(), f),
            (Some(c), None, _) => (c.clone(), chrono::Local::now()),
        };
        let stale = state.error.as_ref().map(|e| format!(" (refreshing failed: {e})"));
        drop(state);
        let today = chrono::Local::now().date_naive();
        let midnight = |d: NaiveDate| {
            chrono::Local
                .from_local_datetime(&d.and_hms_opt(0, 0, 0).expect("midnight"))
                .earliest()
                .map(|t| t.with_timezone(&Utc))
        };
        let (Some(from), Some(to)) = (midnight(today), today.succ_opt().and_then(midnight)) else {
            return "calendar loaded".into();
        };
        let events = calendar.events_between(from, to);
        let now = Utc::now();
        let next = events.iter().find(|e| e.end > now);
        let mut line = format!(
            "{} meeting(s) today, read at {}",
            events.len(),
            fetched.format("%H:%M")
        );
        if let Some(next) = next {
            line.push_str(&format!(" — next: {} ({})", next.title, next.time_range()));
        }
        line.push_str(stale.as_deref().unwrap_or(""));
        line
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A person's name for the transcript: the calendar's display name, or
/// one made from an address like `jane.doe@…`. None for addresses that
/// don't spell a name (`info@…`, `j.d@…`).
fn display_name(person: &Person) -> Option<String> {
    let name = person.name.trim().trim_matches('"').trim();
    if !name.is_empty() && !name.contains('@') {
        // Outlook's "Doe, Jane" reads as two people in a list of names.
        return Some(match name.split_once(", ") {
            Some((last, first)) if !first.contains(',') => format!("{first} {last}"),
            _ => name.to_owned(),
        });
    }
    let local = person.email.split('@').next()?;
    let parts: Vec<&str> = local.split(['.', '_', '-']).filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 || parts.iter().any(|p| p.len() < 2 || p.chars().any(|c| !c.is_alphabetic())) {
        return None;
    }
    Some(parts.iter().map(|p| capitalize(p)).collect::<Vec<_>>().join(" "))
}

/// Mail providers anyone can have an address at: they say nothing about
/// whom a meeting is with.
const MAIL_PROVIDERS: &[&str] = &[
    "gmail", "googlemail", "outlook", "hotmail", "live", "msn", "icloud", "me", "mac", "yahoo",
    "aol", "gmx", "web", "t-online", "posteo", "mailbox", "proton", "protonmail", "pm", "freenet",
    "arcor", "vodafone", "online", "yandex", "mail", "zoho", "fastmail", "hey", "tutanota", "tuta",
    "ionos", "1und1", "kabelmail", "magenta",
];

/// Second-level domains under which companies register (`acme.co.uk`).
const SECOND_LEVEL: &[&str] = &["co", "com", "org", "net", "ac", "gov", "ltd", "plc", "or", "ne", "go"];

/// The companies behind the attendees' addresses, in order of first
/// appearance: `jane@acme.co.uk` → "Acme". Mail providers are skipped.
pub fn companies(people: &[Person]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for person in people {
        let Some(domain) = person.email.rsplit_once('@').map(|(_, d)| d.to_lowercase()) else {
            continue;
        };
        let labels: Vec<&str> = domain.split('.').filter(|l| !l.is_empty()).collect();
        let name = match labels.as_slice() {
            [.., name, second, _tld] if SECOND_LEVEL.contains(second) => *name,
            [.., name, _tld] => *name,
            _ => continue,
        };
        if MAIL_PROVIDERS.contains(&name) {
            continue;
        }
        let company = capitalize(name);
        if !out.contains(&company) {
            out.push(company);
        }
    }
    out
}

/// Terms for the vocabulary: the attendees' names and companies.
pub fn vocabulary(event: &Event) -> Vec<String> {
    let mut terms: Vec<String> = event.people.iter().filter_map(display_name).collect();
    terms.extend(companies(&event.people));
    terms.dedup();
    terms
}

fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// A content line: `NAME;PARAM=value;…:value`.
#[derive(Debug, Clone)]
struct Prop {
    name: String,
    params: Vec<(String, String)>,
    value: String,
}

impl Prop {
    fn param(&self, name: &str) -> Option<&str> {
        self.params.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// The value as a point in time: UTC (`…Z`), in a named zone (`TZID=`),
    /// or floating (local time). None for dates without a time.
    fn time(&self) -> Option<DateTime<Tz>> {
        if self.param("VALUE").is_some_and(|v| v.eq_ignore_ascii_case("DATE")) {
            return None;
        }
        parse_time(self.value.split(',').next()?, self.param("TZID"))
    }

    /// Every time in a comma-separated list (EXDATE, RDATE).
    fn times(&self) -> Vec<DateTime<Tz>> {
        self.value.split(',').filter_map(|v| parse_time(v, self.param("TZID"))).collect()
    }
}

fn parse_time(value: &str, tzid: Option<&str>) -> Option<DateTime<Tz>> {
    let value = value.trim();
    if let Some(utc) = value.strip_suffix('Z') {
        let naive = NaiveDateTime::parse_from_str(utc, "%Y%m%dT%H%M%S").ok()?;
        return Some(Utc.from_utc_datetime(&naive).with_timezone(&Tz::UTC));
    }
    let naive = NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S").ok()?;
    let zone = match tzid {
        Some(tzid) => zone(tzid),
        None => Tz::LOCAL,
    };
    // A time that a clock change skips or repeats: take the earlier one.
    zone.from_local_datetime(&naive).earliest()
}

/// A TZID as a zone: IANA names as they are, the Windows names that
/// Outlook and Exchange write translated, anything else local time.
fn zone(tzid: &str) -> Tz {
    let tzid = tzid.trim().trim_matches('"').trim_start_matches('/');
    if let Ok(tz) = tzid.parse::<chrono_tz::Tz>() {
        return Tz::Tz(tz);
    }
    let iana = WINDOWS_ZONES.iter().find(|(windows, _)| windows.eq_ignore_ascii_case(tzid));
    match iana.and_then(|(_, iana)| iana.parse::<chrono_tz::Tz>().ok()) {
        Some(tz) => Tz::Tz(tz),
        None => {
            log::warn!("calendar: unknown time zone {tzid:?}, reading it as local time");
            Tz::LOCAL
        }
    }
}

/// Windows time zone names (as Outlook writes them) → IANA, for the zones
/// meetings are commonly in (from CLDR's windowsZones).
const WINDOWS_ZONES: &[(&str, &str)] = &[
    ("W. Europe Standard Time", "Europe/Berlin"),
    ("Central Europe Standard Time", "Europe/Budapest"),
    ("Central European Standard Time", "Europe/Warsaw"),
    ("Romance Standard Time", "Europe/Paris"),
    ("GMT Standard Time", "Europe/London"),
    ("Greenwich Standard Time", "Atlantic/Reykjavik"),
    ("GTB Standard Time", "Europe/Bucharest"),
    ("FLE Standard Time", "Europe/Kiev"),
    ("E. Europe Standard Time", "Europe/Chisinau"),
    ("Turkey Standard Time", "Europe/Istanbul"),
    ("Russian Standard Time", "Europe/Moscow"),
    ("Israel Standard Time", "Asia/Jerusalem"),
    ("South Africa Standard Time", "Africa/Johannesburg"),
    ("Arabian Standard Time", "Asia/Dubai"),
    ("India Standard Time", "Asia/Kolkata"),
    ("China Standard Time", "Asia/Shanghai"),
    ("Singapore Standard Time", "Asia/Singapore"),
    ("Tokyo Standard Time", "Asia/Tokyo"),
    ("Korea Standard Time", "Asia/Seoul"),
    ("AUS Eastern Standard Time", "Australia/Sydney"),
    ("New Zealand Standard Time", "Pacific/Auckland"),
    ("Eastern Standard Time", "America/New_York"),
    ("Central Standard Time", "America/Chicago"),
    ("Mountain Standard Time", "America/Denver"),
    ("US Mountain Standard Time", "America/Phoenix"),
    ("Pacific Standard Time", "America/Los_Angeles"),
    ("Alaskan Standard Time", "America/Anchorage"),
    ("Hawaiian Standard Time", "Pacific/Honolulu"),
    ("Atlantic Standard Time", "America/Halifax"),
    ("E. South America Standard Time", "America/Sao_Paulo"),
    ("UTC", "UTC"),
    ("Coordinated Universal Time", "UTC"),
];

/// The properties of one component (VEVENT), nested components left out.
struct Component {
    props: Vec<Prop>,
}

impl Component {
    fn get(&self, name: &str) -> Option<&Prop> {
        self.props.iter().find(|p| p.name.eq_ignore_ascii_case(name))
    }

    fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Prop> + 'a {
        self.props.iter().filter(move |p| p.name.eq_ignore_ascii_case(name))
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.get(name).map(|p| p.value.as_str())
    }
}

/// Every `kind` component in the text, with its lines unfolded and parsed.
fn components(ics: &str, kind: &str) -> Vec<Component> {
    let mut out = Vec::new();
    let mut current: Option<Vec<Prop>> = None;
    // Nested components (VALARM inside VEVENT) are skipped.
    let mut depth = 0usize;
    for line in unfold(ics) {
        let Some(prop) = parse_line(&line) else { continue };
        let is = |name: &str| prop.name.eq_ignore_ascii_case(name);
        if is("BEGIN") {
            if current.is_some() {
                depth += 1;
            } else if prop.value.eq_ignore_ascii_case(kind) {
                current = Some(Vec::new());
            }
        } else if is("END") {
            if depth > 0 {
                depth -= 1;
            } else if prop.value.eq_ignore_ascii_case(kind)
                && let Some(props) = current.take()
            {
                out.push(Component { props });
            }
        } else if depth == 0
            && let Some(props) = current.as_mut()
        {
            props.push(prop);
        }
    }
    out
}

/// Undo line folding: a line starting with a space or tab continues the
/// one before it.
fn unfold(ics: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for raw in ics.lines() {
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        match raw.strip_prefix([' ', '\t']) {
            Some(rest) if !lines.is_empty() => lines.last_mut().expect("checked").push_str(rest),
            _ => lines.push(raw.to_owned()),
        }
    }
    lines
}

/// `NAME;P1=a;P2="b:c":value`, quotes respected.
fn parse_line(line: &str) -> Option<Prop> {
    let mut in_quotes = false;
    let mut colon = None;
    for (i, c) in line.char_indices() {
        match c {
            '"' => in_quotes = !in_quotes,
            ':' if !in_quotes => {
                colon = Some(i);
                break;
            }
            _ => {}
        }
    }
    let colon = colon?;
    let (head, value) = (&line[..colon], &line[colon + 1..]);
    let mut parts = split_unquoted(head, ';').into_iter();
    let name = parts.next()?.trim().to_owned();
    let params = parts
        .filter_map(|p| {
            let (k, v) = p.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().trim_matches('"').to_owned()))
        })
        .collect();
    Some(Prop { name, params, value: value.to_owned() })
}

fn split_unquoted(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0;
    for (i, c) in s.char_indices() {
        if c == '"' {
            in_quotes = !in_quotes;
        } else if c == sep && !in_quotes {
            out.push(&s[start..i]);
            start = i + 1;
        }
    }
    out.push(&s[start..]);
    out
}

/// TEXT values escape `,` `;` `\` and newlines.
fn unescape(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n' | 'N') => out.push(' '),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// An event as a single meeting or a series; None for all-day entries
/// (holidays, out-of-office), which are not calls.
fn read_event(event: &Component) -> Result<Option<Item>> {
    let Some(dtstart) = event.get("DTSTART") else { bail!("no DTSTART") };
    let Some(start) = dtstart.time() else { return Ok(None) };
    let length = match (event.get("DTEND").and_then(Prop::time), event.value("DURATION")) {
        (Some(end), _) => end.with_timezone(&Utc) - start.with_timezone(&Utc),
        (None, Some(duration)) => parse_duration(duration).context("bad DURATION")?,
        (None, None) => chrono::Duration::zero(),
    };
    let title = unescape(event.value("SUMMARY").unwrap_or("(no title)"));
    let mut people = Vec::new();
    for prop in event.all("ORGANIZER").chain(event.all("ATTENDEE")) {
        if prop.param("CUTYPE").is_some_and(|t| !t.eq_ignore_ascii_case("INDIVIDUAL")) {
            continue;
        }
        let email = prop
            .value
            .trim()
            .strip_prefix("mailto:")
            .or_else(|| prop.value.trim().strip_prefix("MAILTO:"))
            .unwrap_or(prop.value.trim())
            .to_lowercase();
        if people.iter().any(|p: &Person| p.email == email) {
            continue;
        }
        let name = prop.param("CN").map(unescape).unwrap_or_default();
        people.push(Person { name, email });
    }
    let when = match event.get("RRULE") {
        None => When::Once(start.with_timezone(&Utc)),
        Some(rule) => {
            let rule: RRule<Unvalidated> = rule.value.parse().context("bad RRULE")?;
            let mut set = rule.build(start).context("bad RRULE")?;
            for prop in event.all("EXDATE") {
                for time in prop.times() {
                    set = set.exdate(time);
                }
            }
            for prop in event.all("RDATE") {
                for time in prop.times() {
                    set = set.rdate(time);
                }
            }
            When::Series(Box::new(set))
        }
    };
    Ok(Some(Item { title, people, length, when }))
}

/// `PT1H30M`, `P1D`, `-PT15M`.
fn parse_duration(text: &str) -> Option<chrono::Duration> {
    let text = text.trim();
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let text = text.strip_prefix('P')?;
    let mut secs = 0i64;
    let mut number = String::new();
    for c in text.chars() {
        match c {
            '0'..='9' => number.push(c),
            'T' => {}
            unit => {
                let n: i64 = number.parse().ok()?;
                number.clear();
                secs += n * match unit {
                    'W' => 7 * 86400,
                    'D' => 86400,
                    'H' => 3600,
                    'M' => 60,
                    'S' => 1,
                    _ => return None,
                };
            }
        }
    }
    let duration = chrono::Duration::seconds(secs);
    Some(if negative { -duration } else { duration })
}

/// Midnight UTC of a date, for tests and callers that think in days.
pub fn day(year: i32, month: u32, day: u32) -> DateTime<Utc> {
    let date = NaiveDate::from_ymd_opt(year, month, day).expect("valid date");
    Utc.from_utc_datetime(&date.and_hms_opt(0, 0, 0).expect("midnight"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, mo, d, h, mi, 0).unwrap()
    }

    const SERIES: &str = "BEGIN:VCALENDAR\r
VERSION:2.0\r
BEGIN:VTIMEZONE\r
TZID:W. Europe Standard Time\r
BEGIN:STANDARD\r
DTSTART:16010101T030000\r
END:STANDARD\r
END:VTIMEZONE\r
BEGIN:VEVENT\r
UID:weekly-1\r
SUMMARY:Weekly sync\\, product\r
DTSTART;TZID=W. Europe Standard Time:20261102T100000\r
DTEND;TZID=W. Europe Standard Time:20261102T103000\r
RRULE:FREQ=WEEKLY;BYDAY=MO,TH;UNTIL=20261231T230000Z\r
EXDATE;TZID=W. Europe Standard Time:20261109T100000\r
ORGANIZER;CN=Johann Example:mailto:johann@slashworks.de\r
ATTENDEE;CN=\"Doe, Jane\";PARTSTAT=ACCEPTED:mailto:jane.doe@acme.co.uk\r
ATTENDEE;PARTSTAT=ACCEPTED:mailto:max.mustermann@gmail.com\r
ATTENDEE;CUTYPE=ROOM;CN=Room 4:mailto:room4@slashworks.de\r
BEGIN:VALARM\r
TRIGGER:-PT15M\r
DESCRIPTION:Reminder\r
END:VALARM\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:weekly-1\r
RECURRENCE-ID;TZID=W. Europe Standard Time:20261203T100000\r
SUMMARY:Weekly sync (moved)\r
DTSTART;TZID=W. Europe Standard Time:20261203T140000\r
DTEND;TZID=W. Europe Standard Time:20261203T150000\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:once-1\r
SUMMARY:Rollout plan with a very long title that is fol\r
 ded over two lines\r
DTSTART:20261203T160000Z\r
DURATION:PT45M\r
ATTENDEE;CN=Christian:mailto:christian@example.org\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:holiday\r
SUMMARY:Holiday\r
DTSTART;VALUE=DATE:20261203\r
DTEND;VALUE=DATE:20261204\r
END:VEVENT\r
BEGIN:VEVENT\r
UID:cancelled\r
SUMMARY:Cancelled thing\r
STATUS:CANCELLED\r
DTSTART:20261203T120000Z\r
DTEND:20261203T130000Z\r
END:VEVENT\r
END:VCALENDAR\r
";

    #[test]
    fn a_series_expands_in_its_own_time_zone() {
        let calendar = Calendar::parse(SERIES);
        let events = calendar.events_between(day(2026, 11, 2), day(2026, 11, 13));
        let titles: Vec<_> = events.iter().map(|e| (e.title.as_str(), e.start)).collect();
        // Mondays and Thursdays at 10:00 Berlin (09:00 UTC in winter), the
        // 9th left out.
        assert_eq!(
            titles,
            [
                ("Weekly sync, product", utc(2026, 11, 2, 9, 0)),
                ("Weekly sync, product", utc(2026, 11, 5, 9, 0)),
                ("Weekly sync, product", utc(2026, 11, 12, 9, 0)),
            ]
        );
        assert_eq!(events[0].end, utc(2026, 11, 2, 9, 30));
    }

    #[test]
    fn a_moved_occurrence_replaces_the_original() {
        let calendar = Calendar::parse(SERIES);
        let events = calendar.events_between(day(2026, 12, 3), day(2026, 12, 4));
        let titles: Vec<_> = events.iter().map(|e| (e.title.as_str(), e.start)).collect();
        assert_eq!(
            titles,
            [
                ("Weekly sync (moved)", utc(2026, 12, 3, 13, 0)),
                (
                    "Rollout plan with a very long title that is folded over two lines",
                    utc(2026, 12, 3, 16, 0)
                ),
            ],
            "no 10:00 occurrence, no all-day holiday, no cancelled event"
        );
        assert_eq!(events[1].end, utc(2026, 12, 3, 16, 45));
    }

    #[test]
    fn the_meeting_on_now_is_found_with_some_slack() {
        let calendar = Calendar::parse(SERIES);
        let at = |h, m| calendar.event_at(utc(2026, 11, 5, h, m)).map(|e| e.title);
        assert_eq!(at(8, 52).as_deref(), Some("Weekly sync, product"), "joined early");
        assert_eq!(at(9, 15).as_deref(), Some("Weekly sync, product"));
        assert_eq!(at(9, 38).as_deref(), Some("Weekly sync, product"), "running over");
        assert_eq!(at(9, 45), None);
        assert_eq!(at(8, 30), None);
    }

    #[test]
    fn attendees_become_names_and_companies() {
        let calendar = Calendar::parse(SERIES);
        let event = calendar.event_at(utc(2026, 11, 5, 9, 0)).unwrap();
        let emails: Vec<_> = event.people.iter().map(|p| p.email.as_str()).collect();
        assert_eq!(
            emails,
            ["johann@slashworks.de", "jane.doe@acme.co.uk", "max.mustermann@gmail.com"],
            "the room is not a person"
        );
        assert_eq!(
            vocabulary(&event),
            ["Johann Example", "Jane Doe", "Max Mustermann", "Slashworks", "Acme"]
        );
        assert_eq!(
            event.context(),
            "Meeting \"Weekly sync, product\" with Johann Example, Jane Doe, Max Mustermann \
             (Slashworks, Acme)."
        );
    }

    #[test]
    fn addresses_only_make_names_when_they_spell_one() {
        let person = |email: &str| Person { name: String::new(), email: email.into() };
        assert_eq!(display_name(&person("jane_doe@x.com")).as_deref(), Some("Jane Doe"));
        assert_eq!(display_name(&person("info@x.com")), None);
        assert_eq!(display_name(&person("j.d@x.com")), None);
        assert_eq!(display_name(&person("team2.ops@x.com")), None);
    }

    #[test]
    fn companies_skip_mail_providers_and_registry_suffixes() {
        let people: Vec<Person> = [
            "a@gmail.com",
            "b@mail.acme.co.uk",
            "c@acme.com",
            "d@web.de",
            "e@foo.com.au",
            "f@localhost",
        ]
        .iter()
        .map(|e| Person { name: String::new(), email: (*e).into() })
        .collect();
        assert_eq!(companies(&people), ["Acme", "Foo"]);
    }

    #[test]
    fn durations_parse() {
        assert_eq!(parse_duration("PT1H30M"), Some(chrono::Duration::minutes(90)));
        assert_eq!(parse_duration("P1D"), Some(chrono::Duration::days(1)));
        assert_eq!(parse_duration("-PT15M"), Some(chrono::Duration::minutes(-15)));
        assert_eq!(parse_duration("1H"), None);
    }

    #[test]
    fn junk_is_skipped_not_fatal() {
        let ics = "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:no start\nEND:VEVENT\n\
                   BEGIN:VEVENT\nSUMMARY:bad rule\nDTSTART:20261203T100000Z\nRRULE:FREQ=SOMETIMES\nEND:VEVENT\n\
                   BEGIN:VEVENT\nSUMMARY:fine\nDTSTART:20261203T100000Z\nDTEND:20261203T110000Z\nEND:VEVENT\n\
                   END:VCALENDAR\n";
        let events = Calendar::parse(ics).events_between(day(2026, 12, 3), day(2026, 12, 4));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].title, "fine");
    }
}
