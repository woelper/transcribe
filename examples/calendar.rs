//! Read a calendar from its private ICS link (or a .ics file) and show
//! today's meetings, the one on now, and what a call recorded in it would
//! get as context.
//!
//!     cargo run --release --example calendar -- 'https://…/basic.ics'

use anyhow::Result;
use chrono::{Duration, Local, Utc};
use transcribe::calendar::{self, Calendar};

fn main() -> Result<()> {
    let source = std::env::args().nth(1).expect("usage: calendar <ICS link or file>");
    let calendar = if source.contains("://") {
        Calendar::fetch(&source)?
    } else {
        Calendar::parse(&std::fs::read_to_string(&source)?)
    };
    let now = Utc::now();
    let today = Local::now().date_naive().and_hms_opt(0, 0, 0).unwrap();
    let from = today.and_local_timezone(Local).earliest().unwrap().with_timezone(&Utc);
    for event in calendar.events_between(from, from + Duration::days(1)) {
        println!("{}  {}  ({} people)", event.time_range(), event.title, event.people.len());
    }
    match calendar.event_at(now) {
        Some(event) => {
            println!("\non now: {}", event.title);
            println!("context: {}", event.context());
            println!("vocabulary: {}", calendar::vocabulary(&event).join(", "));
        }
        None => println!("\nno meeting on now"),
    }
    Ok(())
}
