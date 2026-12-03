//! Watch for calls for a while: print which programs use the microphone
//! and when a call starts or ends.
//!
//!     cargo run --release --example watch-calls -- 60

use std::time::{Duration, Instant};

use anyhow::Result;
use transcribe::callwatch::{self, Watch};

fn main() -> Result<()> {
    transcribe::recorder::init();
    let secs: u64 = std::env::args().nth(1).map_or(Ok(30), |s| s.parse())?;
    let started = Instant::now();
    let mut watch = Watch::default();
    let mut last = Vec::new();
    while started.elapsed() < Duration::from_secs(secs) {
        let users = callwatch::mic_users()?;
        let names: Vec<String> = users.iter().map(|u| format!("{} ({})", u.app, u.binary)).collect();
        if names != last {
            println!("{:5.1}s  microphone used by: {names:?}", started.elapsed().as_secs_f64());
            last = names;
        }
        for event in watch.observe(started.elapsed(), &users) {
            println!("{:5.1}s  {event:?}", started.elapsed().as_secs_f64());
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    Ok(())
}
