//! Minimal logging to stderr. Stdout stays free for captions and reports.

use std::fmt::Arguments;
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static VERBOSE: AtomicBool = AtomicBool::new(false);
static START: OnceLock<Instant> = OnceLock::new();

pub fn init(verbose: bool) {
    VERBOSE.store(verbose, Ordering::Relaxed);
    START.get_or_init(Instant::now);
}

pub fn verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

/// Writes one line with the time since start.
pub fn line(label: &str, message: Arguments) {
    let elapsed = START.get_or_init(Instant::now).elapsed().as_secs_f64();
    let mut err = std::io::stderr().lock();
    // A closed stderr is not a reason to stop captioning.
    let _ = writeln!(err, "[{elapsed:9.3}] {label}{message}");
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log::line("", format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::log::line("warning: ", format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => {
        if $crate::log::verbose() {
            $crate::log::line("debug: ", format_args!($($arg)*))
        }
    };
}
