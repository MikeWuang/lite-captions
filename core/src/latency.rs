//! The delay meter.
//!
//! Three delays are measured, all from the moment the sound was captured:
//!
//! * **First word**: from the start of speech after a pause to the first text
//!   of that utterance. This is what a viewer feels when the streamer starts
//!   talking, and what the 1-second target is about.
//! * **Word lag**: from the audio of a word to the arrival of that word.
//!   This is how far the captions run behind while someone keeps talking.
//! * **Paint**: from sending a caption to the overlay reporting it drawn.
//!
//! Start of speech is found by loudness, which is simple and good enough to
//! time against. It is not used to decide what gets transcribed.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::audio::{AudioFrame, level_db};

/// A set of measurements in milliseconds.
#[derive(Debug, Clone, Default)]
pub struct Samples {
    values: Vec<u32>,
}

/// Summary of a set of measurements.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq)]
pub struct Quantiles {
    pub count: usize,
    pub p50: u32,
    pub p95: u32,
    pub max: u32,
}

/// Measurements kept per set. Older ones are dropped, so a long stream
/// reports its recent delay and memory stays flat.
const MAX_SAMPLES: usize = 4_000;

impl Samples {
    pub fn add(&mut self, value: Duration) {
        if self.values.len() >= MAX_SAMPLES {
            self.values.drain(..MAX_SAMPLES / 2);
        }
        self.values
            .push(value.as_millis().min(u32::MAX as u128) as u32);
    }

    pub fn quantiles(&self) -> Quantiles {
        if self.values.is_empty() {
            return Quantiles::default();
        }
        let mut sorted = self.values.clone();
        sorted.sort_unstable();
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        Quantiles {
            count: sorted.len(),
            p50: at(0.50),
            p95: at(0.95),
            max: *sorted.last().unwrap(),
        }
    }
}

/// Finds the moments someone starts to speak, from loudness alone.
#[derive(Debug)]
pub struct OnsetDetector {
    /// Slowly tracked level of the room when nobody speaks, in dB.
    noise_db: f32,
    in_speech: bool,
    /// Loud frames in a row while not in speech.
    loud_run: u32,
    /// Quiet time in a row while in speech, in ms.
    quiet_ms: u32,
    /// Start of the loud run that may become an onset.
    candidate: Option<Instant>,
    /// The most recent onsets, oldest first.
    onsets: VecDeque<Instant>,
    /// Loudness of the newest frame, for the status page.
    pub level_db: f32,
}

/// Speech must be this much louder than the room.
const ONSET_MARGIN_DB: f32 = 12.0;
/// Nothing quieter than this counts as speech. Room noise in a recording
/// is often around -45 dB, and a voice at a usable microphone level is well
/// above -35 dB.
const ONSET_FLOOR_DB: f32 = -40.0;
/// Loud frames in a row that make an onset (3 frames are 60 ms).
const ONSET_FRAMES: u32 = 3;
/// Quiet time that ends a stretch of speech.
const RELEASE_MS: u32 = 300;

impl Default for OnsetDetector {
    fn default() -> Self {
        Self {
            noise_db: -60.0,
            in_speech: false,
            loud_run: 0,
            quiet_ms: 0,
            candidate: None,
            onsets: VecDeque::new(),
            level_db: -100.0,
        }
    }
}

impl OnsetDetector {
    pub fn push(&mut self, frame: &AudioFrame) {
        let db = level_db(&frame.samples);
        self.level_db = db;
        let frame_ms = (frame.samples.len() as u64 * 1000 / 16_000) as u32;
        let threshold = (self.noise_db + ONSET_MARGIN_DB).max(ONSET_FLOOR_DB);
        let loud = db > threshold;

        // Follow the room: drop quickly to a quieter level, rise slowly. The
        // slow rise also runs during speech, so a steady noise such as a fan
        // stops counting as speech after a few seconds.
        if db < self.noise_db {
            self.noise_db = (self.noise_db + db) / 2.0;
        } else {
            self.noise_db += 0.02;
        }
        self.noise_db = self.noise_db.clamp(-90.0, -35.0);

        if self.in_speech {
            if loud {
                self.quiet_ms = 0;
            } else {
                self.quiet_ms += frame_ms;
                if self.quiet_ms >= RELEASE_MS {
                    self.in_speech = false;
                    self.loud_run = 0;
                }
            }
        } else if loud {
            if self.loud_run == 0 {
                // The frame's time stamp is its end; speech began at its start.
                self.candidate = frame
                    .captured
                    .checked_sub(Duration::from_millis(frame_ms as u64));
            }
            self.loud_run += 1;
            if self.loud_run >= ONSET_FRAMES {
                self.in_speech = true;
                self.quiet_ms = 0;
                if let Some(onset) = self.candidate.take() {
                    self.onsets.push_back(onset);
                    if self.onsets.len() > 64 {
                        self.onsets.pop_front();
                    }
                }
            }
        } else {
            self.loud_run = 0;
        }
    }

    /// The latest onset in the window `[earliest, latest]`.
    pub fn onset_between(&self, earliest: Instant, latest: Instant) -> Option<Instant> {
        self.onsets
            .iter()
            .rev()
            .find(|onset| **onset >= earliest && **onset <= latest)
            .copied()
    }
}

/// All delay measurements of one run.
#[derive(Debug, Default)]
pub struct LatencyMeter {
    pub first_word: Samples,
    pub word_lag: Samples,
    pub final_lag: Samples,
    pub paint: Samples,
    /// The onset used for the last first-word measurement. An onset is used
    /// once, so an utterance cut in two by the length limit is not counted
    /// twice.
    last_onset_used: Option<Instant>,
    /// When recent caption events were sent, for the paint measurement.
    sent: VecDeque<(u64, u32, Instant)>,
}

/// How long before the first word's audio its onset may lie.
const ONSET_WINDOW: Duration = Duration::from_millis(2_500);
/// Token times are rounded to model frames, so allow the onset to appear
/// slightly after the first token's time.
const ONSET_SLACK: Duration = Duration::from_millis(150);

impl LatencyMeter {
    /// Records the first text of an utterance. `first_audio` is when the
    /// audio of its first token was captured, `arrived` when the text
    /// reached the core. Returns the delay if the utterance began after a
    /// pause, which is the only case where it can be measured.
    pub fn first_text(
        &mut self,
        onsets: &OnsetDetector,
        first_audio: Instant,
        arrived: Instant,
    ) -> Option<Duration> {
        let earliest = first_audio.checked_sub(ONSET_WINDOW).unwrap_or(first_audio);
        let onset = onsets.onset_between(earliest, first_audio + ONSET_SLACK)?;
        if self.last_onset_used.is_some_and(|used| onset <= used) {
            return None;
        }
        self.last_onset_used = Some(onset);
        let delay = arrived.saturating_duration_since(onset);
        self.first_word.add(delay);
        Some(delay)
    }

    /// Records one new word (token): when its audio was captured and when it
    /// arrived.
    pub fn word(&mut self, audio: Instant, arrived: Instant) {
        self.word_lag.add(arrived.saturating_duration_since(audio));
    }

    /// Records the closing of an utterance: capture time of its last token
    /// and arrival of the final text.
    pub fn final_text(&mut self, last_audio: Instant, arrived: Instant) {
        self.final_lag
            .add(arrived.saturating_duration_since(last_audio));
    }

    /// Notes that a caption event was sent to overlays.
    pub fn sent(&mut self, utt: u64, rev: u32, at: Instant) {
        self.sent.push_back((utt, rev, at));
        if self.sent.len() > 256 {
            self.sent.pop_front();
        }
    }

    /// An overlay reports that it has drawn a caption event.
    pub fn painted(&mut self, utt: u64, rev: u32, at: Instant) {
        if let Some((_, _, sent)) = self
            .sent
            .iter()
            .rev()
            .find(|(u, r, _)| *u == utt && *r == rev)
        {
            self.paint.add(at.saturating_duration_since(*sent));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(amplitude: i16, captured: Instant) -> AudioFrame {
        AudioFrame {
            samples: vec![amplitude; 320],
            captured,
        }
    }

    /// Feeds frames of the given loudness, 20 ms apart, starting at `t0`.
    fn feed(d: &mut OnsetDetector, t0: Instant, first: u64, count: u64, amplitude: i16) {
        for i in first..first + count {
            d.push(&frame(amplitude, t0 + Duration::from_millis(20 * (i + 1))));
        }
    }

    #[test]
    fn quantiles_of_known_values() {
        let mut s = Samples::default();
        for ms in 1..=100 {
            s.add(Duration::from_millis(ms));
        }
        let q = s.quantiles();
        assert_eq!(q.count, 100);
        assert_eq!(q.p50, 51);
        assert_eq!(q.p95, 95);
        assert_eq!(q.max, 100);
        assert_eq!(Samples::default().quantiles(), Quantiles::default());
    }

    #[test]
    fn samples_stay_bounded() {
        let mut s = Samples::default();
        for ms in 0..3 * MAX_SAMPLES as u64 {
            s.add(Duration::from_millis(ms));
        }
        assert!(s.quantiles().count <= MAX_SAMPLES);
    }

    #[test]
    fn speech_after_silence_is_an_onset_at_its_first_frame() {
        let t0 = Instant::now();
        let mut d = OnsetDetector::default();
        feed(&mut d, t0, 0, 25, 0); // 500 ms of silence
        feed(&mut d, t0, 25, 30, 3_000); // speech from 500 ms
        let onset = d
            .onset_between(t0, t0 + Duration::from_secs(5))
            .expect("an onset");
        assert_eq!(onset.duration_since(t0), Duration::from_millis(500));
    }

    #[test]
    fn a_click_is_not_speech() {
        let t0 = Instant::now();
        let mut d = OnsetDetector::default();
        feed(&mut d, t0, 0, 25, 0);
        feed(&mut d, t0, 25, 1, 8_000); // one loud frame
        feed(&mut d, t0, 26, 25, 0);
        assert!(d.onset_between(t0, t0 + Duration::from_secs(5)).is_none());
    }

    #[test]
    fn a_short_pause_inside_speech_is_not_a_new_onset() {
        let t0 = Instant::now();
        let mut d = OnsetDetector::default();
        feed(&mut d, t0, 0, 10, 0);
        feed(&mut d, t0, 10, 20, 3_000);
        feed(&mut d, t0, 30, 5, 0); // 100 ms gap
        feed(&mut d, t0, 35, 20, 3_000);
        assert_eq!(d.onsets.len(), 1);
        // A real pause, then speech again.
        feed(&mut d, t0, 55, 25, 0);
        feed(&mut d, t0, 80, 10, 3_000);
        assert_eq!(d.onsets.len(), 2);
    }

    #[test]
    fn a_steady_noise_stops_counting_as_speech() {
        let t0 = Instant::now();
        let mut d = OnsetDetector::default();
        // A fan at about -36 dB. Its start looks like speech, but after a
        // while it is the room.
        feed(&mut d, t0, 0, 1_000, 520);
        assert!(!d.in_speech);
        let before = d.onsets.len();
        // A little louder is still the room.
        feed(&mut d, t0, 1_000, 50, 600);
        assert_eq!(d.onsets.len(), before);
        // A voice well above it is speech.
        feed(&mut d, t0, 1_050, 10, 8_000);
        assert_eq!(d.onsets.len(), before + 1);
    }

    #[test]
    fn first_word_delay_is_measured_from_the_onset() {
        let t0 = Instant::now();
        let mut d = OnsetDetector::default();
        feed(&mut d, t0, 0, 25, 0);
        feed(&mut d, t0, 25, 50, 3_000);

        let mut meter = LatencyMeter::default();
        let first_audio = t0 + Duration::from_millis(900);
        let arrived = t0 + Duration::from_millis(1_250);
        meter.first_text(&d, first_audio, arrived);
        assert_eq!(meter.first_word.quantiles().p50, 750);

        // The same onset is not used for a second utterance.
        meter.first_text(&d, first_audio + Duration::from_millis(400), arrived);
        assert_eq!(meter.first_word.quantiles().count, 1);
    }

    #[test]
    fn no_onset_means_no_first_word_measurement() {
        let t0 = Instant::now();
        let d = OnsetDetector::default();
        let mut meter = LatencyMeter::default();
        meter.first_text(&d, t0, t0 + Duration::from_millis(300));
        assert_eq!(meter.first_word.quantiles().count, 0);
    }

    #[test]
    fn paint_delay_pairs_send_and_report() {
        let t0 = Instant::now();
        let mut meter = LatencyMeter::default();
        meter.sent(4, 2, t0);
        meter.painted(4, 2, t0 + Duration::from_millis(18));
        meter.painted(9, 9, t0 + Duration::from_millis(500)); // unknown event
        let q = meter.paint.quantiles();
        assert_eq!((q.count, q.p50), (1, 18));
    }
}
