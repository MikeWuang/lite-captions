//! WAV files as an audio source: for the benchmark, for tests, and for trying
//! LITE without a microphone.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use lite_engine_api::{FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE};

use super::resample::Resampler;
use super::{AudioFrame, mix_to_mono, to_i16};

/// Audio held in memory as 16 kHz mono.
#[derive(Debug, Clone, Default)]
pub struct Clip {
    pub samples: Vec<i16>,
}

impl Clip {
    /// Reads a WAV file of any sample rate and channel count.
    pub fn load(path: &Path) -> Result<Clip> {
        let mut reader = hound::WavReader::open(path)
            .with_context(|| format!("could not open {}", path.display()))?;
        let spec = reader.spec();
        let channels = spec.channels.max(1) as usize;

        let interleaved: Vec<f32> =
            match (spec.sample_format, spec.bits_per_sample) {
                (hound::SampleFormat::Float, 32) => reader
                    .samples::<f32>()
                    .collect::<Result<_, _>>()
                    .with_context(|| format!("could not read {}", path.display()))?,
                (hound::SampleFormat::Int, bits @ 8..=32) => {
                    let scale = 1.0 / (1u64 << (bits - 1)) as f32;
                    reader
                        .samples::<i32>()
                        .map(|s| s.map(|v| v as f32 * scale))
                        .collect::<Result<_, _>>()
                        .with_context(|| format!("could not read {}", path.display()))?
                }
                (format, bits) => bail!(
                    "{}: {bits}-bit {format:?} WAV files are not supported",
                    path.display()
                ),
            };

        let mut mono = Vec::new();
        mix_to_mono(&interleaved, channels, &mut mono);

        let mut resampled = Vec::with_capacity(
            (mono.len() as u64 * SAMPLE_RATE as u64 / spec.sample_rate.max(1) as u64) as usize + 64,
        );
        let mut resampler = Resampler::new(spec.sample_rate, SAMPLE_RATE);
        resampler.process(&mono, &mut resampled);
        // Push the end of the file through the filter.
        resampler.process(&vec![0.0; spec.sample_rate as usize / 50], &mut resampled);

        Ok(Clip {
            samples: resampled.into_iter().map(to_i16).collect(),
        })
    }

    pub fn silence(seconds: f64) -> Clip {
        Clip {
            samples: vec![0; (seconds * SAMPLE_RATE as f64) as usize],
        }
    }

    pub fn append(&mut self, other: &Clip) {
        self.samples.extend_from_slice(&other.samples);
    }

    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / SAMPLE_RATE as f64
    }

    /// Number of 20 ms frames, counting a last partial one.
    pub fn frame_count(&self) -> usize {
        self.samples.len().div_ceil(FRAME_SAMPLES)
    }

    /// Frame `index`, padded with silence if it is the last partial one.
    pub fn frame(&self, index: usize) -> Vec<i16> {
        let start = index * FRAME_SAMPLES;
        let end = (start + FRAME_SAMPLES).min(self.samples.len());
        let mut frame = self.samples[start..end].to_vec();
        frame.resize(FRAME_SAMPLES, 0);
        frame
    }
}

/// Plays a clip as if it came from a microphone: one frame every 20 ms.
///
/// Each frame is stamped with the time it was due, so a late wake-up of this
/// thread counts as delay, as it would for a real sound card.
///
/// Stops when `emit` returns false, when `stop` is set, or at the end of the
/// clip unless `repeat` is set.
pub fn play_paced(
    clip: &Clip,
    repeat: bool,
    stop: &AtomicBool,
    mut emit: impl FnMut(AudioFrame) -> bool,
) {
    let frames = clip.frame_count();
    if frames == 0 {
        return;
    }
    let start = Instant::now();
    let frame_time = Duration::from_millis(FRAME_MS as u64);
    let mut sent: u32 = 0;
    loop {
        for index in 0..frames {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let due = start + frame_time * (sent + 1);
            let now = Instant::now();
            if due > now {
                std::thread::sleep(due - now);
            }
            if !emit(AudioFrame {
                samples: clip.frame(index),
                captured: due,
            }) {
                return;
            }
            sent += 1;
        }
        if !repeat {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav(path: &Path, rate: u32, channels: u16, seconds: f64) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for n in 0..(rate as f64 * seconds) as usize {
            let value = (2.0 * std::f64::consts::PI * 440.0 * n as f64 / rate as f64).sin();
            for _ in 0..channels {
                writer.write_sample((value * 16_000.0) as i16).unwrap();
            }
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn loads_other_rates_and_stereo_as_16k_mono() {
        let dir = std::env::temp_dir().join(format!("lite-wav-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (rate, channels) in [(16_000, 1), (44_100, 2), (48_000, 2), (8_000, 1)] {
            let path = dir.join(format!("{rate}-{channels}.wav"));
            write_wav(&path, rate, channels, 1.0);
            let clip = Clip::load(&path).unwrap();
            assert!(
                (clip.seconds() - 1.0).abs() < 0.03,
                "{rate} Hz, {channels} ch gave {} s",
                clip.seconds()
            );
            // A 440 Hz tone at half scale keeps its level.
            let peak = clip.samples[4_000..12_000]
                .iter()
                .map(|s| s.abs())
                .max()
                .unwrap();
            assert!((15_000..17_000).contains(&peak), "peak {peak}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn frames_cover_the_clip_and_pad_the_end() {
        let clip = Clip {
            samples: vec![7; FRAME_SAMPLES + 10],
        };
        assert_eq!(clip.frame_count(), 2);
        assert_eq!(clip.frame(0), vec![7; FRAME_SAMPLES]);
        let last = clip.frame(1);
        assert_eq!(last.len(), FRAME_SAMPLES);
        assert_eq!(&last[..10], &[7; 10]);
        assert!(last[10..].iter().all(|s| *s == 0));
    }

    #[test]
    fn paced_playback_takes_real_time() {
        let clip = Clip::silence(0.2);
        let stop = AtomicBool::new(false);
        let started = Instant::now();
        let mut count = 0;
        play_paced(&clip, false, &stop, |_| {
            count += 1;
            true
        });
        assert_eq!(count, 10);
        let took = started.elapsed();
        assert!(took >= Duration::from_millis(190), "took {took:?}");
        assert!(took < Duration::from_millis(600), "took {took:?}");
    }
}
