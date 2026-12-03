//! Audio in: a microphone or a WAV file, delivered as 20 ms frames of 16 kHz
//! mono, each stamped with the moment it was captured.

use std::time::{Duration, Instant};

use lite_engine_api::{FRAME_SAMPLES, SAMPLE_RATE};

#[cfg(feature = "mic")]
pub mod mic;
pub mod resample;
pub mod wav;

use resample::Resampler;

/// One 20 ms frame on its way to an engine.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    /// `FRAME_SAMPLES` samples of 16 kHz mono.
    pub samples: Vec<i16>,
    /// When the last sample of the frame was captured.
    pub captured: Instant,
}

/// Converts a sample in the range -1.0 to 1.0 to 16 bits.
pub fn to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// Mixes interleaved channels down to one.
pub fn mix_to_mono(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    out.clear();
    if channels <= 1 {
        out.extend_from_slice(interleaved);
        return;
    }
    out.extend(
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32),
    );
}

/// Turns blocks of mono audio at any rate into timed 16 kHz frames.
#[cfg_attr(not(feature = "mic"), allow(dead_code))]
pub struct Framer {
    resampler: Resampler,
    /// 16 kHz samples that do not fill a frame yet.
    pending: Vec<f32>,
}

#[cfg_attr(not(feature = "mic"), allow(dead_code))]
impl Framer {
    pub fn new(input_rate: u32) -> Self {
        Self {
            resampler: Resampler::new(input_rate, SAMPLE_RATE),
            pending: Vec::with_capacity(4 * FRAME_SAMPLES),
        }
    }

    /// Feeds one block. `block_end` is when its last sample was captured.
    /// Calls `emit` for every frame that is complete.
    pub fn push(&mut self, block: &[f32], block_end: Instant, mut emit: impl FnMut(AudioFrame)) {
        self.resampler.process(block, &mut self.pending);
        let total = self.pending.len();
        let mut used = 0;
        while total - used >= FRAME_SAMPLES {
            let end = used + FRAME_SAMPLES;
            // Samples after this frame were captured later than the frame.
            let after = Duration::from_secs_f64((total - end) as f64 / SAMPLE_RATE as f64);
            emit(AudioFrame {
                samples: self.pending[used..end].iter().map(|s| to_i16(*s)).collect(),
                captured: block_end.checked_sub(after).unwrap_or(block_end),
            });
            used = end;
        }
        self.pending.drain(..used);
    }
}

/// Loudness of a frame in dB relative to full scale. Silence is -100.
pub fn level_db(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return -100.0;
    }
    let power = samples
        .iter()
        .map(|s| {
            let x = *s as f32 / 32768.0;
            x * x
        })
        .sum::<f32>()
        / samples.len() as f32;
    if power <= 1e-10 {
        -100.0
    } else {
        10.0 * power.log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framer_cuts_frames_and_times_them() {
        let mut framer = Framer::new(SAMPLE_RATE);
        let now = Instant::now();
        let mut frames = Vec::new();
        // 2.5 frames of audio in one block.
        framer.push(&vec![0.5; FRAME_SAMPLES * 5 / 2], now, |f| frames.push(f));
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].samples.len(), FRAME_SAMPLES);
        assert_eq!(frames[0].samples[0], to_i16(0.5));
        // The second frame ends half a frame (10 ms) before the block ends,
        // and the first one a whole frame (20 ms) before that.
        assert_eq!(now - frames[1].captured, Duration::from_millis(10));
        assert_eq!(now - frames[0].captured, Duration::from_millis(30));

        // The leftover half frame is completed by the next block.
        framer.push(&vec![0.5; FRAME_SAMPLES / 2], now, |f| frames.push(f));
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[2].captured, now);
    }

    #[test]
    fn mono_mix_averages_channels() {
        let mut out = Vec::new();
        mix_to_mono(&[1.0, 0.0, 0.5, 0.5, -1.0, 1.0], 2, &mut out);
        assert_eq!(out, vec![0.5, 0.5, 0.0]);
    }

    #[test]
    fn level_of_silence_and_full_scale() {
        assert_eq!(level_db(&[0; 320]), -100.0);
        assert!(level_db(&[i16::MAX; 320]).abs() < 0.01);
        assert!((level_db(&[3277; 320]) + 20.0).abs() < 0.1);
    }
}
