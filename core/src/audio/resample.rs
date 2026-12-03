//! Sample-rate conversion to the 16 kHz the engines expect.
//!
//! A windowed-sinc resampler: each output sample is a weighted sum of the
//! input samples around it. The weights come from a table of the filter at
//! `PHASES` sub-sample positions, with linear interpolation between
//! neighbouring positions, so any input rate works.
//!
//! When the rate goes down, the filter also removes everything above half the
//! output rate. Without that, high sounds would fold back into the speech
//! band and hurt recognition.

use std::collections::VecDeque;
use std::f64::consts::PI;

/// Sub-sample positions in the filter table.
const PHASES: usize = 256;

/// Zero crossings of the sinc on each side at the narrower of the two rates.
/// More gives a sharper filter and costs more arithmetic. With 32, the
/// filter for 16 kHz output passes sound up to about 6.7 kHz untouched and
/// is fully closed at 8 kHz.
const ZERO_CROSSINGS: usize = 32;

/// Kaiser window shape. 8.0 puts the stop band about 80 dB down.
const KAISER_BETA: f64 = 8.0;

/// The pass band ends at this fraction of the narrower Nyquist frequency.
const CUTOFF: f64 = 0.92;

pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    /// Filter half-width in input samples.
    half: usize,
    /// `(PHASES + 1)` rows of `2 * half` weights.
    table: Vec<f32>,
    /// Input not fully used yet. `buf[0]` is input sample `buf_start`.
    buf: VecDeque<f32>,
    buf_start: i64,
    /// Whole part of the next output position, in input samples.
    pos: i64,
    /// Fractional part of that position, as a count of `1 / out_rate`.
    frac: u64,
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..50 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be positive");
        // Scale is below 1 when the rate goes down: the filter gets wider in
        // input samples and its cutoff drops to the output Nyquist frequency.
        let scale = (out_rate as f64 / in_rate as f64).min(1.0);
        let half = (ZERO_CROSSINGS as f64 / scale).ceil() as usize;
        let taps = 2 * half;
        let cutoff = CUTOFF * scale;
        let i0_beta = bessel_i0(KAISER_BETA);

        let mut table = vec![0f32; (PHASES + 1) * taps];
        for phase in 0..=PHASES {
            let offset = phase as f64 / PHASES as f64;
            let row = &mut table[phase * taps..(phase + 1) * taps];
            let mut sum = 0.0;
            let mut weights = vec![0f64; taps];
            for (j, w) in weights.iter_mut().enumerate() {
                // Distance from the output position to input sample j.
                let x = j as f64 - (half as f64 - 1.0) - offset;
                let sinc = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (PI * cutoff * x).sin() / (PI * cutoff * x)
                };
                let r = x / half as f64;
                let window = if r.abs() >= 1.0 {
                    0.0
                } else {
                    bessel_i0(KAISER_BETA * (1.0 - r * r).sqrt()) / i0_beta
                };
                *w = cutoff * sinc * window;
                sum += *w;
            }
            // Each row sums to 1, so a constant input stays constant.
            for (dst, w) in row.iter_mut().zip(&weights) {
                *dst = (*w / sum) as f32;
            }
        }

        Self {
            in_rate,
            out_rate,
            half,
            table,
            buf: VecDeque::with_capacity(4 * taps),
            buf_start: 0,
            // The first output sits on the first input sample. It needs
            // `half` later samples, which is the delay of this resampler:
            // about 2 ms for 48 kHz input.
            pos: 0,
            frac: 0,
        }
    }

    /// True when input and output rates are the same.
    pub fn is_identity(&self) -> bool {
        self.in_rate == self.out_rate
    }

    /// Feeds input samples and appends the output that is ready to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.is_identity() {
            out.extend_from_slice(input);
            return;
        }
        self.buf.extend(input.iter().copied());
        let taps = 2 * self.half;
        let half = self.half as i64;

        loop {
            // The output at `pos + frac` needs input samples
            // pos - half + 1 ..= pos + half.
            let first = self.pos - half + 1;
            let last = self.pos + half;
            if last >= self.buf_start + self.buf.len() as i64 {
                break;
            }

            let phase_pos = self.frac as f64 * PHASES as f64 / self.out_rate as f64;
            let phase = phase_pos as usize;
            let blend = (phase_pos - phase as f64) as f32;
            let row_a = &self.table[phase * taps..(phase + 1) * taps];
            let row_b = &self.table[(phase + 1) * taps..(phase + 2) * taps];

            let mut acc = 0f32;
            for j in 0..taps {
                let index = first + j as i64 - self.buf_start;
                // Before the first input sample there is silence.
                let sample = if index < 0 {
                    0.0
                } else {
                    self.buf[index as usize]
                };
                acc += sample * (row_a[j] + (row_b[j] - row_a[j]) * blend);
            }
            out.push(acc);

            // Step one output sample: in_rate / out_rate input samples.
            self.frac += self.in_rate as u64;
            self.pos += (self.frac / self.out_rate as u64) as i64;
            self.frac %= self.out_rate as u64;
        }

        // Drop input that no later output needs.
        let keep_from = self.pos - half + 1;
        while self.buf_start < keep_from && !self.buf.is_empty() {
            self.buf.pop_front();
            self.buf_start += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, freq: f64, seconds: f64) -> Vec<f32> {
        (0..(rate as f64 * seconds) as usize)
            .map(|n| (2.0 * PI * freq * n as f64 / rate as f64).sin() as f32)
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        (samples.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
    }

    /// Resamples in blocks of an awkward size, as a sound card would deliver.
    fn convert(in_rate: u32, input: &[f32]) -> Vec<f32> {
        let mut r = Resampler::new(in_rate, 16_000);
        let mut out = Vec::new();
        for block in input.chunks(441) {
            r.process(block, &mut out);
        }
        out
    }

    #[test]
    fn output_length_matches_the_rate_ratio() {
        for rate in [8_000u32, 22_050, 24_000, 44_100, 48_000, 96_000] {
            let out = convert(rate, &sine(rate, 440.0, 1.0));
            let expected = 16_000i64;
            // The tail of the filter is still waiting for input.
            assert!(
                (out.len() as i64 - expected).abs() < 200,
                "{rate} Hz gave {} samples",
                out.len()
            );
        }
    }

    #[test]
    fn speech_band_passes_unchanged() {
        for rate in [22_050u32, 44_100, 48_000] {
            for freq in [200.0, 1_000.0, 3_000.0, 6_000.0] {
                let out = convert(rate, &sine(rate, freq, 1.0));
                let level = rms(&out[2_000..14_000]);
                let db = 20.0 * (level / std::f64::consts::FRAC_1_SQRT_2).log10();
                assert!(
                    db.abs() < 0.2,
                    "{freq} Hz at {rate} Hz changed by {db:.2} dB"
                );
            }
        }
    }

    #[test]
    fn sounds_above_the_new_limit_are_removed() {
        // 10 kHz cannot exist at 16 kHz. Without a filter it would come out
        // as a loud 6 kHz tone.
        for rate in [44_100u32, 48_000] {
            for freq in [8_200.0, 9_000.0, 10_000.0, 15_000.0, 20_000.0] {
                let out = convert(rate, &sine(rate, freq, 1.0));
                let level = rms(&out[2_000..14_000]);
                let db = 20.0 * (level / std::f64::consts::FRAC_1_SQRT_2).log10();
                assert!(db < -60.0, "{freq} Hz at {rate} Hz is only {db:.1} dB down");
            }
        }
    }

    #[test]
    fn a_tone_keeps_its_pitch() {
        // Count zero crossings: 1 kHz for one second has about 2000.
        let out = convert(44_100, &sine(44_100, 1_000.0, 1.0));
        let crossings = out
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        assert!(
            (1_950..=2_050).contains(&crossings),
            "{crossings} crossings"
        );
    }

    #[test]
    fn the_same_rate_is_a_copy() {
        let input = sine(16_000, 440.0, 0.1);
        assert_eq!(convert(16_000, &input), input);
    }

    #[test]
    fn upsampling_works() {
        let out = convert(8_000, &sine(8_000, 1_000.0, 1.0));
        let level = rms(&out[2_000..14_000]);
        let db = 20.0 * (level / std::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(db.abs() < 0.2, "changed by {db:.2} dB");
    }

    #[test]
    fn block_size_does_not_change_the_result() {
        let input = sine(48_000, 700.0, 0.5);
        let whole = {
            let mut r = Resampler::new(48_000, 16_000);
            let mut out = Vec::new();
            r.process(&input, &mut out);
            out
        };
        let pieces = {
            let mut r = Resampler::new(48_000, 16_000);
            let mut out = Vec::new();
            for block in input.chunks(37) {
                r.process(block, &mut out);
            }
            out
        };
        assert_eq!(whole.len(), pieces.len());
        for (a, b) in whole.iter().zip(&pieces) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
