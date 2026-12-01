//! Streaming 3:1 decimation from the 48 kHz capture rate to the 16 kHz model rate.

/// One output sample for each `FACTOR` input samples.
const FACTOR: usize = 3;
/// Kaiser-windowed low-pass: pass band to 7 kHz, stop band from 8.5 kHz, about
/// 60 dB down. A multiple of the SIMD lane count.
const TAPS: usize = 120;
const PASS_BAND_HZ: f64 = 7_000.0;
const STOP_BAND_HZ: f64 = 8_500.0;
const INPUT_RATE_HZ: f64 = 48_000.0;
const KAISER_BETA: f64 = 5.65;
const LANES: usize = 8;

pub struct Decimator {
    taps: Box<[f32; TAPS]>,
    history: Vec<f32>,
    next_start: usize,
}

impl Default for Decimator {
    fn default() -> Self {
        Self {
            taps: Box::new(low_pass_taps()),
            history: vec![0.0; TAPS - 1],
            next_start: 0,
        }
    }
}

impl Decimator {
    /// Appends the 16 kHz samples that `input` completes to `output`.
    pub fn push(&mut self, input: &[f32], output: &mut Vec<f32>) {
        self.history.extend_from_slice(input);
        let mut start = self.next_start;
        while start + TAPS <= self.history.len() {
            output.push(dot(&self.history[start..start + TAPS], &self.taps[..]));
            start += FACTOR;
        }
        let consumed = start.min(self.history.len());
        self.history.drain(..consumed);
        self.next_start = start - consumed;
    }
}

fn dot(samples: &[f32], taps: &[f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    for (sample_chunk, tap_chunk) in samples
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(taps.as_chunks::<LANES>().0)
    {
        for lane in 0..LANES {
            lanes[lane] += sample_chunk[lane] * tap_chunk[lane];
        }
    }
    lanes.iter().sum()
}

fn low_pass_taps() -> [f32; TAPS] {
    let cutoff = (PASS_BAND_HZ + STOP_BAND_HZ) / 2.0 / INPUT_RATE_HZ;
    let center = (TAPS - 1) as f64 / 2.0;
    let window_norm = bessel_i0(KAISER_BETA);
    let mut taps = [0.0f64; TAPS];
    for (index, tap) in taps.iter_mut().enumerate() {
        let offset = index as f64 - center;
        let sinc = if offset == 0.0 {
            2.0 * cutoff
        } else {
            (2.0 * std::f64::consts::PI * cutoff * offset).sin() / (std::f64::consts::PI * offset)
        };
        let position = offset / center;
        let window = bessel_i0(KAISER_BETA * (1.0 - position * position).sqrt()) / window_norm;
        *tap = sinc * window;
    }
    let gain: f64 = taps.iter().sum();
    taps.map(|tap| (tap / gain) as f32)
}

/// Zeroth-order modified Bessel function of the first kind, by its power series.
fn bessel_i0(x: f64) -> f64 {
    let quarter_x_squared = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64 {
        term *= quarter_x_squared / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frequency_hz: f64, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|n| {
                (2.0 * std::f64::consts::PI * frequency_hz * n as f64 / INPUT_RATE_HZ).sin() as f32
            })
            .collect()
    }

    fn decimate_in_pieces(input: &[f32], piece: usize) -> Vec<f32> {
        let mut decimator = Decimator::default();
        let mut output = Vec::new();
        for chunk in input.chunks(piece) {
            decimator.push(chunk, &mut output);
        }
        output
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    #[test]
    fn makes_one_output_for_every_three_inputs() {
        let output = decimate_in_pieces(&vec![0.0; 48_000], 480);
        assert!((output.len() as i64 - 16_000).abs() <= TAPS as i64 / FACTOR as i64);
    }

    #[test]
    fn the_piece_size_does_not_change_the_output() {
        let input = tone(440.0, 9_600);
        assert_eq!(
            decimate_in_pieces(&input, 480),
            decimate_in_pieces(&input, 7)
        );
    }

    #[test]
    fn speech_band_passes_and_alias_band_is_removed() {
        let settled = TAPS;
        let speech = decimate_in_pieces(&tone(1_000.0, 48_000), 480);
        let alias = decimate_in_pieces(&tone(12_000.0, 48_000), 480);
        let speech_gain = rms(&speech[settled..]) / std::f32::consts::FRAC_1_SQRT_2;
        let alias_gain = rms(&alias[settled..]) / std::f32::consts::FRAC_1_SQRT_2;
        assert!((speech_gain - 1.0).abs() < 0.01, "1 kHz gain {speech_gain}");
        assert!(alias_gain < 1e-3, "12 kHz gain {alias_gain}");
    }
}
