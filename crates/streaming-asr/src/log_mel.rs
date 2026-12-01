//! Log-mel features computed as audio arrives. Frame for frame they equal one
//! centered STFT pass over the whole utterance: frame `i` is centered on sample
//! `i * hop`, with zeros before the first sample and after the last.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::model_config::ModelConfig;
use crate::utils::mel_filterbank::{MelFilter, mel_filterbank};

pub struct StreamingLogMel {
    hop: usize,
    n_fft: usize,
    preemphasis: f32,
    log_guard: f32,
    window: Box<[f32]>,
    filters: Vec<MelFilter>,
    fft: Arc<dyn RealToComplex<f32>>,
    frame: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    power: Vec<f32>,
    fft_scratch: Vec<Complex<f32>>,
    /// Pre-emphasized samples from the start of the next frame on.
    pending: Vec<f32>,
    previous_sample: Option<f32>,
    received_samples: usize,
    emitted_frames: usize,
}

impl StreamingLogMel {
    #[must_use]
    pub fn new(config: &ModelConfig) -> Self {
        let n_fft = config.n_fft;
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n_fft);
        let spectrum = fft.make_output_vec();
        let fft_scratch = fft.make_scratch_vec();
        let mut streaming = Self {
            hop: config.hop_length,
            n_fft,
            preemphasis: config.preemphasis,
            log_guard: config.log_guard,
            window: centered_hann_window(config.win_length, n_fft),
            filters: mel_filterbank(f64::from(config.sample_rate), n_fft, config.n_mels),
            power: vec![0.0; spectrum.len()],
            frame: fft.make_input_vec(),
            fft,
            spectrum,
            fft_scratch,
            pending: Vec::new(),
            previous_sample: None,
            received_samples: 0,
            emitted_frames: 0,
        };
        streaming.reset();
        streaming
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.pending.resize(self.n_fft / 2, 0.0);
        self.previous_sample = None;
        self.received_samples = 0;
        self.emitted_frames = 0;
    }

    /// Appends one `n_mels` row to `features` for each frame that `samples`
    /// completes. Returns the number of rows appended.
    pub fn push(&mut self, samples: &[f32], features: &mut Vec<f32>) -> usize {
        self.pending.reserve(samples.len());
        for &sample in samples {
            let emphasized = match self.previous_sample {
                Some(previous) => sample - self.preemphasis * previous,
                None => sample,
            };
            self.previous_sample = Some(sample);
            self.pending.push(emphasized);
        }
        self.received_samples += samples.len();
        self.emit_frames(usize::MAX, features)
    }

    /// Pads the end as a centered STFT does and appends the last frames.
    pub fn finish(&mut self, features: &mut Vec<f32>) -> usize {
        self.pending
            .resize(self.pending.len() + self.n_fft / 2, 0.0);
        let total_frames = self.received_samples / self.hop;
        self.emit_frames(total_frames, features)
    }

    fn emit_frames(&mut self, frame_limit: usize, features: &mut Vec<f32>) -> usize {
        let mut start = 0;
        let mut emitted = 0;
        while start + self.n_fft <= self.pending.len() && self.emitted_frames < frame_limit {
            self.analyze(start, features);
            start += self.hop;
            emitted += 1;
            self.emitted_frames += 1;
        }
        self.pending.drain(..start);
        emitted
    }

    fn analyze(&mut self, start: usize, features: &mut Vec<f32>) {
        let samples = &self.pending[start..start + self.n_fft];
        for ((input, &sample), &weight) in self.frame.iter_mut().zip(samples).zip(&self.window[..])
        {
            *input = sample * weight;
        }
        if self
            .fft
            .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.fft_scratch)
            .is_err()
        {
            features.extend(std::iter::repeat_n(self.log_guard.ln(), self.filters.len()));
            return;
        }
        for (power, bin) in self.power.iter_mut().zip(&self.spectrum) {
            *power = bin.norm_sqr();
        }
        features.extend(self.filters.iter().map(|filter| {
            let energy: f32 = self.power[filter.first_bin..filter.first_bin + filter.weights.len()]
                .iter()
                .zip(&filter.weights[..])
                .map(|(power, weight)| power * weight)
                .sum();
            (energy + self.log_guard).ln()
        }));
    }
}

/// A symmetric Hann window of `length`, zero-padded on both sides to `n_fft`,
/// as `torch.stft` places a shorter window.
fn centered_hann_window(length: usize, n_fft: usize) -> Box<[f32]> {
    let offset = (n_fft - length) / 2;
    let denominator = (length - 1) as f64;
    let mut window = vec![0.0f32; n_fft];
    for (index, weight) in window[offset..offset + length].iter_mut().enumerate() {
        *weight =
            (0.5 - 0.5 * (2.0 * std::f64::consts::PI * index as f64 / denominator).cos()) as f32;
    }
    window.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features_in_pieces(audio: &[f32], piece: usize) -> Vec<f32> {
        let mut log_mel = StreamingLogMel::new(&ModelConfig::for_tests());
        let mut features = Vec::new();
        for chunk in audio.chunks(piece) {
            log_mel.push(chunk, &mut features);
        }
        log_mel.finish(&mut features);
        features
    }

    #[test]
    fn frame_count_matches_a_centered_stft() {
        let config = ModelConfig::for_tests();
        let audio = vec![0.1f32; 16_000];
        let features = features_in_pieces(&audio, 160);
        assert_eq!(
            features.len(),
            audio.len() / config.hop_length * config.n_mels
        );
    }

    #[test]
    fn the_piece_size_does_not_change_the_features() {
        let audio: Vec<f32> = (0..8_000).map(|n| (n as f32 * 0.07).sin() * 0.3).collect();
        assert_eq!(
            features_in_pieces(&audio, 160),
            features_in_pieces(&audio, 37)
        );
    }

    #[test]
    fn matches_the_reference_features() {
        let Some(fixture) = crate::parity::Fixture::load() else {
            eprintln!("no parity fixture, skipped");
            return;
        };
        let features = features_in_pieces(&fixture.audio, 320);
        let n_mels = ModelConfig::for_tests().n_mels;
        let masked_padding_frame = fixture.features.len() - features.len();
        assert!(
            masked_padding_frame <= n_mels,
            "{} against {} values",
            features.len(),
            fixture.features.len()
        );
        let worst = features
            .iter()
            .zip(&fixture.features)
            .map(|(ours, reference)| (ours - reference).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-2, "largest log-mel difference {worst}");
    }
}
