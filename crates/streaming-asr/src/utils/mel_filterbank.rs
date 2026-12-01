//! Slaney-scale, Slaney-normalized triangular mel filters, as librosa and the
//! Transformers `mel_filter_bank` make them.

/// One filter: the first FFT bin it covers and its weights from that bin on.
pub struct MelFilter {
    pub first_bin: usize,
    pub weights: Box<[f32]>,
}

#[must_use]
pub fn mel_filterbank(sample_rate: f64, n_fft: usize, n_mels: usize) -> Vec<MelFilter> {
    let bins = n_fft / 2 + 1;
    let fft_frequencies: Vec<f64> = (0..bins)
        .map(|bin| bin as f64 * sample_rate / 2.0 / (bins - 1) as f64)
        .collect();
    let lowest = hertz_to_mel(0.0);
    let highest = hertz_to_mel(sample_rate / 2.0);
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|index| mel_to_hertz(lowest + (highest - lowest) * index as f64 / (n_mels + 1) as f64))
        .collect();

    (0..n_mels)
        .map(|mel| {
            let (left, center, right) = (edges[mel], edges[mel + 1], edges[mel + 2]);
            let area_norm = 2.0 / (right - left);
            let weights: Vec<(usize, f32)> = fft_frequencies
                .iter()
                .enumerate()
                .filter_map(|(bin, &frequency)| {
                    let rising = (frequency - left) / (center - left);
                    let falling = (right - frequency) / (right - center);
                    let weight = rising.min(falling).max(0.0) * area_norm;
                    (weight > 0.0).then_some((bin, weight as f32))
                })
                .collect();
            let first_bin = weights.first().map_or(0, |&(bin, _)| bin);
            let last_bin = weights.last().map_or(0, |&(bin, _)| bin);
            let mut dense = vec![0.0f32; weights.len().max(1).max(last_bin + 1 - first_bin)];
            for (bin, weight) in weights {
                dense[bin - first_bin] = weight;
            }
            MelFilter {
                first_bin,
                weights: dense.into_boxed_slice(),
            }
        })
        .collect()
}

const LINEAR_LIMIT_HZ: f64 = 1_000.0;
const LINEAR_LIMIT_MEL: f64 = 15.0;
const HZ_PER_MEL_LINEAR: f64 = 200.0 / 3.0;
const LOG_STEP: f64 = 0.068_751_777_420_949_23; // ln(6.4) / 27

fn hertz_to_mel(hertz: f64) -> f64 {
    if hertz < LINEAR_LIMIT_HZ {
        hertz / HZ_PER_MEL_LINEAR
    } else {
        LINEAR_LIMIT_MEL + (hertz / LINEAR_LIMIT_HZ).ln() / LOG_STEP
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    if mel < LINEAR_LIMIT_MEL {
        mel * HZ_PER_MEL_LINEAR
    } else {
        LINEAR_LIMIT_HZ * ((mel - LINEAR_LIMIT_MEL) * LOG_STEP).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_is_continuous_at_one_kilohertz() {
        assert!((hertz_to_mel(1_000.0) - 15.0).abs() < 1e-9);
        assert!((mel_to_hertz(hertz_to_mel(3_456.0)) - 3_456.0).abs() < 1e-6);
    }

    #[test]
    fn filters_cover_the_spectrum_in_order() {
        let filters = mel_filterbank(16_000.0, 512, 128);
        assert_eq!(filters.len(), 128);
        assert!(
            filters
                .windows(2)
                .all(|pair| pair[0].first_bin <= pair[1].first_bin)
        );
        assert!(
            filters
                .iter()
                .all(|filter| filter.weights.iter().any(|&w| w > 0.0))
        );
    }
}
