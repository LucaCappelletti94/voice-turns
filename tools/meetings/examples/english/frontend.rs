use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex};

const FFT_SIZE: usize = 512;
const WINDOW_SIZE: usize = 400;
const HOP_SIZE: usize = 160;
const BANDS: usize = 80;
const BINS: usize = FFT_SIZE / 2 + 1;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
const DITHER_SEED: u64 = 0x4e65_4d6f_5f41_5352;

#[derive(Clone, Copy)]
enum Padding {
    Reflect,
    Zero,
}

pub struct Frontend {
    transform: Arc<dyn Fft<f32>>,
    window: [f32; WINDOW_SIZE],
    filters: Vec<f32>,
}

impl Frontend {
    pub fn new() -> Self {
        let window = std::array::from_fn(|position| {
            let phase = std::f64::consts::TAU * f64::from(u32::try_from(position).unwrap()) / 399.0;
            narrow(0.5 - 0.5 * phase.cos())
        });
        let logarithmic_step = 6.4_f64.ln() / 27.0;
        let maximum_mel = 15.0 + 8.0_f64.ln() / logarithmic_step;
        let edges: [f64; BANDS + 2] = std::array::from_fn(|position| {
            let mel = maximum_mel * f64::from(u32::try_from(position).unwrap()) / 81.0;
            if mel < 15.0 {
                mel * (200.0 / 3.0)
            } else {
                1000.0 * (logarithmic_step * (mel - 15.0)).exp()
            }
        });
        let mut filters = vec![0.0; BANDS * BINS];
        for (band, weights) in filters.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
            let normalization = 2.0 / (edges[band + 2] - edges[band]);
            for (frequency, weight) in weights.iter_mut().enumerate() {
                let hertz = f64::from(u32::try_from(frequency).unwrap()) * 31.25;
                let rising = (hertz - edges[band]) / (edges[band + 1] - edges[band]);
                let falling = (edges[band + 2] - hertz) / (edges[band + 2] - edges[band + 1]);
                let triangle = narrow(rising.min(falling).max(0.0));
                *weight = narrow(f64::from(triangle) * normalization);
            }
        }
        Self {
            transform: FftPlanner::new().plan_fft_forward(FFT_SIZE),
            window,
            filters,
        }
    }

    /// Returns valid, band-major frames with deterministic inference preprocessing.
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        self.normalized_features(&preemphasize(samples), Padding::Reflect)
    }

    /// Uses zero padding at both signal boundaries as an inference control.
    pub fn zero_padded(&self, samples: &[f32]) -> Vec<f32> {
        self.normalized_features(&preemphasize(samples), Padding::Zero)
    }

    /// Applies fixed-seed Gaussian training dither before preemphasis.
    pub fn dithered(&self, samples: &[f32]) -> Vec<f32> {
        let mut samples = samples.to_vec();
        let mut state = DITHER_SEED;
        for pair in samples.chunks_mut(2) {
            let radius = (-2.0 * uniform(&mut state).ln()).sqrt();
            let phase = std::f64::consts::TAU * uniform(&mut state);
            pair[0] += 0.00001 * narrow(radius * phase.cos());
            if pair.len() == 2 {
                pair[1] += 0.00001 * narrow(radius * phase.sin());
            }
        }
        emphasize_in_place(&mut samples);
        self.normalized_features(&samples, Padding::Reflect)
    }

    fn normalized_features(&self, samples: &[f32], padding: Padding) -> Vec<f32> {
        let mut features = self.log_features(samples, padding);
        let frames = samples.len() / HOP_SIZE + 1;
        for band in features.chunks_exact_mut(frames) {
            normalize(band);
        }
        // A single clip with pad_to=0 has no invalid frames to mask.
        features
    }

    fn log_features(&self, samples: &[f32], padding: Padding) -> Vec<f32> {
        assert!(
            samples.len() > FFT_SIZE / 2,
            "Reflection padding requires more than 256 samples"
        );
        let frames = samples.len() / HOP_SIZE + 1;
        let mut features = vec![0.0; BANDS * frames];
        let mut spectrum = [Complex::new(0.0, 0.0); FFT_SIZE];
        let mut scratch = vec![Complex::new(0.0, 0.0); self.transform.get_inplace_scratch_len()];
        let mut power = [0.0; BINS];
        for frame in 0..frames {
            spectrum.fill(Complex::new(0.0, 0.0));
            for (position, window) in self.window.iter().enumerate() {
                let padded_position = position + (FFT_SIZE - WINDOW_SIZE) / 2;
                let position = frame * HOP_SIZE + padded_position;
                let sample = match padding {
                    Padding::Reflect => samples[reflected_index(position, samples.len())],
                    Padding::Zero => position
                        .checked_sub(FFT_SIZE / 2)
                        .and_then(|position| samples.get(position))
                        .copied()
                        .unwrap_or(0.0),
                };
                spectrum[padded_position].re = sample * window;
            }
            self.transform
                .process_with_scratch(&mut spectrum, &mut scratch);
            for (power, frequency) in power.iter_mut().zip(&spectrum) {
                let magnitude = (frequency.re * frequency.re + frequency.im * frequency.im).sqrt();
                *power = magnitude * magnitude;
            }
            for (band, weights) in self.filters.as_chunks::<BINS>().0.iter().enumerate() {
                let energy = weights
                    .iter()
                    .zip(&power)
                    .map(|(weight, power)| weight * power)
                    .sum::<f32>();
                features[band * frames + frame] = (energy + LOG_GUARD).ln();
            }
        }
        features
    }
}

fn reflected_index(padded_position: usize, length: usize) -> usize {
    if padded_position < FFT_SIZE / 2 {
        FFT_SIZE / 2 - padded_position
    } else {
        let position = padded_position - FFT_SIZE / 2;
        if position < length {
            position
        } else {
            length - 2 - (position - length)
        }
    }
}

fn preemphasize(samples: &[f32]) -> Vec<f32> {
    let mut samples = samples.to_vec();
    emphasize_in_place(&mut samples);
    samples
}

fn emphasize_in_place(samples: &mut [f32]) {
    for position in (1..samples.len()).rev() {
        samples[position] -= 0.97 * samples[position - 1];
    }
}

fn normalize(values: &mut [f32]) {
    let count = f64::from(u32::try_from(values.len()).expect("Frame count exceeds u32"));
    let mean = narrow(values.iter().map(|value| f64::from(*value)).sum::<f64>() / count);
    let variance = values
        .iter()
        .map(|value| {
            let difference = f64::from(*value) - f64::from(mean);
            difference * difference
        })
        .sum::<f64>()
        / (count - 1.0);
    let denominator = narrow(variance.sqrt()) + 0.00001;
    for value in values {
        *value = (*value - mean) / denominator;
    }
}

fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let bits = u32::try_from((mixed ^ (mixed >> 31)) >> 32).unwrap();
    (f64::from(bits) + 0.5) / 4_294_967_296.0
}

fn narrow(value: f64) -> f32 {
    value as f32 // Deliberate rounding to the model's float32 arithmetic.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn includes_last_centered_frame_on_hop_boundaries() {
        let frontend = Frontend::new();
        for (samples, frames) in [(257, 2), (319, 2), (320, 3), (321, 3), (16000, 101)] {
            assert_eq!(frontend.features(&vec![0.0; samples]).len(), 80 * frames);
        }
    }

    #[test]
    #[should_panic(expected = "Reflection padding requires more than 256 samples")]
    fn rejects_audio_too_short_for_reflection() {
        Frontend::new().features(&[0.0; 256]);
    }

    #[test]
    fn silence_is_finite_and_centered() {
        let features = Frontend::new().features(&[0.0; 320]);
        assert!(
            features
                .iter()
                .all(|value| value.is_finite() && value.abs() < 0.00001)
        );
    }

    #[test]
    fn uses_unbiased_variance_and_additive_epsilon() {
        let mut values = [1.0, 3.0, 5.0];
        normalize(&mut values);
        assert!((values[0] + 2.0 / 2.00001).abs() < 0.000001);
        assert_eq!(values[1], 0.0);
        assert!((values[2] - 2.0 / 2.00001).abs() < 0.000001);
    }

    #[test]
    fn reflection_excludes_repeated_endpoint() {
        assert_eq!(reflected_index(0, 257), 256);
        assert_eq!(reflected_index(255, 257), 1);
        assert_eq!(reflected_index(256, 257), 0);
        assert_eq!(reflected_index(512, 257), 256);
        assert_eq!(reflected_index(513, 257), 255);
        assert_eq!(reflected_index(768, 257), 0);
    }

    #[test]
    fn seeded_dither_is_repeatable_and_affects_silence() {
        let frontend = Frontend::new();
        let samples = [0.0; 1600];
        let dithered = frontend.dithered(&samples);
        assert_eq!(dithered, frontend.dithered(&samples));
        assert_ne!(dithered, frontend.features(&samples));
        assert!(dithered.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn final_frame_reflects_the_preemphasized_signal() {
        let frontend = Frontend::new();
        let samples: Vec<_> = (0_u32..320)
            .map(|index| narrow(f64::from(index) / 320.0))
            .collect();
        let emphasized = preemphasize(&samples);
        let actual = frontend.log_features(&emphasized, Padding::Reflect);
        let expected = direct_log_frame(&frontend, &emphasized, 2, Padding::Reflect);
        for band in 0..80 {
            let error = (actual[band * 3 + 2] - expected[band]).abs();
            assert!(error < 0.00002, "Band {band} log error {error:e}");
        }
    }

    fn direct_log_frame(
        frontend: &Frontend,
        samples: &[f32],
        frame: usize,
        padding: Padding,
    ) -> Vec<f32> {
        let mut power = [0.0; 257];
        for (frequency, value) in power.iter_mut().enumerate() {
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for position in 0..512 {
                let sample = match padding {
                    Padding::Reflect => {
                        samples[reflected_index(frame * 160 + position, samples.len())]
                    }
                    Padding::Zero => (frame * 160 + position)
                        .checked_sub(256)
                        .and_then(|index| samples.get(index))
                        .copied()
                        .unwrap_or(0.0),
                };
                let window = if (56..456).contains(&position) {
                    frontend.window[position - 56]
                } else {
                    0.0
                };
                let weighted = f64::from(sample * window);
                let phase = std::f64::consts::TAU
                    * f64::from(u32::try_from(frequency * position).unwrap())
                    / 512.0;
                real += weighted * phase.cos();
                imaginary -= weighted * phase.sin();
            }
            *value = narrow(real * real + imaginary * imaginary);
        }
        frontend
            .filters
            .as_chunks::<257>()
            .0
            .iter()
            .map(|weights| {
                (weights
                    .iter()
                    .zip(power)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>()
                    + LOG_GUARD)
                    .ln()
            })
            .collect()
    }

    #[test]
    fn zero_padding_changes_boundaries_without_changing_frame_count() {
        let frontend = Frontend::new();
        let samples: Vec<_> = (0_u32..1600)
            .map(|index| narrow(f64::from(index % 97) / 97.0))
            .collect();
        let actual = frontend.zero_padded(&samples);
        assert_eq!(actual.len(), 80 * 11);
        assert_ne!(actual, frontend.features(&samples));
        let emphasized = preemphasize(&samples);
        let reflected = frontend.log_features(&emphasized, Padding::Reflect);
        let zero = frontend.log_features(&emphasized, Padding::Zero);
        for band in 0..80 {
            for frame in 2..9 {
                assert_eq!(reflected[band * 11 + frame], zero[band * 11 + frame]);
            }
        }
        let expected = direct_log_frame(&frontend, &emphasized, 10, Padding::Zero);
        for band in 0..80 {
            assert!((zero[band * 11 + 10] - expected[band]).abs() < 0.00002);
        }
    }

    #[test]
    #[ignore = "Requires extracted NeMo tensor bytes in NEMO_REFERENCE_TENSORS"]
    fn matches_checkpoint_tensors() {
        let directory =
            std::path::PathBuf::from(std::env::var_os("NEMO_REFERENCE_TENSORS").unwrap());
        let frontend = Frontend::new();
        for (name, actual, tolerance) in [
            ("window.f32", frontend.window.as_slice(), 0.0000003_f32),
            ("mel.f32", frontend.filters.as_slice(), 0.000000002_f32),
        ] {
            let bytes = std::fs::read(directory.join(name)).unwrap();
            assert_eq!(bytes.len(), actual.len() * 4);
            let maximum = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(actual)
                .map(|(bytes, actual)| (f32::from_le_bytes(*bytes) - actual).abs())
                .fold(0.0_f32, f32::max);
            println!("{name} maximum_absolute_error={maximum:e}");
            assert!(maximum <= tolerance, "{name} error {maximum:e}");
        }
    }
}
