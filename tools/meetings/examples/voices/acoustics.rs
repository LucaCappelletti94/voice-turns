pub use voice_turns::benchmark::quality;
use voice_turns::benchmark::root_mean_square;

/// Targets −20 dBFS RMS with a 0.98 peak ceiling.
pub fn normalize(samples: &mut [f32]) {
    let amplitude = root_mean_square(samples);
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    if amplitude > 0.0 {
        let multiplier = (0.1 / amplitude).min(0.98 / peak);
        for sample in samples {
            *sample *= multiplier;
        }
    }
}

pub fn gain(samples: &mut [f32], decibels: f32) {
    let multiplier = 10.0_f32.powf(decibels / 20.0);
    for sample in samples {
        *sample = (*sample * multiplier).clamp(-1.0, 1.0);
    }
}

fn white_noise(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    ((*state >> 8) as f32 / 8_388_608.0) - 1.0
}

/// Adds repeatable white noise at exactly 10 dB SNR without saturation.
pub fn noise(samples: &mut [f32]) {
    let amplitude = root_mean_square(samples);
    if amplitude == 0.0 {
        return;
    }
    let mut state = 0x9182_abcd;
    let noise_power = (0..samples.len())
        .map(|_| f64::from(white_noise(&mut state)).powi(2))
        .sum::<f64>()
        / samples.len() as f64;
    let multiplier = amplitude / (10.0 * noise_power).sqrt() as f32;
    state = 0x9182_abcd;
    for sample in samples {
        *sample += multiplier * white_noise(&mut state);
    }
}

/// Mixes 28% reverberation from four feedback combs with a 350 ms decay to −60 dB.
pub fn reverb(samples: &mut [f32]) {
    let delays = [337, 521, 733, 1091];
    let feedback = delays.map(|delay| 10.0_f32.powf(-3.0 * delay as f32 / (16_000.0 * 0.35)));
    let mut buffers = [[0.0_f32; 1091]; 4];
    let mut positions = [0; 4];
    for sample in samples {
        let original = *sample;
        let mut reflected = 0.0;
        for reflection in 0..4 {
            let delayed = buffers[reflection][positions[reflection]];
            buffers[reflection][positions[reflection]] = original + delayed * feedback[reflection];
            reflected += delayed * (1.0 - feedback[reflection]);
            positions[reflection] += 1;
            if positions[reflection] == delays[reflection] {
                positions[reflection] = 0;
            }
        }
        *sample = original * 0.72 + reflected * 0.07;
    }
}

/// Hard-clips at one window RMS without restoring loudness.
pub fn clip(samples: &mut [f32]) {
    let threshold = root_mean_square(samples);
    for sample in samples {
        *sample = sample.clamp(-threshold, threshold);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn power(samples: &[f32]) -> f64 {
        samples
            .iter()
            .map(|&sample| f64::from(sample).powi(2))
            .sum::<f64>()
            / samples.len() as f64
    }

    fn speech_like() -> Vec<f32> {
        (0..32_000)
            .map(|index| {
                let time = index as f32 / 16_000.0;
                let envelope = 0.03 + 0.17 * (std::f32::consts::PI * 3.0 * time).sin().max(0.0);
                envelope
                    * ((std::f32::consts::TAU * 180.0 * time).sin()
                        + 0.45 * (std::f32::consts::TAU * 540.0 * time).sin()
                        + 0.2 * (std::f32::consts::TAU * 1260.0 * time).sin())
            })
            .collect()
    }

    #[test]
    fn normalization_targets_rms_without_peak_overload() {
        let mut samples = speech_like();
        normalize(&mut samples);
        assert!((power(&samples).sqrt() - 0.1).abs() < 1e-6);
        let mut impulse = vec![0.0; 16_000];
        impulse[0] = 0.01;
        normalize(&mut impulse);
        assert!((impulse[0] - 0.98).abs() < 1e-6);
    }

    #[test]
    fn gain_saturates_both_polarities() {
        let mut samples = [-0.8, -0.1, 0.1, 0.8];
        gain(&mut samples, 20.0);
        assert_eq!(samples, [-1.0, -1.0, 1.0, 1.0]);
    }

    #[test]
    fn noise_is_repeatable_at_ten_decibels() {
        let original = speech_like();
        let mut first = original.clone();
        let mut second = original.clone();
        noise(&mut first);
        noise(&mut second);
        assert_eq!(first, second);
        let residual: Vec<_> = first
            .iter()
            .zip(&original)
            .map(|(changed, clean)| changed - clean)
            .collect();
        let ratio = 10.0 * (power(&original) / power(&residual)).log10();
        assert!((ratio - 10.0).abs() < 0.01, "{ratio}");
    }

    #[test]
    fn reflections_have_a_decaying_tail() {
        let mut samples = vec![0.0; 16_000];
        samples[0] = 1.0;
        reverb(&mut samples);
        assert!(samples[0] > 0.5);
        assert!(power(&samples[160..4000]) > 0.0);
        assert!(power(&samples[8000..]) < power(&samples[160..4000]));
    }

    #[test]
    fn clipping_threshold_tracks_signal_level() {
        let original = speech_like();
        let mut first = original.clone();
        let mut second: Vec<_> = original.iter().map(|sample| sample * 0.01).collect();
        clip(&mut first);
        clip(&mut second);
        let threshold = power(&original).sqrt() as f32;
        assert!(first.iter().all(|sample| sample.abs() <= threshold + 1e-6));
        assert!(
            first
                .iter()
                .zip(&original)
                .any(|(changed, clean)| changed != clean)
        );
        assert!(
            first
                .iter()
                .zip(second)
                .all(|(normal, quiet)| (normal * 0.01 - quiet).abs() < 1e-6)
        );
    }

    #[test]
    fn quality_penalizes_noise_and_clipping_without_level_bias() {
        let clean = speech_like();
        let quiet: Vec<_> = clean.iter().map(|sample| sample * 0.01).collect();
        let mut noisy = clean.clone();
        noise(&mut noisy);
        let mut clipped = clean.clone();
        clip(&mut clipped);
        let reference = quality(&clean);
        assert!(reference > 0.5, "{reference}");
        assert!((reference - quality(&quiet)).abs() < 0.01);
        assert!(quality(&noisy) < reference - 0.02);
        assert!(quality(&clipped) < reference - 0.05);
        for samples in [&clean, &noisy, &clipped] {
            assert!((0.0..=1.0).contains(&quality(samples)));
        }
    }

    #[test]
    fn silence_and_empty_windows_are_safe() {
        for mut samples in [vec![], vec![0.0; 16_000]] {
            normalize(&mut samples);
            gain(&mut samples, 30.0);
            noise(&mut samples);
            reverb(&mut samples);
            clip(&mut samples);
            assert!(samples.iter().all(|sample| *sample == 0.0));
            assert_eq!(quality(&samples), 0.0);
        }
        assert_eq!(quality(&[f32::NAN; 12_000]), 0.0);
    }
}
