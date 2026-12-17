pub fn root_mean_square(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples
        .iter()
        .map(|&sample| f64::from(sample).powi(2))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt() as f32
}

/// Scores relative noise, speech-band energy, periodicity and clipping at 16 kHz.
pub fn quality(samples: &[f32]) -> f32 {
    let amplitude = root_mean_square(samples);
    if !amplitude.is_finite() || amplitude < 1e-7 {
        return 0.0;
    }
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    let clipped = samples
        .iter()
        .enumerate()
        .filter(|&(index, sample)| {
            sample.abs() >= 0.999
                || (index > 0
                    && sample.abs() >= peak * 0.9
                    && (*sample - samples[index - 1]).abs() <= peak * 1e-6)
        })
        .count() as f32
        / samples.len() as f32;

    let mut frame_powers = Vec::with_capacity(samples.len().div_ceil(640));
    let mut periodic_energy = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let mut band_energy = 0.0_f64;
    let mut low_frequency = 0.0_f32;
    let mut upper_frequency = 0.0_f32;
    let lower_coefficient = 1.0 - (-std::f32::consts::TAU * 150.0 / 16_000.0).exp();
    let upper_coefficient = 1.0 - (-std::f32::consts::TAU * 3800.0 / 16_000.0).exp();
    for frame in samples.chunks(640) {
        let mut downsampled = [0.0_f32; 160];
        let mut frame_energy = 0.0_f64;
        for (index, &sample) in frame.iter().enumerate() {
            low_frequency += lower_coefficient * (sample - low_frequency);
            upper_frequency += upper_coefficient * (sample - upper_frequency);
            let band_sample = upper_frequency - low_frequency;
            band_energy += f64::from(band_sample).powi(2);
            frame_energy += f64::from(sample).powi(2);
            downsampled[index / 4] += band_sample * 0.25;
        }
        let count = frame.len() / 4;
        let mut periodicity = 0.0_f64;
        if count >= 80 {
            for delay in 10..=66 {
                let mut product = 0.0_f64;
                let mut first_energy = 0.0_f64;
                let mut second_energy = 0.0_f64;
                for index in delay..count {
                    let first = f64::from(downsampled[index]);
                    let second = f64::from(downsampled[index - delay]);
                    product += first * second;
                    first_energy += first * first;
                    second_energy += second * second;
                }
                let denominator = (first_energy * second_energy).sqrt();
                if denominator > 0.0 {
                    periodicity = periodicity.max(product / denominator);
                }
            }
        }
        periodic_energy += periodicity * frame_energy;
        total_energy += frame_energy;
        frame_powers.push(frame_energy / frame.len() as f64);
    }
    frame_powers.sort_unstable_by(f64::total_cmp);
    let lower_power = frame_powers[frame_powers.len() / 5];
    let upper_power = frame_powers[frame_powers.len() * 4 / 5];
    let contrast = if upper_power > 0.0 {
        (1.0 - lower_power / upper_power).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let structure = (periodic_energy / total_energy).clamp(0.0, 1.0);
    let speech_band = (band_energy / total_energy / 0.65).clamp(0.0, 1.0);
    let score = (0.25 * contrast + 0.5 * structure + 0.25 * speech_band) as f32;
    (score * (1.0 - 4.0 * clipped).clamp(0.0, 1.0)).clamp(0.0, 1.0)
}
