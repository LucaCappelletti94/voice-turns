const DIMENSIONS: usize = 256;
const COHORT_SIZE: usize = 10;
const COVARIANCE_SHRINKAGE: f64 = 0.1;
const NORMALIZATION_DEVIATION_FLOOR: f64 = 0.01;

#[derive(Clone, Copy)]
pub struct Prepared<'a> {
    vector: &'a [f32],
    mean: f64,
    deviation: f64,
}

impl Prepared<'_> {
    fn normalize(self, score: f64) -> f64 {
        (score - self.mean) / self.deviation
    }
}

pub struct Backend {
    mean: [f64; DIMENSIONS],
    cross_coefficients: [f64; DIMENSIONS],
    square_coefficients: [f64; DIMENSIONS],
    likelihood_constant: f64,
    cohort: Vec<[f64; DIMENSIONS]>,
}

impl Backend {
    pub fn fit(speakers: &[Vec<Vec<f32>>]) -> Self {
        assert!(speakers.len() >= 2);
        let mut mean = [0.0; DIMENSIONS];
        let mut within = [0.0; DIMENSIONS];
        let mut speaker_means = Vec::with_capacity(speakers.len());
        let mut within_degrees = 0;
        let mut inverse_clip_count = 0.0;
        for clips in speakers {
            assert!(clips.len() >= 2);
            let mut speaker_mean = [0.0; DIMENSIONS];
            for clip in clips {
                assert_eq!(clip.len(), DIMENSIONS);
                for (coordinate, sample) in speaker_mean.iter_mut().zip(clip) {
                    *coordinate += f64::from(*sample);
                }
            }
            for (coordinate, global) in speaker_mean.iter_mut().zip(&mut mean) {
                *coordinate /= clips.len() as f64;
                *global += *coordinate / speakers.len() as f64;
            }
            for clip in clips {
                for dimension in 0..DIMENSIONS {
                    within[dimension] +=
                        (f64::from(clip[dimension]) - speaker_mean[dimension]).powi(2);
                }
            }
            within_degrees += clips.len() - 1;
            inverse_clip_count += 1.0 / clips.len() as f64 / speakers.len() as f64;
            speaker_means.push(speaker_mean);
        }
        for variance in &mut within {
            *variance /= within_degrees as f64;
        }
        let mut between = [0.0; DIMENSIONS];
        for speaker_mean in &speaker_means {
            for dimension in 0..DIMENSIONS {
                between[dimension] += (speaker_mean[dimension] - mean[dimension]).powi(2)
                    / (speakers.len() - 1) as f64;
            }
        }
        for dimension in 0..DIMENSIONS {
            between[dimension] -= within[dimension] * inverse_clip_count;
        }
        let within_target = within.iter().sum::<f64>() / DIMENSIONS as f64;
        let between_target = (between.iter().sum::<f64>() / DIMENSIONS as f64).max(0.0);
        let variance_floor = ((within_target + between_target) * 1e-3).max(1e-8);
        let mut backend = Self {
            mean,
            cross_coefficients: [0.0; DIMENSIONS],
            square_coefficients: [0.0; DIMENSIONS],
            likelihood_constant: 0.0,
            cohort: speaker_means,
        };
        for dimension in 0..DIMENSIONS {
            let within_variance = ((1.0 - COVARIANCE_SHRINKAGE) * within[dimension]
                + COVARIANCE_SHRINKAGE * within_target)
                .max(variance_floor);
            let between_variance = ((1.0 - COVARIANCE_SHRINKAGE) * between[dimension]
                + COVARIANCE_SHRINKAGE * between_target)
                .max(0.0);
            let total_variance = within_variance + between_variance;
            let determinant = within_variance * (within_variance + 2.0 * between_variance);
            backend.cross_coefficients[dimension] = between_variance / determinant;
            backend.square_coefficients[dimension] =
                -0.5 * (between_variance / total_variance) * (between_variance / determinant);
            backend.likelihood_constant += 0.5 * (2.0 * total_variance.ln() - determinant.ln());
        }
        for centroid in &mut backend.cohort {
            let norm = centroid
                .iter()
                .map(|coordinate| coordinate * coordinate)
                .sum::<f64>()
                .sqrt();
            if norm > 0.0 {
                for coordinate in centroid {
                    *coordinate /= norm;
                }
            }
        }
        backend
    }

    pub fn prepare<'a>(&self, vector: &'a [f32]) -> Prepared<'a> {
        assert_eq!(vector.len(), DIMENSIONS);
        let mut top = [f64::NEG_INFINITY; COHORT_SIZE];
        for centroid in &self.cohort {
            let score = centroid
                .iter()
                .zip(vector)
                .map(|(coordinate, &value)| coordinate * f64::from(value))
                .sum();
            insert_top(&mut top, score);
        }
        let cohort = &top[..self.cohort.len().min(COHORT_SIZE)];
        let mean = cohort.iter().sum::<f64>() / cohort.len() as f64;
        let deviation = (cohort
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / cohort.len() as f64)
            .sqrt()
            .max(NORMALIZATION_DEVIATION_FLOOR);
        Prepared {
            vector,
            mean,
            deviation,
        }
    }

    pub fn scores(&self, left: Prepared<'_>, right: Prepared<'_>) -> [f32; 3] {
        let mut pair_score = 0.0;
        let mut likelihood = self.likelihood_constant;
        for dimension in 0..DIMENSIONS {
            let left_value = f64::from(left.vector[dimension]);
            let right_value = f64::from(right.vector[dimension]);
            pair_score += left_value * right_value;
            let left_centered = left_value - self.mean[dimension];
            let right_centered = right_value - self.mean[dimension];
            likelihood += self.cross_coefficients[dimension] * (left_centered * right_centered)
                + self.square_coefficients[dimension]
                    * (left_centered * left_centered + right_centered * right_centered);
        }
        let normalized = 0.5 * (left.normalize(pair_score) + right.normalize(pair_score));
        [pair_score as f32, normalized as f32, likelihood as f32]
    }
}

pub use voice_turns::benchmark::calibration::cosine;

fn insert_top(top: &mut [f64; COHORT_SIZE], score: f64) {
    if score <= top[COHORT_SIZE - 1] {
        return;
    }
    let mut position = COHORT_SIZE - 1;
    while position > 0 && score > top[position - 1] {
        top[position] = top[position - 1];
        position -= 1;
    }
    top[position] = score;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedding(angle: f32) -> Vec<f32> {
        let mut embedding = vec![0.0; 256];
        embedding[0] = angle.cos();
        embedding[1] = angle.sin();
        embedding
    }

    fn background() -> Vec<Vec<Vec<f32>>> {
        (0..40)
            .map(|speaker| {
                (0..6)
                    .map(|clip| embedding(speaker as f32 * 0.157 + (clip as f32 - 2.5) * 0.012))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn matching_identity_scores_above_different_identity() {
        let backend = Backend::fit(&background());
        let reference = embedding(0.7);
        let reference = backend.prepare(&reference);
        let matching = backend.scores(reference, backend.prepare(&embedding(0.72)));
        let different = backend.scores(reference, backend.prepare(&embedding(2.1)));
        for (matching, different) in matching.into_iter().zip(different) {
            assert!(matching > different, "{matching} <= {different}");
        }
        assert!((matching[0] - 0.02_f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn likelihood_matches_joint_gaussian_density_ratio() {
        let speakers = background();
        let backend = Backend::fit(&speakers);
        let left = embedding(0.3);
        let right = embedding(0.33);
        let mut expected = 0.0;
        for dimension in 0..DIMENSIONS {
            let cross = backend.cross_coefficients[dimension];
            let square = backend.square_coefficients[dimension];
            if cross == 0.0 {
                continue;
            }
            let correlation = -2.0 * square / cross;
            let total = correlation / (cross * (1.0 - correlation * correlation));
            let between = correlation * total;
            let determinant = total * total - between * between;
            let left_centered = f64::from(left[dimension]) - backend.mean[dimension];
            let right_centered = f64::from(right[dimension]) - backend.mean[dimension];
            let sum_squares = left_centered.powi(2) + right_centered.powi(2);
            let same = -0.5 * determinant.ln()
                - 0.5 * (total * sum_squares - 2.0 * between * left_centered * right_centered)
                    / determinant;
            let different = -total.ln() - 0.5 * sum_squares / total;
            expected += same - different;
        }
        assert!(
            (backend.scores(backend.prepare(&left), backend.prepare(&right))[2] as f64 - expected)
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn scoring_is_symmetric() {
        let backend = Backend::fit(&background());
        let left = embedding(0.3);
        let right = embedding(1.7);
        let left = backend.prepare(&left);
        let right = backend.prepare(&right);
        assert_eq!(backend.scores(left, right), backend.scores(right, left));
    }

    #[test]
    fn identical_and_nearly_identical_backgrounds_remain_finite() {
        for perturbation in [0.0, 1e-8] {
            let speakers = (0..40)
                .map(|speaker| {
                    (0..6)
                        .map(|clip| embedding((speaker + clip) as f32 * perturbation))
                        .collect()
                })
                .collect::<Vec<_>>();
            let backend = Backend::fit(&speakers);
            for angle in [0.0, 1e-8, 1.0] {
                assert!(
                    backend
                        .scores(
                            backend.prepare(&embedding(0.0)),
                            backend.prepare(&embedding(angle))
                        )
                        .into_iter()
                        .all(f32::is_finite)
                );
            }
        }
    }

    #[test]
    fn adaptive_normalization_uses_each_sides_top_ten_speakers() {
        let speakers = background();
        let backend = Backend::fit(&speakers);
        let left = embedding(0.3);
        let right = embedding(1.7);
        let pair_score = cosine(&left, &right) as f64;
        let mut expected = 0.0;
        for side in [&left, &right] {
            let mut cohort_scores = speakers
                .iter()
                .map(|clips| {
                    let mut centroid = vec![0.0; 256];
                    for clip in clips {
                        for (coordinate, sample) in centroid.iter_mut().zip(clip) {
                            *coordinate += *sample as f64;
                        }
                    }
                    let norm = centroid
                        .iter()
                        .map(|value| value * value)
                        .sum::<f64>()
                        .sqrt();
                    centroid
                        .iter()
                        .zip(side)
                        .map(|(coordinate, sample)| coordinate / norm * *sample as f64)
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            cohort_scores.sort_by(|left, right| right.total_cmp(left));
            let selected = &cohort_scores[..10];
            let mean = selected.iter().sum::<f64>() / 10.0;
            let deviation = (selected
                .iter()
                .map(|score| (score - mean).powi(2))
                .sum::<f64>()
                / 10.0)
                .sqrt()
                .max(0.01);
            expected += 0.5 * (pair_score - mean) / deviation;
        }
        assert!(
            (backend.scores(backend.prepare(&left), backend.prepare(&right))[1] as f64 - expected)
                .abs()
                < 1e-4
        );
    }
}
