pub use voice_turns::benchmark::calibration::{Evidence, Model, OVERLAP, QUALITY, SHORT};
use voice_turns::benchmark::calibration::{FEATURES, dot};

#[derive(Clone, Copy)]
pub struct Example {
    pub evidence: Evidence,
    pub correct: f64,
    pub impostor: f64,
}

/// Class-balanced logistic regression on solo speech durations with ridge regularization.
pub fn fit(examples: &[Example]) -> Model {
    let mut weights = [0.0; FEATURES];
    let rows = examples
        .iter()
        .map(|row| (row.evidence.features(), row.correct, row.impostor))
        .collect::<Vec<_>>();
    for _ in 0..15 {
        let mut gradient = weights.map(|weight| -0.003 * weight);
        let mut hessian = [[0.0; FEATURES]; FEATURES];
        for (index, row) in hessian.iter_mut().enumerate() {
            row[index] = 0.003;
        }
        for (features, correct, impostor) in &rows {
            let prediction = 1.0 / (1.0 + (-dot(&weights, features)).exp());
            let residual = correct - (correct + impostor) * prediction;
            let curvature = (correct + impostor) * prediction * (1.0 - prediction);
            for (index, feature) in features.iter().enumerate() {
                gradient[index] += residual * feature;
                for (other, second) in features.iter().enumerate() {
                    hessian[index][other] += curvature * feature * second;
                }
            }
        }
        for index in 0..FEATURES {
            let divisor = hessian[index][index];
            for column in &mut hessian[index] {
                *column /= divisor;
            }
            gradient[index] /= divisor;
            let pivot = hessian[index];
            for (other, row) in hessian.iter_mut().enumerate() {
                if other == index {
                    continue;
                }
                let factor = row[index];
                for (entry, coefficient) in row.iter_mut().zip(pivot) {
                    *entry -= coefficient * factor;
                }
                gradient[other] -= gradient[index] * factor;
            }
        }
        for (weight, step) in weights.iter_mut().zip(gradient) {
            *weight += step;
        }
        if dot(&gradient, &gradient) < 1e-12 {
            break;
        }
    }
    Model(weights)
}

/// Maximizes correct enrolled fraction minus falsely named withheld fraction.
pub fn cutoff(values: &mut [(f32, f64)]) -> f32 {
    values.sort_unstable_by(|left, right| right.0.total_cmp(&left.0));
    let mut best = 0.0;
    let mut total = 0.0;
    let mut threshold = f32::MAX;
    for group in values.chunk_by(|left, right| left.0 == right.0) {
        total += group.iter().map(|pair| pair.1).sum::<f64>();
        if total > best {
            best = total;
            threshold = group[0].0;
        }
    }
    threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trial(score: f32, seconds: f32, correct: f64, impostor: f64) -> Example {
        Example {
            evidence: Evidence {
                score,
                margin: None,
                seconds,
                quality: 0.6,
                overlap: false,
            },
            correct,
            impostor,
        }
    }

    #[test]
    fn duration_can_distinguish_equal_scores_and_singleton_rosters() {
        let short = trial(0.42, 0.8, 0.0, 0.4);
        let long = trial(0.42, 4.0, 0.4, 0.0);
        let model = fit(&[
            short,
            long,
            trial(0.55, 4.0, 0.5, 0.0),
            trial(0.28, 0.8, 0.0, 0.5),
        ]);
        assert!(model.score(long.evidence) > model.score(short.evidence));
        assert!(long.evidence.penalty(SHORT) == 0.0 && short.evidence.penalty(SHORT) > 0.0);
        assert_eq!(long.evidence.penalty(0), 0.0);
        let weak = Evidence {
            overlap: true,
            quality: 0.05,
            ..short.evidence
        };
        assert!(weak.penalty(QUALITY) > long.evidence.penalty(QUALITY));
        assert!(weak.penalty(OVERLAP) > 0.0 && long.evidence.penalty(OVERLAP) == 0.0);
        assert!(
            (weak.penalty(7) - weak.penalty(SHORT) - weak.penalty(QUALITY) - weak.penalty(OVERLAP))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn threshold_uses_durations_and_never_splits_ties() {
        assert_eq!(
            cutoff(&mut [(0.5, 0.5), (0.4, 0.2), (0.4, -0.4), (0.3, 0.1)]),
            0.5
        );
        assert!(cutoff(&mut [(0.4, -0.6), (0.3, 0.2)]) > 0.4);
    }
}
