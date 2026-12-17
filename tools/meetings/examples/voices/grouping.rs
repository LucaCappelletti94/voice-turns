pub struct Segment<'a> {
    pub start: u64,
    pub end: u64,
    pub vector: Option<&'a [f32]>,
}

const TEMPORAL_COSINE: f64 = 0.50;
const MAXIMUM_GAP: u64 = 8_000;
const HISTORY_SAMPLES: u64 = 48_000;

fn normalized(turn: &Segment<'_>) -> Option<Vec<f32>> {
    let vector = turn.vector?;
    if turn.end <= turn.start || vector.is_empty() || vector.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let norm = vector
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return None;
    }
    Some(
        vector
            .iter()
            .map(|&value| (f64::from(value) / norm) as f32)
            .collect(),
    )
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    if left.len() != right.len() {
        return f64::NEG_INFINITY;
    }
    left.iter()
        .zip(right)
        .map(|(&left, &right)| f64::from(left) * f64::from(right))
        .sum()
}

/// Fuses compatible preceding speech within three seconds, stopping at evidence barriers.
pub fn temporal(turns: &[Segment<'_>]) -> Vec<Option<Vec<f32>>> {
    let vectors: Vec<_> = turns.iter().map(normalized).collect();
    turns
        .iter()
        .enumerate()
        .map(|(index, turn)| {
            let current = vectors[index].as_deref()?;
            let duration = (turn.end - turn.start) as f64;
            let mut fused: Vec<f64> = current
                .iter()
                .map(|&value| f64::from(value) * duration)
                .collect();
            let history_start = turn.start.saturating_sub(HISTORY_SAMPLES);
            let mut following_start = turn.start;
            let mut following_vector = current;
            for previous_index in (0..index).rev() {
                let previous = &turns[previous_index];
                if previous.end <= history_start
                    || previous.end > following_start
                    || following_start - previous.end > MAXIMUM_GAP
                {
                    break;
                }
                let Some(previous_vector) = vectors[previous_index].as_deref() else {
                    break;
                };
                if cosine(current, previous_vector) < TEMPORAL_COSINE
                    || cosine(following_vector, previous_vector) < TEMPORAL_COSINE
                {
                    break;
                }
                let duration = (previous.end - previous.start.max(history_start)) as f64;
                for (value, &previous_value) in fused.iter_mut().zip(previous_vector) {
                    *value += f64::from(previous_value) * duration;
                }
                following_start = previous.start;
                following_vector = previous_vector;
            }
            let norm = fused.iter().map(|value| value * value).sum::<f64>().sqrt();
            Some(
                fused
                    .into_iter()
                    .map(|value| (value / norm) as f32)
                    .collect(),
            )
        })
        .collect()
}

/// Uses complete linkage so every pair in a group must clear the cutoff.
pub fn cluster(turns: &[Segment<'_>], cutoff: f64) -> Vec<Option<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let vectors: Vec<_> = turns.iter().map(normalized).collect();
    let count = turns.len();
    let mut similarities = vec![f64::NEG_INFINITY; count * count];
    let mut candidates = BinaryHeap::new();
    let mut active: Vec<_> = vectors.iter().map(Option::is_some).collect();
    let mut generations = vec![0_usize; count];
    let mut parents: Vec<_> = (0..count).collect();
    for left in 0..count {
        let Some(left_vector) = vectors[left].as_deref() else {
            continue;
        };
        for right in left + 1..count {
            let Some(right_vector) = vectors[right].as_deref() else {
                continue;
            };
            let similarity = cosine(left_vector, right_vector);
            similarities[left * count + right] = similarity;
            similarities[right * count + left] = similarity;
            if similarity >= cutoff {
                candidates.push((similarity.to_bits(), Reverse(left), Reverse(right), 0, 0));
            }
        }
    }
    while let Some((_, Reverse(left), Reverse(right), left_generation, right_generation)) =
        candidates.pop()
    {
        if !active[left]
            || !active[right]
            || generations[left] != left_generation
            || generations[right] != right_generation
        {
            continue;
        }
        active[right] = false;
        parents[right] = left;
        generations[left] += 1;
        for other in 0..count {
            if other == left || !active[other] {
                continue;
            }
            let similarity =
                similarities[left * count + other].min(similarities[right * count + other]);
            similarities[left * count + other] = similarity;
            similarities[other * count + left] = similarity;
            if similarity >= cutoff {
                let first = left.min(other);
                let second = left.max(other);
                candidates.push((
                    similarity.to_bits(),
                    Reverse(first),
                    Reverse(second),
                    generations[first],
                    generations[second],
                ));
            }
        }
    }
    let mut labels = vec![None; count];
    let mut next_label = 0;
    (0..count)
        .map(|index| {
            vectors[index].as_ref()?;
            let mut root = index;
            while parents[root] != root {
                root = parents[root];
            }
            let label = *labels[root].get_or_insert_with(|| {
                let label = next_label;
                next_label += 1;
                label
            });
            Some(label)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(start: u64, end: u64, vector: Option<&[f32]>) -> Segment<'_> {
        Segment { start, end, vector }
    }

    fn assert_vector(actual: Option<&[f32]>, expected: &[f32]) {
        let actual = actual.unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 0.00001,
                "{actual} != {expected}"
            );
        }
    }

    #[test]
    fn temporal_weights_duration_and_normalizes_input() {
        let turns = [
            segment(0, 16_000, Some(&[2.0, 0.0])),
            segment(16_000, 48_000, Some(&[0.8, 0.6])),
        ];
        let output = temporal(&turns);
        assert_vector(output[0].as_deref(), &[1.0, 0.0]);
        let norm = (2.6_f32 * 2.6 + 1.2 * 1.2).sqrt();
        assert_vector(output[1].as_deref(), &[2.6 / norm, 1.2 / norm]);
    }

    #[test]
    fn temporal_stops_at_missing_changed_or_distant_speech() {
        for barrier in [None, Some(&[0.0, 1.0][..])] {
            let turns = [
                segment(0, 16_000, Some(&[0.8, 0.6])),
                segment(16_000, 32_000, barrier),
                segment(32_000, 48_000, Some(&[1.0, 0.0])),
            ];
            let output = temporal(&turns);
            assert_vector(output[2].as_deref(), &[1.0, 0.0]);
            assert_eq!(output[1].is_none(), barrier.is_none());
        }
        let turns = [
            segment(0, 16_000, Some(&[0.8, 0.6])),
            segment(24_001, 40_001, Some(&[1.0, 0.0])),
        ];
        assert_vector(temporal(&turns)[1].as_deref(), &[1.0, 0.0]);
    }

    #[test]
    fn temporal_limits_history_and_is_causal() {
        let turns = [
            segment(0, 16_000, Some(&[0.8, 0.6])),
            segment(16_000, 64_000, Some(&[1.0, 0.0])),
            segment(64_000, 80_000, Some(&[1.0, 0.0])),
        ];
        let output = temporal(&turns);
        assert_vector(output[2].as_deref(), &[1.0, 0.0]);
        assert_eq!(output[..2], temporal(&turns[..2]));
    }

    #[test]
    fn clustering_recognizes_recurrence_across_other_speakers_and_gaps() {
        let turns = [
            segment(0, 16_000, Some(&[1.0, 0.0])),
            segment(16_000, 32_000, Some(&[0.0, 1.0])),
            segment(32_000, 48_000, None),
            segment(1_000_000, 1_016_000, Some(&[2.0, 0.1])),
            segment(1_016_000, 1_032_000, Some(&[0.1, 2.0])),
        ];
        assert_eq!(
            cluster(&turns, 0.55),
            vec![Some(0), Some(1), None, Some(0), Some(1)]
        );
    }

    #[test]
    fn moderate_similarity_can_connect_recurring_voices_without_fusing_unrelated_turns() {
        let turns = [
            segment(0, 16_000, Some(&[1.0, 0.0])),
            segment(16_000, 32_000, Some(&[0.6, 0.8])),
            segment(32_000, 48_000, Some(&[-1.0, 0.0])),
        ];
        let labels = cluster(&turns, 0.55);
        assert_eq!(labels, [Some(0), Some(0), Some(1)]);
        assert_ne!(cluster(&turns, 0.85)[0], cluster(&turns, 0.85)[1]);
        assert_vector(temporal(&turns)[1].as_deref(), &[0.8944272, 0.4472136]);
    }

    #[test]
    fn clustering_does_not_chain_gradual_speaker_changes() {
        let turns = [
            segment(0, 16_000, Some(&[1.0, 0.0])),
            segment(16_000, 32_000, Some(&[0.8660254, 0.5])),
            segment(32_000, 48_000, Some(&[0.5, 0.8660254])),
        ];
        let labels = cluster(&turns, 0.55);
        assert_ne!(labels[0], labels[2]);
        assert!(labels[1] == labels[0] || labels[1] == labels[2]);
    }

    #[test]
    fn invalid_evidence_stays_missing_and_dimensions_stay_separate() {
        let turns = [
            segment(0, 1, Some(&[0.0, 0.0])),
            segment(1, 2, Some(&[f32::NAN, 1.0])),
            segment(2, 3, Some(&[])),
            segment(3, 3, Some(&[1.0, 0.0])),
            segment(3, 4, Some(&[1.0, 0.0])),
            segment(4, 5, Some(&[1.0])),
        ];
        assert_eq!(
            cluster(&turns, 0.55),
            vec![None, None, None, None, Some(0), Some(1)]
        );
        let output = temporal(&turns);
        assert!(output[..4].iter().all(Option::is_none));
        assert_vector(output[4].as_deref(), &[1.0, 0.0]);
        assert_vector(output[5].as_deref(), &[1.0]);
        assert!(temporal(&[]).is_empty());
        assert!(cluster(&[], 0.55).is_empty());
    }
}
