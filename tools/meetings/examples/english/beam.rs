//! For each prefix, each frame scores the top 32 nonblank labels, that prefix's last label, and blank before retaining `width` prefixes.
/// Returns the best retained CTC prefix's highest-probability frame alignment.
pub fn decode(log_probs: &[f32], width: usize) -> Vec<usize> {
    decode_alphabet(log_probs, width, 1025, 1024)
}

const ROOT: usize = usize::MAX;
const LABEL_SHORTLIST: usize = 32;

#[derive(Clone, Copy)]
struct Ending {
    probability: f64,
    alignment_probability: f64,
    trace: usize,
}

impl Ending {
    const IMPOSSIBLE: Self = Self {
        probability: f64::NEG_INFINITY,
        alignment_probability: f64::NEG_INFINITY,
        trace: ROOT,
    };

    fn merge(&mut self, source: Self, emission: f64) {
        self.probability = log_add(self.probability, source.probability + emission);
        let alignment_probability = source.alignment_probability + emission;
        if alignment_probability > self.alignment_probability {
            self.alignment_probability = alignment_probability;
            self.trace = source.trace;
        }
    }

    fn combined(self, other: Self) -> Self {
        Self {
            probability: log_add(self.probability, other.probability),
            ..if self.alignment_probability >= other.alignment_probability {
                self
            } else {
                other
            }
        }
    }
}

struct Prefix {
    identifier: usize,
    key: (usize, usize),
    blank: Ending,
    nonblank: Ending,
    probability: f64,
}

impl Prefix {
    fn empty(key: (usize, usize)) -> Self {
        Self {
            identifier: ROOT,
            key,
            blank: Ending::IMPOSSIBLE,
            nonblank: Ending::IMPOSSIBLE,
            probability: f64::NEG_INFINITY,
        }
    }
}

struct Trace {
    previous: usize,
    label: usize,
}

fn log_add(left: f64, right: f64) -> f64 {
    if left == f64::NEG_INFINITY {
        return right;
    }
    if right == f64::NEG_INFINITY {
        return left;
    }
    let maximum = left.max(right);
    maximum + (-(left - right).abs()).exp().ln_1p()
}

fn candidate_index(
    key: (usize, usize),
    candidates: &mut Vec<Prefix>,
    indices: &mut std::collections::HashMap<(usize, usize), usize>,
) -> usize {
    *indices.entry(key).or_insert_with(|| {
        let index = candidates.len();
        candidates.push(Prefix::empty(key));
        index
    })
}

fn decode_alphabet(log_probs: &[f32], width: usize, alphabet: usize, blank: usize) -> Vec<usize> {
    assert!(width > 0);
    assert!(blank < alphabet);
    assert_eq!(log_probs.len() % alphabet, 0);
    let mut beam = vec![Prefix {
        identifier: 0,
        key: (ROOT, blank),
        blank: Ending {
            probability: 0.0,
            alignment_probability: 0.0,
            trace: ROOT,
        },
        nonblank: Ending::IMPOSSIBLE,
        probability: 0.0,
    }];
    let mut prefixes = std::collections::HashMap::from([((ROOT, blank), 0)]);
    let mut traces = Vec::<Trace>::new();
    let mut labels: Vec<_> = (0..alphabet).filter(|label| *label != blank).collect();
    let shortlist_length = labels.len().min(LABEL_SHORTLIST);
    let mut candidates = Vec::new();
    let mut indices = std::collections::HashMap::new();

    for frame in log_probs.chunks_exact(alphabet) {
        if labels.len() > shortlist_length {
            labels.select_nth_unstable_by(shortlist_length, |left, right| {
                frame[*right].total_cmp(&frame[*left]).then(left.cmp(right))
            });
        }
        labels[..shortlist_length].sort_unstable();
        candidates.clear();
        indices.clear();

        for prefix in &beam {
            let combined = prefix.blank.combined(prefix.nonblank);
            let current = candidate_index(prefix.key, &mut candidates, &mut indices);
            candidates[current]
                .blank
                .merge(combined, f64::from(frame[blank]));
            let last_label = prefix.key.1;
            if prefix.identifier != 0 {
                candidates[current]
                    .nonblank
                    .merge(prefix.nonblank, f64::from(frame[last_label]));
            }
            let repeated_outside_shortlist = (prefix.identifier != 0
                && labels[..shortlist_length]
                    .binary_search(&last_label)
                    .is_err())
            .then_some(last_label);
            for label in labels[..shortlist_length]
                .iter()
                .copied()
                .chain(repeated_outside_shortlist)
            {
                let emission = f64::from(frame[label]);
                if !emission.is_finite() {
                    continue;
                }
                let source = if label == last_label && prefix.identifier != 0 {
                    prefix.blank
                } else {
                    combined
                };
                if !source.probability.is_finite() {
                    continue;
                }
                let extension =
                    candidate_index((prefix.identifier, label), &mut candidates, &mut indices);
                candidates[extension].nonblank.merge(source, emission);
            }
        }
        for candidate in &mut candidates {
            candidate.probability =
                log_add(candidate.blank.probability, candidate.nonblank.probability);
        }
        candidates.retain(|candidate| candidate.probability.is_finite());
        let rank = |left: &Prefix, right: &Prefix| {
            right
                .probability
                .total_cmp(&left.probability)
                .then(left.key.cmp(&right.key))
        };
        if candidates.len() > width {
            candidates.select_nth_unstable_by(width, rank);
            candidates.truncate(width);
        }
        candidates.sort_unstable_by(rank);
        for candidate in &mut candidates {
            let next_identifier = prefixes.len();
            candidate.identifier = *prefixes.entry(candidate.key).or_insert(next_identifier);
            for (ending, label) in [
                (&mut candidate.blank, blank),
                (&mut candidate.nonblank, candidate.key.1),
            ] {
                if ending.alignment_probability.is_finite() {
                    let trace = traces.len();
                    traces.push(Trace {
                        previous: ending.trace,
                        label,
                    });
                    ending.trace = trace;
                }
            }
        }
        core::mem::swap(&mut beam, &mut candidates);
    }

    let best = beam[0].blank.combined(beam[0].nonblank);
    let mut alignment = Vec::with_capacity(log_probs.len() / alphabet);
    let mut trace = best.trace;
    while trace != ROOT {
        let node = &traces[trace];
        alignment.push(node.label);
        trace = node.previous;
    }
    alignment.reverse();
    alignment
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collapse(path: &[usize], blank: usize) -> Vec<usize> {
        path.iter()
            .copied()
            .enumerate()
            .filter_map(|(index, label)| {
                (label != blank && (index == 0 || path[index - 1] != label)).then_some(label)
            })
            .collect()
    }

    fn exhaustive(probabilities: &[f32], alphabet: usize, blank: usize) -> (Vec<usize>, f64) {
        let frames = probabilities.len() / alphabet;
        let mut totals = std::collections::BTreeMap::<Vec<usize>, (f64, f64)>::new();
        for mut encoded in 0..alphabet.pow(u32::try_from(frames).unwrap()) {
            let mut path = Vec::with_capacity(frames);
            let mut probability = 1.0;
            for frame in 0..frames {
                let label = encoded % alphabet;
                encoded /= alphabet;
                path.push(label);
                probability *= f64::from(probabilities[frame * alphabet + label]);
            }
            let entry = totals.entry(collapse(&path, blank)).or_insert((0.0, 0.0));
            entry.0 += probability;
            entry.1 = entry.1.max(probability);
        }
        let (prefix, (_, alignment)) = totals
            .into_iter()
            .max_by(|left, right| left.1.0.total_cmp(&right.1.0))
            .unwrap();
        (prefix, alignment)
    }

    fn assert_exhaustive(probabilities: &[f32], alphabet: usize, blank: usize) {
        let logarithms: Vec<_> = probabilities
            .iter()
            .map(|probability| probability.ln())
            .collect();
        let alignment = decode_alphabet(&logarithms, 256, alphabet, blank);
        let (expected, best_alignment) = exhaustive(probabilities, alphabet, blank);
        assert_eq!(alignment.len(), probabilities.len() / alphabet);
        assert_eq!(collapse(&alignment, blank), expected);
        let actual_alignment: f64 = alignment
            .iter()
            .enumerate()
            .map(|(frame, label)| f64::from(probabilities[frame * alphabet + label]))
            .product();
        assert!((actual_alignment - best_alignment).abs() < 1e-7);
    }

    #[test]
    fn repeated_token_requires_blank() {
        let probabilities = [0.98, 0.01, 0.01, 0.01, 0.01, 0.98, 0.98, 0.01, 0.01];
        assert_exhaustive(&probabilities, 3, 2);
        let logarithms: Vec<_> = probabilities
            .iter()
            .map(|probability| probability.ln())
            .collect();
        assert_eq!(decode_alphabet(&logarithms, 8, 3, 2), [0, 2, 0]);
    }

    #[test]
    fn prefix_posterior_beats_frame_argmax() {
        let probabilities = [0.40, 0.60, 0.40, 0.60];
        assert_exhaustive(&probabilities, 2, 1);
        let logarithms: Vec<_> = probabilities
            .iter()
            .map(|probability| probability.ln())
            .collect();
        assert_eq!(collapse(&decode_alphabet(&logarithms, 8, 2, 1), 1), [0]);
    }

    #[test]
    fn repeated_emissions_preserve_frame_alignment() {
        let probabilities = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3];
        assert_exhaustive(&probabilities, 2, 1);
        let logarithms: Vec<_> = probabilities
            .iter()
            .map(|probability| probability.ln())
            .collect();
        assert_eq!(decode_alphabet(&logarithms, 8, 2, 1), [0, 0, 0]);
    }

    #[test]
    fn tiny_distributions_match_exhaustive_paths() {
        for seed in 1_u32..=80 {
            let mut state = seed;
            let mut probabilities = Vec::new();
            for _ in 0..5 {
                let mut frame = [0.0_f32; 3];
                for probability in &mut frame {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *probability = f32::from(u16::try_from(state % 100 + 1).unwrap());
                }
                let total: f32 = frame.iter().sum();
                probabilities.extend(frame.map(|probability| probability / total));
            }
            assert_exhaustive(&probabilities, 3, 2);
        }
    }

    #[test]
    fn last_label_outside_shortlist_keeps_continuation() {
        let alphabet = 34;
        let blank = 33;
        let mut probabilities = vec![0.0_f32; alphabet * 2];
        probabilities[0] = 0.4995;
        probabilities[blank] = 0.5005;
        probabilities[alphabet..alphabet + blank].fill(0.519 / 32.0);
        probabilities[alphabet] = 0.001;
        probabilities[alphabet + blank] = 0.48;
        let logarithms: Vec<_> = probabilities
            .iter()
            .map(|probability| probability.ln())
            .collect();
        assert_eq!(
            decode_alphabet(&logarithms, 32, alphabet, blank),
            [0, blank]
        );
    }

    #[test]
    fn production_alphabet_retains_alignment_at_supported_widths() {
        let frames = 512;
        let mut logarithms = vec![(0.001_f32 / 1024.0).ln(); frames * 1025];
        let expected: Vec<_> = (0..frames).map(|frame| frame / 32).collect();
        for (frame, label) in expected.iter().enumerate() {
            logarithms[frame * 1025 + label] = 0.999_f32.ln();
        }
        for width in [8, 32] {
            assert_eq!(decode(&logarithms, width), expected);
        }
    }

    #[test]
    fn empty_audio_has_empty_alignment() {
        assert!(decode(&[], 8).is_empty());
    }
}
