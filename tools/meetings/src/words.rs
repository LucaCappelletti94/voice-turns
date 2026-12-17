#[derive(Clone, Copy, Default, serde::Serialize, derive_more::AddAssign)]
pub struct Counts {
    pub reference_words: u64,
    pub substitutions: u64,
    pub deletions: u64,
    pub insertions: u64,
    pub matched_words: u64,
    pub timed_words: u64,
    pub start_error_samples: u64,
    pub end_error_samples: u64,
    pub enrolled_reference_words: u64,
    pub enrolled_matched_words: u64,
    pub correctly_attributed_words: u64,
}

pub fn normalize(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .filter(|character| character.is_alphanumeric())
        .collect()
}

#[derive(Clone, Copy)]
enum Step {
    Pair,
    Delete,
    Insert,
}

pub fn score(
    reference: &[crate::Reference],
    words: &[voice_turns::Word],
    enrolled: &[String],
) -> Counts {
    let references: Vec<_> = reference
        .iter()
        .map(|reference| (reference, normalize(&reference.text)))
        .filter(|(_, text)| !text.is_empty())
        .collect();
    let hypotheses: Vec<_> = words
        .iter()
        .map(|word| (word, normalize(&word.text)))
        .filter(|(_, text)| !text.is_empty())
        .collect();
    let width = hypotheses.len() + 1;
    let mut steps = vec![Step::Insert; (references.len() + 1) * width];
    let mut previous: Vec<_> = (0..width).map(|edits| (edits, 0u128)).collect();
    let mut current = vec![(0, 0u128); width];
    for (reference_index, (reference, reference_text)) in references.iter().enumerate() {
        let row = reference_index + 1;
        current[0] = (row, 0);
        steps[row * width] = Step::Delete;
        for (hypothesis_index, (word, word_text)) in hypotheses.iter().enumerate() {
            let column = hypothesis_index + 1;
            let distance = u128::from(reference.start.abs_diff(word.start))
                + u128::from(reference.end.abs_diff(word.end));
            let pair = (
                previous[column - 1].0 + usize::from(reference_text != word_text),
                previous[column - 1].1 + distance,
            );
            let deletion = (previous[column].0 + 1, previous[column].1);
            let insertion = (current[column - 1].0 + 1, current[column - 1].1);
            let (cost, step) = [
                (pair, Step::Pair),
                (deletion, Step::Delete),
                (insertion, Step::Insert),
            ]
            .into_iter()
            .min_by_key(|(cost, _)| *cost)
            .unwrap();
            current[column] = cost;
            steps[row * width + column] = step;
        }
        std::mem::swap(&mut previous, &mut current);
    }

    let mut counts = Counts::default();
    for (reference, _) in &references {
        counts.reference_words += 1;
        counts.enrolled_reference_words += u64::from(enrolled.contains(&reference.speaker));
    }
    let mut row = references.len();
    let mut column = hypotheses.len();
    while row != 0 || column != 0 {
        match steps[row * width + column] {
            Step::Delete => {
                counts.deletions += 1;
                row -= 1;
            }
            Step::Insert => {
                counts.insertions += 1;
                column -= 1;
            }
            Step::Pair => {
                row -= 1;
                column -= 1;
                let (reference, reference_text) = &references[row];
                let (word, word_text) = &hypotheses[column];
                if reference_text != word_text {
                    counts.substitutions += 1;
                    continue;
                }
                counts.matched_words += 1;
                let start_error = reference.start.abs_diff(word.start);
                let end_error = reference.end.abs_diff(word.end);
                counts.start_error_samples += start_error;
                counts.end_error_samples += end_error;
                counts.timed_words += u64::from(start_error <= 3_200 && end_error <= 3_200);
                if enrolled.contains(&reference.speaker) {
                    counts.enrolled_matched_words += 1;
                    counts.correctly_attributed_words += u64::from(matches!(
                        &word.speaker,
                        voice_turns::Speaker::Known(name) if name == &reference.speaker
                    ));
                }
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_turns::{Speaker, Word};

    fn reference(text: &str, start: u64, speaker: &str) -> crate::Reference {
        crate::Reference {
            start,
            end: start + 1_600,
            speaker: speaker.into(),
            text: text.into(),
        }
    }

    fn word(text: &str, start: u64, speaker: Speaker) -> Word {
        Word {
            start,
            end: start + 1_600,
            text: text.into(),
            speaker,
        }
    }

    #[test]
    fn normalizes_unicode_and_punctuation() {
        assert_eq!(normalize("Don't!"), "dont");
        assert_eq!(normalize("ÉTÉ-42"), "été42");
        assert_eq!(normalize("…?!"), "");
        assert_eq!(normalize("İ"), "i");
    }

    #[test]
    fn counts_edits_and_skips_empty_tokens() {
        let references = [
            reference("one", 0, "alice"),
            reference("two", 2_000, "alice"),
            reference("three", 4_000, "alice"),
            reference("!!!", 6_000, "alice"),
        ];
        let hypotheses = [
            word("ONE!", 0, Speaker::Unknown),
            word("other", 2_000, Speaker::Unknown),
        ];
        let counts = score(&references, &hypotheses, &[]);
        assert_eq!(counts.reference_words, 3);
        assert_eq!(
            (counts.substitutions, counts.deletions, counts.insertions),
            (1, 1, 0)
        );
        assert_eq!(counts.matched_words, 1);
        let counts = score(
            &references[..1],
            &[
                word("one", 0, Speaker::Unknown),
                word("extra", 2_000, Speaker::Unknown),
                word("!", 3_000, Speaker::Unknown),
            ],
            &[],
        );
        assert_eq!(
            (counts.substitutions, counts.deletions, counts.insertions),
            (0, 0, 1)
        );
    }

    #[test]
    fn measures_boundaries_and_enrolled_attribution() {
        let references = [
            reference("one", 0, "alice"),
            reference("two", 10_000, "alice"),
            reference("three", 20_000, "bob"),
            reference("four", 30_000, "alice"),
        ];
        let hypotheses = [
            word("one", 3_200, Speaker::Known("alice".into())),
            word("two", 13_201, Speaker::Known("bob".into())),
            word("three", 20_000, Speaker::Known("bob".into())),
        ];
        let counts = score(&references, &hypotheses, &["alice".into()]);
        assert_eq!(counts.matched_words, 3);
        assert_eq!(counts.timed_words, 2);
        assert_eq!(counts.start_error_samples, 6_401);
        assert_eq!(counts.end_error_samples, 6_401);
        assert_eq!(counts.enrolled_reference_words, 3);
        assert_eq!(counts.enrolled_matched_words, 2);
        assert_eq!(counts.correctly_attributed_words, 1);
    }

    #[test]
    fn aligns_repeated_words_to_nearby_times() {
        let references = [
            reference("yes", 0, "alice"),
            reference("yes", 16_000, "bob"),
        ];
        let hypotheses = [word("yes", 0, Speaker::Known("alice".into()))];
        let counts = score(&references, &hypotheses, &["alice".into(), "bob".into()]);
        assert_eq!(counts.deletions, 1);
        assert_eq!(counts.start_error_samples, 0);
        assert_eq!(counts.correctly_attributed_words, 1);
        let counts = score(
            &references[..1],
            &[
                word("yes", 0, Speaker::Unknown),
                word("yes", 16_000, Speaker::Unknown),
            ],
            &[],
        );
        assert_eq!(counts.insertions, 1);
        assert_eq!(counts.start_error_samples, 0);
    }

    #[test]
    fn handles_empty_sequences_and_unrecognized_speakers() {
        let references = [reference("one", 0, "alice")];
        let counts = score(&references, &[], &["alice".into()]);
        assert_eq!((counts.deletions, counts.enrolled_reference_words), (1, 1));
        let hypotheses = [word("one", 0, Speaker::Unknown)];
        assert_eq!(score(&[], &hypotheses, &[]).insertions, 1);
        assert_eq!(
            score(&references, &hypotheses, &["alice".into()]).correctly_attributed_words,
            0
        );
        assert_eq!(score(&[], &[], &[]).reference_words, 0);
    }
}
