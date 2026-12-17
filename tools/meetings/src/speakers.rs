use voice_turns::{Speaker, Turn};

#[derive(Clone, Copy, Default, serde::Serialize, derive_more::AddAssign)]
pub struct Counts {
    pub der_reference: u64,
    pub der_miss: u64,
    pub der_false_alarm: u64,
    pub der_confusion: u64,
    pub enrolled_single: u64,
    pub enrolled_correct: u64,
    pub enrolled_wrong: u64,
    pub enrolled_unknown: u64,
    pub enrolled_ambiguous: u64,
    pub enrolled_overlap: u64,
    pub enrolled_missed: u64,
    pub withheld_single: u64,
    pub withheld_named: u64,
    pub withheld_unknown: u64,
    pub overlap_reference: u64,
    pub overlap_predicted: u64,
    pub overlap_intersection: u64,
    pub speech_reference: u64,
    pub speech_missed: u64,
    pub speech_false_alarm: u64,
}

pub fn score(
    reference: &[crate::Reference],
    turns: &[Turn],
    enrolled: &[String],
    withheld: &str,
) -> Counts {
    let mut speakers: Vec<_> = reference.iter().map(|word| word.speaker.as_str()).collect();
    speakers.sort_unstable();
    speakers.dedup();

    let mut clusters = Vec::new();
    for turn in turns {
        if matches!(turn.speaker, Speaker::Known(_) | Speaker::Unknown)
            && !clusters.contains(&&turn.speaker)
        {
            clusters.push(&turn.speaker);
        }
    }
    let mut intersections = vec![vec![0; speakers.len()]; clusters.len()];
    let mut counts = Counts::default();
    intervals(reference, turns, |duration, index, active| {
        let prediction = index.map(|index| &turns[index].speaker);
        let reference_count = active.len() as u64;
        let cluster =
            prediction.and_then(|speaker| clusters.iter().position(|&value| value == speaker));
        counts.der_reference += reference_count * duration;
        counts.der_miss += reference_count.saturating_sub(u64::from(cluster.is_some())) * duration;
        if let Some(cluster) = cluster {
            if reference_count == 0 {
                counts.der_false_alarm += duration;
            } else {
                counts.der_confusion += duration;
                for speaker in active {
                    intersections[cluster][speakers.binary_search(speaker).unwrap()] += duration;
                }
            }
        }
        if reference_count > 0 {
            counts.speech_reference += duration;
            if prediction.is_none() {
                counts.speech_missed += duration;
            }
        } else if prediction.is_some() {
            counts.speech_false_alarm += duration;
        }
        if reference_count > 1 {
            counts.overlap_reference += duration;
        }
        if prediction == Some(&Speaker::Overlap) {
            counts.overlap_predicted += duration;
            if reference_count > 1 {
                counts.overlap_intersection += duration;
            }
        }
        if let &[speaker] = active {
            if enrolled.iter().any(|name| name == speaker) {
                counts.enrolled_single += duration;
                match prediction {
                    Some(Speaker::Known(name)) if name == speaker => {
                        counts.enrolled_correct += duration
                    }
                    Some(Speaker::Known(_)) => counts.enrolled_wrong += duration,
                    Some(Speaker::Unknown) => counts.enrolled_unknown += duration,
                    Some(Speaker::Ambiguous) => counts.enrolled_ambiguous += duration,
                    Some(Speaker::Overlap) => counts.enrolled_overlap += duration,
                    None => counts.enrolled_missed += duration,
                }
            }
            if speaker == withheld {
                counts.withheld_single += duration;
                match prediction {
                    Some(Speaker::Known(_)) => counts.withheld_named += duration,
                    Some(Speaker::Unknown) => counts.withheld_unknown += duration,
                    _ => {}
                }
            }
        }
    });
    counts.der_confusion -= optimal_assignment(&intersections, speakers.len());
    counts
}

/// Visits spans with constant reference identities and at most one emitted turn.
pub fn intervals(
    reference: &[crate::Reference],
    turns: &[Turn],
    mut visit: impl FnMut(u64, Option<usize>, &[&str]),
) {
    let mut events = Vec::with_capacity(2 * (reference.len() + turns.len()));
    for word in reference.iter().filter(|word| word.start < word.end) {
        events.push((word.start, Some(word.speaker.as_str()), true));
        events.push((word.end, Some(word.speaker.as_str()), false));
    }
    for turn in turns.iter().filter(|turn| turn.start < turn.end) {
        events.push((turn.start, None, true));
        events.push((turn.end, None, false));
    }
    events.sort_unstable_by_key(|event| event.0);
    let mut active = Vec::new();
    let mut multiplicity = Vec::new();
    let mut turn_index = 0;
    for (index, &(start, speaker, begins)) in events.iter().enumerate() {
        if let Some(speaker) = speaker {
            if let Some(position) = active.iter().position(|&name| name == speaker) {
                if begins {
                    multiplicity[position] += 1;
                } else {
                    multiplicity[position] -= 1;
                    if multiplicity[position] == 0 {
                        active.swap_remove(position);
                        multiplicity.swap_remove(position);
                    }
                }
            } else {
                active.push(speaker);
                multiplicity.push(1usize);
            }
        }
        let Some(&(end, _, _)) = events.get(index + 1) else {
            break;
        };
        if end == start {
            continue;
        }
        while turn_index < turns.len() && turns[turn_index].end <= start {
            turn_index += 1;
        }
        let prediction = turns
            .get(turn_index)
            .filter(|turn| turn.start <= start)
            .map(|_| turn_index);
        visit(end - start, prediction, &active);
    }
}

fn optimal_assignment(intersections: &[Vec<u64>], speakers: usize) -> u64 {
    let mut assignments = vec![0; 1 << speakers];
    for cluster in intersections {
        for mask in (0..assignments.len()).rev() {
            for (speaker, &duration) in cluster.iter().enumerate() {
                let bit = 1 << speaker;
                if mask & bit == 0 {
                    assignments[mask | bit] =
                        assignments[mask | bit].max(assignments[mask] + duration);
                }
            }
        }
    }
    assignments.into_iter().max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_turns::{Speaker, Turn};

    fn reference(start: u64, end: u64, speaker: &str) -> crate::Reference {
        crate::Reference {
            start,
            end,
            speaker: speaker.into(),
            text: String::new(),
        }
    }

    fn turn(start: u64, end: u64, speaker: Speaker) -> Turn {
        Turn {
            start,
            end,
            speaker,
            score: None,
        }
    }

    #[test]
    fn global_mapping_preserves_name_errors() {
        let references = [reference(0, 10, "alice"), reference(10, 30, "bob")];
        let turns = [
            turn(0, 10, Speaker::Known("bob".into())),
            turn(10, 30, Speaker::Known("alice".into())),
        ];
        let counts = score(
            &references,
            &turns,
            &["alice".into(), "bob".into()],
            "carol",
        );
        assert_eq!(
            (
                counts.der_reference,
                counts.der_miss,
                counts.der_false_alarm,
                counts.der_confusion
            ),
            (30, 0, 0, 0)
        );
        assert_eq!(
            (
                counts.enrolled_single,
                counts.enrolled_correct,
                counts.enrolled_wrong
            ),
            (30, 0, 30)
        );
    }

    #[test]
    fn overlapping_words_count_distinct_speakers() {
        let references = [
            reference(0, 10, "alice"),
            reference(5, 15, "alice"),
            reference(8, 12, "bob"),
        ];
        let turns = [
            turn(0, 8, Speaker::Known("alice".into())),
            turn(8, 14, Speaker::Overlap),
        ];
        let counts = score(&references, &turns, &["alice".into()], "bob");
        assert_eq!(
            (counts.der_reference, counts.der_miss, counts.der_confusion),
            (19, 11, 0)
        );
        assert_eq!(
            (
                counts.overlap_reference,
                counts.overlap_predicted,
                counts.overlap_intersection
            ),
            (4, 6, 4)
        );
        assert_eq!(
            (
                counts.speech_reference,
                counts.speech_missed,
                counts.speech_false_alarm
            ),
            (15, 1, 0)
        );
        assert_eq!(
            (
                counts.enrolled_single,
                counts.enrolled_correct,
                counts.enrolled_overlap,
                counts.enrolled_missed
            ),
            (11, 8, 2, 1)
        );
    }

    #[test]
    fn unknown_cluster_and_withheld_names_are_separate() {
        let references = [
            reference(0, 10, "alice"),
            reference(10, 20, "carol"),
            reference(20, 25, "carol"),
        ];
        let turns = [
            turn(0, 20, Speaker::Unknown),
            turn(20, 25, Speaker::Known("alice".into())),
        ];
        let counts = score(&references, &turns, &["alice".into()], "carol");
        assert_eq!((counts.der_reference, counts.der_confusion), (25, 10));
        assert_eq!((counts.enrolled_single, counts.enrolled_unknown), (10, 10));
        assert_eq!(
            (
                counts.withheld_single,
                counts.withheld_named,
                counts.withheld_unknown
            ),
            (15, 5, 10)
        );
    }

    #[test]
    fn silence_and_nonidentity_detections() {
        let references = [reference(2, 14, "alice")];
        let turns = [
            turn(0, 4, Speaker::Known("alice".into())),
            turn(4, 8, Speaker::Ambiguous),
            turn(8, 10, Speaker::Unknown),
            turn(14, 17, Speaker::Overlap),
            turn(18, 19, Speaker::Ambiguous),
        ];
        let counts = score(&references, &turns, &["alice".into()], "carol");
        assert_eq!(
            (
                counts.der_reference,
                counts.der_miss,
                counts.der_false_alarm,
                counts.der_confusion
            ),
            (12, 8, 2, 2)
        );
        assert_eq!(
            (
                counts.enrolled_single,
                counts.enrolled_correct,
                counts.enrolled_ambiguous,
                counts.enrolled_unknown,
                counts.enrolled_missed
            ),
            (12, 2, 4, 2, 4)
        );
        assert_eq!(
            (
                counts.speech_reference,
                counts.speech_missed,
                counts.speech_false_alarm
            ),
            (12, 4, 6)
        );
        assert_eq!(
            (
                counts.overlap_reference,
                counts.overlap_predicted,
                counts.overlap_intersection
            ),
            (0, 3, 0)
        );
    }

    #[test]
    fn mapping_is_global_and_one_to_one() {
        let references = [
            reference(0, 6, "alice"),
            reference(6, 16, "bob"),
            reference(16, 21, "alice"),
        ];
        let turns = [
            turn(0, 16, Speaker::Known("first".into())),
            turn(16, 21, Speaker::Known("second".into())),
        ];
        let counts = score(&references, &turns, &[], "carol");
        assert_eq!(counts.der_confusion, 6);
    }

    #[test]
    fn one_emitted_identity_misses_the_other_overlapping_speaker() {
        let references = [reference(0, 10, "alice"), reference(3, 7, "bob")];
        let turns = [turn(0, 10, Speaker::Known("alice".into()))];
        let counts = score(&references, &turns, &["alice".into()], "bob");
        assert_eq!(
            (counts.der_reference, counts.der_miss, counts.der_confusion),
            (14, 4, 0)
        );
        assert_eq!(
            (
                counts.enrolled_single,
                counts.enrolled_correct,
                counts.withheld_single
            ),
            (6, 6, 0)
        );
        assert_eq!((counts.overlap_reference, counts.overlap_predicted), (4, 0));
        assert_eq!((counts.speech_reference, counts.speech_missed), (10, 0));
    }

    #[test]
    fn withheld_unknown_and_unenrolled_identity_remain_in_der() {
        let references = [reference(0, 4, "withheld"), reference(4, 9, "unenrolled")];
        let turns = [turn(0, 4, Speaker::Unknown)];
        let counts = score(&references, &turns, &[], "withheld");
        assert_eq!(
            (counts.der_reference, counts.der_miss, counts.der_confusion),
            (9, 5, 0)
        );
        assert_eq!(
            (
                counts.withheld_single,
                counts.withheld_unknown,
                counts.withheld_named
            ),
            (4, 4, 0)
        );
        assert_eq!(counts.enrolled_single, 0);
    }

    #[test]
    fn empty_inputs_and_zero_length_intervals() {
        let counts = score(&[], &[], &[], "carol");
        assert_eq!(
            (
                counts.der_reference,
                counts.speech_reference,
                counts.speech_false_alarm
            ),
            (0, 0, 0)
        );
        let counts = score(
            &[reference(5, 5, "alice")],
            &[turn(7, 7, Speaker::Unknown)],
            &[],
            "carol",
        );
        assert_eq!(
            (
                counts.der_reference,
                counts.speech_reference,
                counts.speech_false_alarm
            ),
            (0, 0, 0)
        );
    }
}
