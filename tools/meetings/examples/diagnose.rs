use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use serde::Serialize;
use serde_json::json;
use voice_turns::{SAMPLE_RATE, Speaker, Turn};
use voice_turns_meetings::{ROOM, Reference, Trace, corpus, speakers};

fn threshold(turns: &mut [Turn], minimum: f32) {
    for turn in turns {
        if turn.score.is_some_and(|score| score < minimum) {
            turn.speaker = Speaker::Unknown;
        }
    }
}

fn neighbours(turns: &[Turn], index: usize) -> Option<(&str, &str)> {
    let previous = turns.get(index.checked_sub(1)?)?;
    let current = &turns[index];
    let next = turns.get(index + 1)?;
    let limit = SAMPLE_RATE as u64 / 4;
    if current.start - previous.end > limit || next.start - current.end > limit {
        return None;
    }
    match (&previous.speaker, &next.speaker) {
        (Speaker::Known(left), Speaker::Known(right)) => Some((left, right)),
        _ => None,
    }
}

fn continuity(turns: &[Turn]) -> Vec<Turn> {
    let mut result = turns.to_vec();
    for (index, turn) in result.iter_mut().enumerate() {
        if turn.speaker == Speaker::Ambiguous
            && turn.score.is_none()
            && let Some((left, right)) = neighbours(turns, index)
            && left == right
        {
            turn.speaker = Speaker::Known(left.to_owned());
        }
    }
    result
}

#[derive(Default, Serialize)]
struct Match {
    samples: u64,
    weighted_sum: f64,
    peak: f32,
}

#[derive(Default, Serialize)]
struct Inspection {
    false_matches: BTreeMap<String, Match>,
    pair_samples: u64,
    correct_pair_samples: u64,
}

fn inspect(words: &[Reference], turns: &[Turn], withheld: &str) -> Inspection {
    let mut result = Inspection::default();
    speakers::intervals(words, turns, |duration, index, active| {
        let Some(index) = index else { return };
        let turn = &turns[index];
        if let Speaker::Known(name) = &turn.speaker
            && active == [withheld]
        {
            let score = turn.score.expect("Recorded matches have a score");
            let entry = if let Some(entry) = result.false_matches.get_mut(name) {
                entry
            } else {
                result.false_matches.entry(name.clone()).or_default()
            };
            entry.samples += duration;
            entry.weighted_sum += f64::from(score) * duration as f64;
            entry.peak = entry.peak.max(score);
        }
        if turn.speaker == Speaker::Overlap
            && let Some((left, right)) = neighbours(turns, index)
            && left != right
        {
            result.pair_samples += duration;
            if active.len() == 2 && active.contains(&left) && active.contains(&right) {
                result.correct_pair_samples += duration;
            }
        }
    });
    result
}

fn main() -> Result<()> {
    for mut meeting in corpus::meetings(Path::new("fixtures/ami"))? {
        let trace = Trace::load(&meeting.name, ROOM)?;
        let withheld = &meeting.participants[meeting.withheld];
        corpus::scoring_window(&mut meeting.reference);
        let score =
            |turns: &[Turn]| speakers::score(&meeting.reference, turns, &trace.enrolled, withheld);
        let mut turns = trace.turns.clone();
        let mut sweep = BTreeMap::new();
        for minimum in [35, 40, 45, 50, 55, 60, 65, 70] {
            threshold(&mut turns, minimum as f32 / 100.0);
            sweep.insert(minimum, score(&turns));
        }
        println!(
            "{}",
            json!({
                "meeting": meeting.name, "withheld": withheld, "enrolled": trace.enrolled,
                "sweep": sweep,
                "continuity": score(&continuity(&trace.turns)),
                "inspection": inspect(&meeting.reference, &trace.turns, withheld)
            })
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start: u64, speaker: Speaker, score: Option<f32>) -> Turn {
        Turn {
            start,
            end: start + 8000,
            speaker,
            score,
        }
    }

    #[test]
    fn threshold_rejects_weak_matches_and_keeps_equal_scores() {
        let mut turns = [
            turn(0, Speaker::Known("A".into()), Some(0.39)),
            turn(8000, Speaker::Known("B".into()), Some(0.4)),
            turn(16000, Speaker::Ambiguous, None),
            turn(24000, Speaker::Overlap, None),
        ];
        threshold(&mut turns, 0.4);
        assert_eq!(turns[0].speaker, Speaker::Unknown);
        assert_eq!(turns[1].speaker, Speaker::Known("B".into()));
        assert_eq!(turns[2].speaker, Speaker::Ambiguous);
        assert_eq!(turns[3].speaker, Speaker::Overlap);
    }

    #[test]
    fn continuity_never_bridges_a_change_or_overrides_a_conflicting_match() {
        let alice = Speaker::Known("Alice".into());
        let mut turns = [
            turn(0, alice.clone(), Some(0.8)),
            turn(8000, Speaker::Ambiguous, None),
            turn(16000, alice.clone(), Some(0.7)),
        ];
        assert_eq!(continuity(&turns)[1].speaker, alice);
        turns[1].score = Some(0.65);
        assert_eq!(continuity(&turns)[1].speaker, Speaker::Ambiguous);
        turns[1].score = None;
        turns[2].speaker = Speaker::Known("Bob".into());
        assert_eq!(continuity(&turns)[1].speaker, Speaker::Ambiguous);
        turns[1].speaker = Speaker::Overlap;
        assert_eq!(neighbours(&turns, 1), Some(("Alice", "Bob")));
        turns[2].start += 5000;
        assert_eq!(neighbours(&turns, 1), None);
    }

    #[test]
    fn false_names_exclude_time_shared_with_an_enrolled_speaker() {
        let words = [
            Reference {
                speaker: "Alice".into(),
                start: 0,
                end: 6000,
                text: "yes".into(),
            },
            Reference {
                speaker: "Bob".into(),
                start: 4000,
                end: 8000,
                text: "hello".into(),
            },
        ];
        let turns = [turn(0, Speaker::Known("Bob".into()), Some(0.45))];
        let result = inspect(&words, &turns, "Alice");
        assert_eq!(result.false_matches["Bob"].samples, 4000);
    }

    #[test]
    fn overlap_requires_both_predicted_voices_at_the_same_time() {
        let words = [
            Reference {
                speaker: "Alice".into(),
                start: 0,
                end: 12000,
                text: "one".into(),
            },
            Reference {
                speaker: "Bob".into(),
                start: 10000,
                end: 24000,
                text: "two".into(),
            },
        ];
        let turns = [
            turn(0, Speaker::Known("Alice".into()), Some(0.8)),
            turn(8000, Speaker::Overlap, None),
            turn(16000, Speaker::Known("Bob".into()), Some(0.85)),
        ];
        let result = inspect(&words, &turns, "Carol");
        assert_eq!(
            (result.pair_samples, result.correct_pair_samples),
            (8000, 2000)
        );
    }
}
