use serde::Serialize;
use voice_turns::{Speaker, Turn};
use voice_turns_meetings::speakers;

use crate::{evaluate::Recording, grouping};

#[derive(Default, Serialize, derive_more::AddAssign)]
pub struct Pairs {
    reference: u64,
    predicted: u64,
    correct: u64,
}

fn pairs(truth: &[Option<usize>], labels: &[Option<usize>]) -> Pairs {
    let mut counts = Pairs::default();
    for (index, &name) in truth.iter().enumerate() {
        let Some(name) = name else { continue };
        for (previous, &other) in truth[..index].iter().enumerate() {
            let Some(other) = other else { continue };
            let same = name == other;
            let grouped = labels[index].is_some() && labels[index] == labels[previous];
            counts.reference += u64::from(same);
            counts.predicted += u64::from(grouped);
            counts.correct += u64::from(same && grouped);
        }
    }
    counts
}

#[derive(Default, Serialize, derive_more::AddAssign)]
pub struct Tracking {
    pairs: Pairs,
    clusters: u64,
    error: u64,
    reference: u64,
}

pub const THRESHOLDS: [f64; 7] = [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.85];

pub fn guest_scores(
    record: &Recording<'_>,
    turns: &[Turn],
    window: usize,
    all_hidden: bool,
) -> [Tracking; 7] {
    let mut output = turns.to_vec();
    let mut segments = record.segments(window);
    let mut solo = vec![vec![0; record.meeting.participants.len()]; turns.len()];
    speakers::intervals(
        &record.meeting.reference,
        turns,
        |duration, index, active| {
            if let (Some(index), &[speaker]) = (index, active) {
                let position = record
                    .meeting
                    .participants
                    .iter()
                    .position(|name| name == speaker)
                    .unwrap();
                solo[index][position] += duration;
            }
        },
    );
    let mut truth = vec![None; turns.len()];
    for (index, segment) in segments.iter_mut().enumerate() {
        if !all_hidden && turns[index].speaker != Speaker::Unknown {
            segment.vector = None;
        }
        if segment.vector.is_some() {
            truth[index] = solo[index]
                .iter()
                .position(|&duration| 2 * duration > segment.end - segment.start);
        }
    }
    THRESHOLDS.map(|cutoff| {
        let labels = if cutoff == 0.0 {
            segments
                .iter()
                .map(|segment| segment.vector.map(|_| 0))
                .collect::<Vec<_>>()
        } else {
            grouping::cluster(&segments, cutoff)
        };
        let count = labels.iter().flatten().max().map_or(0, |label| label + 1);
        for (label, turn) in labels.iter().zip(&mut output) {
            if let Some(label) = label {
                turn.speaker = Speaker::Known(format!("Guest {label}"));
            }
        }
        let counts = speakers::score(&record.meeting.reference, &output, &[], "");
        Tracking {
            pairs: pairs(&truth, &labels),
            clusters: count as u64,
            error: counts.der_false_alarm + counts.der_confusion + counts.der_miss,
            reference: counts.der_reference,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurring_unknowns_need_both_purity_and_recall() {
        let truth = [Some(0), Some(1), None, Some(0), Some(1), Some(0)];
        let prediction = [Some(0), Some(0), Some(0), Some(0), Some(2), None];
        let counts = pairs(&truth, &prediction);
        assert_eq!(counts.reference, 4);
        assert_eq!(counts.predicted, 3);
        assert_eq!(counts.correct, 1);
    }
}
