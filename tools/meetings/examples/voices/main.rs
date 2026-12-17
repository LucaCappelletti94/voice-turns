mod acoustics;
mod backend;
mod calibration;
mod evaluate;
mod extract;
mod grouping;
mod report;
mod tracking;

use std::ops::Range;
use std::path::Path;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use voice_turns_meetings::corpus;

const CACHE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/voice-features");
const FOLDS: usize = 3;
type Views = [Vec<f32>; 2];

#[derive(Deserialize, Serialize)]
struct Profile {
    name: String,
    clips: Vec<Views>,
}

#[derive(Deserialize, Serialize)]
struct Observation {
    start: u64,
    end: u64,
    duration: u64,
    overlap: bool,
    quality: f32,
    full: Option<Views>,
    halves: Option<[Views; 2]>,
}

#[derive(Deserialize, Serialize)]
struct Track {
    meeting: String,
    channel: String,
    profiles: Vec<Profile>,
    turns: Vec<Observation>,
}

fn split(rosters: &[Vec<String>]) -> Vec<usize> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, roster) in rosters.iter().enumerate() {
        let mut group = vec![index];
        for position in (0..groups.len()).rev() {
            if groups[position]
                .iter()
                .any(|&member| rosters[member].iter().any(|name| roster.contains(name)))
            {
                group.extend(groups.remove(position));
            }
        }
        groups.push(group);
    }
    groups.sort_by_key(|group| std::cmp::Reverse(group.len()));
    let mut sizes = [0; FOLDS];
    let mut folds = vec![0; rosters.len()];
    for group in groups {
        let fold = (0..FOLDS).min_by_key(|&index| sizes[index]).unwrap();
        sizes[fold] += group.len();
        for index in group {
            folds[index] = fold;
        }
    }
    folds
}

fn visible(region: Range<usize>, core: Range<usize>) -> Option<Range<usize>> {
    let start = region.start.max(core.start);
    let end = region.end.min(core.end);
    (start < end).then_some(start..end)
}

fn main() -> Result<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let mut meetings = corpus::meetings(Path::new("fixtures/ami"))?;
    let folds = split(
        &meetings
            .iter()
            .map(|meeting| meeting.participants.clone())
            .collect::<Vec<_>>(),
    );
    ensure!((0..FOLDS).all(|fold| folds.contains(&fold)), "Empty fold");
    for (index, meeting) in meetings.iter().enumerate() {
        for (other, second) in meetings.iter().enumerate().take(index) {
            ensure!(
                folds[index] == folds[other]
                    || !meeting
                        .participants
                        .iter()
                        .any(|speaker| second.participants.contains(speaker)),
                "Speaker leakage"
            );
        }
    }
    match arguments.as_slice() {
        [operation, condition, name] if operation == "extract" => {
            let meeting = meetings
                .iter()
                .find(|meeting| meeting.name == *name)
                .ok_or_else(|| anyhow::anyhow!("Unknown meeting {name}"))?;
            extract::recording(meeting, condition)
        }
        [operation] if operation == "cohort" => extract::cohort(),
        [operation] if operation == "calibrate" => evaluate::Experiment::calibrate(&mut meetings),
        [operation] if operation == "compare" => report::run(meetings, &folds, true),
        [operation] if operation == "clean" => report::run(meetings, &folds, false),
        [operation] if operation == "folds" => {
            for (meeting, fold) in meetings.iter().zip(folds) {
                println!("{} {fold}", meeting.name);
            }
            Ok(())
        }
        _ => anyhow::bail!(
            "Expected extract CONDITION MEETING, cohort, folds, calibrate, clean or compare"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_keep_transitive_speaker_links_and_limit_imbalance() {
        let rosters = [
            ["Ada", "Bea"],
            ["Cal", "Dan"],
            ["Eve", "Fay"],
            ["Bea", "Cal"],
            ["Gus", "Hal"],
            ["Ivy", "Jim"],
        ]
        .map(|roster| roster.map(str::to_owned).to_vec());
        let folds = split(&rosters);
        assert_eq!(folds[0], folds[1]);
        assert_eq!(folds[0], folds[3]);
        assert_ne!(folds[0], folds[2]);
        assert_ne!(folds[2], folds[4]);
        assert_eq!(folds.iter().max(), Some(&2));
    }

    #[test]
    fn split_regions_keep_the_entire_embedding_input_but_only_score_once() {
        assert_eq!(visible(200..500, 300..400), Some(300..400));
        assert_eq!(visible(100..300, 300..400), None);
        assert_eq!(visible(400..600, 300..400), None);
        assert_eq!(visible(370..410, 300..400), Some(370..400));
    }
}
