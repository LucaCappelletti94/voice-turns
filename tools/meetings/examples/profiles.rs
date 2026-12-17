use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::json;
use voice_turns::{Engine, Speaker, Turn};
use voice_turns_meetings::corpus::{self, Meeting, SCORE};
use voice_turns_meetings::{Audio, ROOM, Reference, Trace, speakers};

#[derive(Clone, Copy, Serialize)]
enum Trial {
    OtherMeeting,
    BothEnrolled,
}

fn profiles<'a>(
    enrolled: &'a [String],
    competing: &str,
    withheld: &'a str,
    trial: Trial,
) -> Vec<(&'a str, bool)> {
    let mut sources: Vec<_> = enrolled
        .iter()
        .map(|name| {
            (
                name.as_str(),
                name == competing && matches!(trial, Trial::OtherMeeting),
            )
        })
        .collect();
    if matches!(trial, Trial::BothEnrolled) {
        sources.push((withheld, false));
    }
    sources
}

#[derive(Default, Serialize)]
struct Assignment {
    solo: u64,
    correct: u64,
    confused: u64,
    unknown: u64,
    ambiguous: u64,
}

fn assignment(reference: &[Reference], turns: &[Turn], subject: &str, other: &str) -> Assignment {
    let mut result = Assignment::default();
    speakers::intervals(reference, turns, |duration, index, active| {
        if active != [subject] {
            return;
        }
        result.solo += duration;
        match index.map(|index| &turns[index].speaker) {
            Some(Speaker::Known(name)) if name == subject => result.correct += duration,
            Some(Speaker::Known(name)) if name == other => result.confused += duration,
            Some(Speaker::Unknown) => result.unknown += duration,
            Some(Speaker::Ambiguous) => result.ambiguous += duration,
            _ => {}
        }
    });
    result
}

fn evaluate(root: &Path, mut meeting: Meeting, other: &Meeting) -> Result<()> {
    let trace = Trace::load(&meeting.name, ROOM)?;
    let withheld = &meeting.participants[meeting.withheld];
    let competing = &other.participants[other.withheld];
    ensure!(
        trace.enrolled.contains(competing),
        "Expected reciprocal participants"
    );
    let samples = Audio::open(root, &meeting.name, ROOM)?.samples(SCORE)?;
    let mut trials = Vec::new();
    for trial in [Trial::OtherMeeting, Trial::BothEnrolled] {
        let mut engine = Engine::new(
            fs::read("models/speaker.onnx")?,
            fs::read("models/segmentation.onnx")?,
        )?;
        let mut clips = Vec::new();
        for (speaker, external) in profiles(&trace.enrolled, competing, withheld, trial) {
            let source = if external { other } else { &meeting };
            let range = corpus::enrollment(&source.reference, speaker)
                .with_context(|| format!("No enrollment for {speaker} in {}", source.name))?;
            clips.push(json!({"speaker": speaker, "meeting": source.name, "range": range}));
            let clip = Audio::open(root, &source.name, ROOM)?.samples(range)?;
            engine
                .enroll(speaker, &clip)
                .with_context(|| format!("{} {speaker}", source.name))?;
        }
        trials.push((trial, clips, engine.analyze(&samples)?.turns));
    }
    corpus::scoring_window(&mut meeting.reference);
    let measure = |turns: &[Turn]| {
        json!({
            "withheld": assignment(&meeting.reference, turns, withheld, competing),
            "competitor": assignment(&meeting.reference, turns, competing, withheld),
        })
    };
    println!(
        "{}",
        json!({
            "meeting": meeting.name, "withheld": withheld, "competitor": competing,
            "baseline": measure(&trace.turns),
            "trials": trials.iter().map(|(trial, clips, turns)| json!({
                "trial":trial, "clips":clips, "results":measure(turns)
            })).collect::<Vec<_>>(),
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let root = Path::new("fixtures/ami");
    let names = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(names.len() == 2, "Supply the two meeting identifiers");
    for (name, other) in [(&names[0], &names[1]), (&names[1], &names[0])] {
        let mut meetings = corpus::meetings(root)?;
        let position = meetings
            .iter()
            .position(|meeting| meeting.name == *name)
            .context("Unknown meeting")?;
        let meeting = meetings.swap_remove(position);
        let source = meetings
            .iter()
            .find(|meeting| meeting.name == *other)
            .context("Missing second meeting")?;
        evaluate(root, meeting, source)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_one_profile_keeps_competitors_and_excludes_the_holdout() {
        let enrolled = vec!["Alice".into(), "Bob".into(), "Carol".into()];
        let sources = profiles(&enrolled, "Bob", "David", Trial::OtherMeeting);
        assert_eq!(sources, [("Alice", false), ("Bob", true), ("Carol", false)]);
        assert_eq!(
            profiles(&enrolled, "Bob", "David", Trial::BothEnrolled),
            [
                ("Alice", false),
                ("Bob", false),
                ("Carol", false),
                ("David", false)
            ]
        );
    }
}
