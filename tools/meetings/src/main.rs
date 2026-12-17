use std::collections::BTreeSet;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::{fs, io};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use voice_turns::{Engine, Error, Phonon, SAMPLE_RATE};
use voice_turns_meetings::corpus::{self, Meeting, SCORE};
use voice_turns_meetings::{Audio, HEADSETS, ROOM, Trace, channels, speakers, words};

#[derive(Serialize)]
struct Recording<'a> {
    meeting: &'a str,
    channel: &'a str,
    withheld: &'a str,
    active: BTreeSet<&'a str>,
    enrolled: Vec<String>,
    rejected: Vec<&'a str>,
    no_clip: Vec<&'a str>,
    speakers: speakers::Counts,
    words: words::Counts,
}

fn evaluate<'a>(
    root: &Path,
    meeting: &'a Meeting,
    channel: &'a str,
    passages: &[Option<Range<u64>>],
    transcription: Option<&Arc<Phonon>>,
) -> Result<Option<Recording<'a>>> {
    let mut reader = Audio::open(root, &meeting.name, channel)?;
    let mut engine = Engine::new(
        fs::read("models/speaker.onnx")?,
        fs::read("models/segmentation.onnx")?,
    )?;
    let withheld = &meeting.participants[meeting.withheld];
    let mut rejected = Vec::new();
    let mut no_clip = Vec::new();
    for (speaker, passage) in meeting.participants.iter().zip(passages) {
        if speaker == withheld {
            continue;
        }
        let Some(range) = passage else {
            no_clip.push(speaker.as_str());
            continue;
        };
        match engine.enroll(speaker, &reader.samples(range.clone())?) {
            Ok(()) => {}
            Err(Error::Enrollment) => rejected.push(speaker.as_str()),
            Err(error) => return Err(error.into()),
        }
    }
    let enrolled: Vec<_> = engine.names().map(str::to_owned).collect();
    if let Some(model) = transcription {
        engine.enable_english(Arc::clone(model));
    }
    let transcript = engine.analyze(&reader.samples(SCORE)?)?;
    if transcription.is_none() {
        Trace {
            enrolled,
            turns: transcript.turns,
        }
        .save(&meeting.name, channel)?;
        return Ok(None);
    }
    let reference = &meeting.reference;
    ensure!(!reference.is_empty(), "Missing scoring references");
    Ok(Some(Recording {
        meeting: &meeting.name,
        channel,
        withheld,
        active: reference.iter().map(|word| word.speaker.as_str()).collect(),
        rejected,
        no_clip,
        speakers: speakers::score(reference, &transcript.turns, &enrolled, withheld),
        words: words::score(reference, &transcript.words, &enrolled),
        enrolled,
    }))
}

fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    (denominator > 0).then(|| numerator as f64 / denominator as f64)
}

fn summary<'a>(recordings: impl Iterator<Item = &'a Recording<'a>>) -> Value {
    let mut speakers = speakers::Counts::default();
    let mut words = words::Counts::default();
    let mut active = BTreeSet::new();
    let mut meetings = 0u64;
    let mut enrolled = 0;
    let mut rejected = 0;
    let mut no_clip = 0;
    for recording in recordings {
        speakers += recording.speakers;
        words += recording.words;
        active.extend(recording.active.iter().copied());
        meetings += 1;
        enrolled += recording.enrolled.len();
        rejected += recording.rejected.len();
        no_clip += recording.no_clip.len();
    }
    json!({
        "meetings": meetings,
        "seconds": meetings * ((SCORE.end - SCORE.start) / SAMPLE_RATE as u64),
        "distinct_active_speakers": active.len(),
        "enrolled": enrolled, "rejected": rejected, "no_clip": no_clip,
        "speakers": speakers, "words": words,
        "rates": {
            "diarization_error": ratio(speakers.der_miss + speakers.der_false_alarm + speakers.der_confusion, speakers.der_reference),
            "correct_name": ratio(speakers.enrolled_correct, speakers.enrolled_single),
            "wrong_name": ratio(speakers.enrolled_wrong, speakers.enrolled_single),
            "withheld_false_match": ratio(speakers.withheld_named, speakers.withheld_single),
            "withheld_unknown": ratio(speakers.withheld_unknown, speakers.withheld_single),
            "overlap_recall": ratio(speakers.overlap_intersection, speakers.overlap_reference),
            "overlap_precision": ratio(speakers.overlap_intersection, speakers.overlap_predicted),
            "word_error": ratio(words.substitutions + words.deletions + words.insertions, words.reference_words),
            "both_boundaries_within_200ms_given_match": ratio(words.timed_words, words.matched_words),
            "correct_name_given_matched_enrolled_word": ratio(words.correctly_attributed_words, words.enrolled_matched_words),
            "correct_word_and_name": ratio(words.correctly_attributed_words, words.enrolled_reference_words)
        }
    })
}

fn passages(meeting: &Meeting) -> Vec<Option<Range<u64>>> {
    meeting
        .participants
        .iter()
        .map(|speaker| corpus::enrollment(&meeting.reference, speaker))
        .collect()
}

fn main() -> Result<()> {
    let root = Path::new("fixtures/ami");
    let mut meetings = corpus::meetings(root)?;
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if let [option, name] = arguments.as_slice()
        && option == "--turns"
    {
        let meeting = meetings
            .iter()
            .find(|meeting| meeting.name == *name)
            .context("Unknown AMI meeting")?;
        let passages = passages(meeting);
        for channel in channels(name) {
            evaluate(root, meeting, channel, &passages, None)?;
            eprintln!("{name} {channel} speaker trace saved");
        }
        return Ok(());
    }
    ensure!(
        arguments.is_empty(),
        "Expected no arguments or --turns MEETING"
    );
    let mut jobs = Vec::new();
    for meeting in &mut meetings {
        let passages = passages(meeting);
        corpus::scoring_window(&mut meeting.reference);
        jobs.push((&*meeting, passages));
    }
    let model = Arc::new(Phonon::load(&fs::read("models/phonon-2.bps.tar.zst")?)?);
    let paired = |name: &str| name.starts_with("EN2002");
    let recordings = jobs
        .par_iter()
        .flat_map_iter(|(meeting, passages)| {
            channels(&meeting.name).map(move |channel| (*meeting, channel, passages))
        })
        .map(|(meeting, channel, passages)| {
            let recording = evaluate(root, meeting, channel, passages, Some(&model))
                .with_context(|| format!("{} {channel}", meeting.name))?
                .context("Missing recognition results")?;
            eprintln!(
                "{} {channel} scored {} words",
                meeting.name, recording.words.reference_words
            );
            Ok(recording)
        })
        .collect::<Result<Vec<_>>>()?;
    let room = recordings
        .iter()
        .filter(|recording| recording.channel == ROOM);
    let output = json!({
        "room": summary(room.clone()),
        "paired_room": summary(room.filter(|recording| paired(recording.meeting))),
        "paired_headsets": summary(recordings.iter().filter(|recording| recording.channel == HEADSETS)),
        "recordings": recordings,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &output)?;
    Ok(())
}
