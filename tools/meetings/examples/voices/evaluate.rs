use std::fs;

use anyhow::{Result, ensure};
use serde::Serialize;
use voice_turns::benchmark::calibration::{MIN_MARGIN, OverlapHistory, best_match};
use voice_turns::{SAMPLE_RATE, Speaker, Turn};
use voice_turns_meetings::{HEADSETS, ROOM, corpus::Meeting, speakers};

use crate::{
    CACHE, Track, Views,
    backend::Backend,
    calibration::{self, Evidence, Example},
    grouping::{self, Segment},
};

pub const HAMMING: usize = 1;
pub const MULTIPLE: usize = 2;
pub const TEMPORAL: usize = 4;
pub const CLUSTER: usize = 8;
pub const CONSISTENCY: usize = 16;
pub const NORMALIZED: usize = 32;

#[derive(Default, Debug, Copy, Clone, Serialize, derive_more::AddAssign, PartialEq)]
pub struct Rates {
    pub enrolled: u64,
    pub withheld: u64,
    pub correct: u64,
    pub wrong: u64,
    pub false_name: u64,
}

impl Rates {
    pub fn balance(self) -> f64 {
        self.correct as f64 / self.enrolled as f64 - self.false_name as f64 / self.withheld as f64
    }
}

struct Solo {
    enrolled: Vec<u64>,
    named_total: u64,
    withheld: u64,
}

pub struct Recording<'a> {
    pub track: Track,
    pub meeting: &'a Meeting,
    pub fold: usize,
    pub condition: &'static str,
    pub names: Vec<String>,
    solo: Vec<Solo>,
    denominators: Rates,
}

impl<'a> Recording<'a> {
    pub fn load(meeting: &'a Meeting, fold: usize, condition: &'static str) -> Result<Self> {
        let (source, channel) = match condition {
            "headset" | "cross" => ("original", HEADSETS),
            "normalized_headset" | "normalized_cross" => ("normalized", HEADSETS),
            _ => (condition, ROOM),
        };
        let read = |channel: &str| -> Result<Track> {
            let path = format!("{CACHE}/{source}.{}.{channel}.json", meeting.name);
            let track: Track = serde_json::from_slice(
                &fs::read(&path).map_err(|error| anyhow::anyhow!("{path} {error}"))?,
            )?;
            ensure!(
                track.meeting == meeting.name && track.channel == channel,
                "Track mismatch"
            );
            Ok(track)
        };
        let mut track = read(channel)?;
        if condition.ends_with("cross") {
            track.profiles = read(ROOM)?.profiles;
        }
        let withheld = &meeting.participants[meeting.withheld];
        let names = track
            .profiles
            .iter()
            .map(|profile| profile.name.clone())
            .collect::<Vec<_>>();
        ensure!(
            !names.contains(withheld) && !names.is_empty(),
            "Invalid enrollment"
        );
        let mut solo = track
            .turns
            .iter()
            .map(|_| Solo {
                enrolled: vec![0; names.len()],
                named_total: 0,
                withheld: 0,
            })
            .collect::<Vec<_>>();
        let mut denominators = Rates::default();
        let turns = track
            .turns
            .iter()
            .map(|turn| Turn {
                start: turn.start,
                end: turn.end,
                speaker: Speaker::Unknown,
                score: None,
            })
            .collect::<Vec<_>>();
        speakers::intervals(&meeting.reference, &turns, |duration, index, active| {
            let &[speaker] = active else { return };
            if speaker == withheld {
                denominators.withheld += duration;
                if let Some(index) = index {
                    solo[index].withheld += duration;
                }
            } else if let Some(position) = names.iter().position(|name| name == speaker) {
                denominators.enrolled += duration;
                if let Some(index) = index {
                    solo[index].enrolled[position] += duration;
                    solo[index].named_total += duration;
                }
            }
        });
        Ok(Self {
            track,
            meeting,
            fold,
            condition,
            names,
            solo,
            denominators,
        })
    }

    pub fn segments(&self, window: usize) -> Vec<Segment<'_>> {
        self.track
            .turns
            .iter()
            .map(|turn| Segment {
                start: turn.start,
                end: turn.end,
                vector: turn.full.as_ref().map(|views| views[window].as_slice()),
            })
            .collect()
    }
}

pub fn backends() -> Result<[Backend; 2]> {
    let voices: Vec<Vec<Views>> =
        serde_json::from_slice(&fs::read(format!("{CACHE}/cohort.json"))?)?;
    ensure!(
        voices.len() == 40 && voices.iter().all(|clips| clips.len() == 6),
        "Invalid background cohort"
    );
    let [povey, hamming]: [Vec<Vec<Vec<f32>>>; 2] = {
        let (povey, hamming) = voices
            .into_iter()
            .map(|clips| clips.into_iter().map(|[left, right]| (left, right)).unzip())
            .unzip();
        [povey, hamming]
    };
    Ok([Backend::fit(&povey), Backend::fit(&hamming)])
}

fn mean<'a>(vectors: impl IntoIterator<Item = &'a [f32]>) -> Vec<f32> {
    let mut vectors = vectors.into_iter();
    let mut centroid = vectors.next().unwrap().to_vec();
    for vector in vectors {
        for (sum, value) in centroid.iter_mut().zip(vector) {
            *sum += value;
        }
    }
    let norm = crate::backend::cosine(&centroid, &centroid).sqrt();
    for value in &mut centroid {
        *value /= norm;
    }
    centroid
}

#[derive(Clone, Copy)]
struct Pair {
    full: [f32; 3],
    weaker_half: Option<[f32; 3]>,
}

impl Pair {
    fn values(self, consistency: bool) -> [f32; 3] {
        if consistency && let Some(half) = self.weaker_half {
            return std::array::from_fn(|index| 0.65 * self.full[index] + 0.35 * half[index]);
        }
        self.full
    }
}

pub struct Scores(Vec<Vec<Pair>>);

impl Scores {
    pub fn build(recording: &Recording<'_>, mode: usize, backend: &Backend) -> Self {
        let window = mode & HAMMING;
        let mut segments = recording.segments(window);
        let pooled;
        if mode & TEMPORAL != 0 {
            pooled = grouping::temporal(&segments);
            for (segment, vector) in segments.iter_mut().zip(&pooled) {
                segment.vector = vector.as_deref();
            }
        }
        let centroids;
        if mode & CLUSTER != 0 {
            let labels = grouping::cluster(&segments, 0.55);
            let count = labels.iter().flatten().max().map_or(0, |label| label + 1);
            let mut members = vec![Vec::new(); count];
            for (segment, label) in segments.iter().zip(&labels) {
                if let Some(label) = label {
                    members[*label].push(segment.vector.unwrap());
                }
            }
            centroids = members.into_iter().map(mean).collect::<Vec<_>>();
            for (segment, label) in segments.iter_mut().zip(labels) {
                segment.vector = label.map(|label| centroids[label].as_slice());
            }
        }
        let profiles = recording
            .track
            .profiles
            .iter()
            .map(|profile| {
                if mode & MULTIPLE != 0 && profile.clips.len() > 1 {
                    std::borrow::Cow::Owned(mean(
                        profile.clips.iter().map(|clip| clip[window].as_slice()),
                    ))
                } else {
                    std::borrow::Cow::Borrowed(profile.clips[0][window].as_slice())
                }
            })
            .collect::<Vec<_>>();
        let profiles = profiles
            .iter()
            .map(|profile| backend.prepare(profile))
            .collect::<Vec<_>>();
        Self(
            segments
                .iter()
                .zip(&recording.track.turns)
                .map(|(segment, turn)| {
                    let Some(vector) = segment.vector else {
                        return Vec::new();
                    };
                    let vector = backend.prepare(vector);
                    let halves = turn
                        .halves
                        .as_ref()
                        .map(|halves| halves.each_ref().map(|half| backend.prepare(&half[window])));
                    profiles
                        .iter()
                        .map(|&profile| {
                            let full = backend.scores(vector, profile);
                            let weaker_half = halves.map(|[first, second]| {
                                let left = backend.scores(first, profile);
                                let right = backend.scores(second, profile);
                                std::array::from_fn(|index| left[index].min(right[index]))
                            });
                            Pair { full, weaker_half }
                        })
                        .collect()
                })
                .collect(),
        )
    }
}

struct Scale {
    mean: [f64; 3],
    ratio: [f64; 3],
}

impl Scale {
    /// Maps all backends into cosine units using only calibration pairs.
    fn fit<'a>(pairs: impl Iterator<Item = &'a Pair>, consistency: bool) -> Self {
        let mut mean = [0.0; 3];
        let mut variance = [0.0; 3];
        for (index, pair) in pairs.enumerate() {
            for (column, value) in pair.values(consistency).into_iter().enumerate() {
                let value = f64::from(value);
                let delta = value - mean[column];
                mean[column] += delta / (index + 1) as f64;
                variance[column] += delta * (value - mean[column]);
            }
        }
        let ratio = variance.map(|value| (variance[0] / value.max(1e-12)).sqrt());
        Self { mean, ratio }
    }

    fn apply(&self, values: [f32; 3]) -> [f32; 4] {
        let scaled = |index: usize| {
            ((f64::from(values[index]) - self.mean[index]) * self.ratio[index] + self.mean[0])
                as f32
        };
        let adaptive = scaled(1);
        let likelihood = scaled(2);
        [
            values[0],
            adaptive,
            likelihood,
            (values[0] + adaptive + likelihood) / 3.0,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Label {
    Known(usize),
    Unknown,
    Ambiguous,
}

#[derive(Clone, Copy)]
struct Decision {
    evidence: Evidence,
    winner: usize,
}

fn decision(scores: &[f32], seconds: f32, quality: f32, overlap: bool) -> Option<Decision> {
    let (winner, score, margin) = best_match(scores.iter().copied())?;
    Some(Decision {
        winner,
        evidence: Evidence {
            score,
            margin,
            seconds,
            quality,
            overlap,
        },
    })
}

impl Decision {
    fn label(self, confidence: f32, cutoff: f32) -> Label {
        if confidence < cutoff {
            Label::Unknown
        } else if self
            .evidence
            .margin
            .is_some_and(|margin| margin < MIN_MARGIN)
        {
            Label::Ambiguous
        } else {
            Label::Known(self.winner)
        }
    }
}

#[derive(Clone, Copy)]
pub struct Rule {
    pub mode: usize,
    pub backend: usize,
    pub penalty: u8,
    pub policy: usize,
}

pub const POLICIES: [&str; 4] = ["fixed35", "fixed45", "tuned", "calibrated"];
pub const METHODS: [&str; 4] = ["cosine", "asnorm", "plda", "fusion"];

const LIVE: Rule = Rule {
    mode: HAMMING,
    backend: 0,
    penalty: calibration::OVERLAP,
    policy: 3,
};

impl Rule {
    pub fn name(self) -> String {
        let mut name = String::from(METHODS[self.backend]);
        for (bit, feature) in [
            (HAMMING, "hamming"),
            (NORMALIZED, "rms"),
            (MULTIPLE, "multi"),
            (TEMPORAL, "temporal"),
            (CLUSTER, "cluster"),
            (CONSISTENCY, "halves"),
        ] {
            if self.mode & bit != 0 {
                name.push('+');
                name.push_str(feature);
            }
        }
        for (bit, feature) in [
            (calibration::SHORT, "short"),
            (calibration::QUALITY, "quality"),
            (calibration::OVERLAP, "overlap"),
        ] {
            if self.penalty & bit != 0 {
                name.push('+');
                name.push_str(feature);
            }
        }
        name.push('+');
        name.push_str(POLICIES[self.policy]);
        name
    }
}

pub struct Trial {
    decisions: Vec<Option<Decision>>,
    calibrated: Vec<f32>,
}

pub struct Experiment {
    model: calibration::Model,
    pub thresholds: [[f32; 4]; 8],
    pub trials: Vec<Trial>,
}

impl Experiment {
    fn live(meetings: &mut [Meeting]) -> Result<(Self, Vec<Recording<'_>>)> {
        let records = meetings
            .iter_mut()
            .map(|meeting| {
                voice_turns_meetings::corpus::scoring_window(&mut meeting.reference);
                Recording::load(meeting, 0, "original")
            })
            .collect::<Result<Vec<_>>>()?;
        let [_, backend] = backends()?;
        let scores = records
            .iter()
            .map(|record| Scores::build(record, LIVE.mode, &backend))
            .collect::<Vec<_>>();
        let experiment = Self::train(&records, &scores, None, LIVE.mode, LIVE.backend);
        Ok((experiment, records))
    }

    pub fn calibrate(meetings: &mut [Meeting]) -> Result<()> {
        let (experiment, _) = Self::live(meetings)?;
        let cutoff = experiment.thresholds[usize::from(LIVE.penalty)][LIVE.policy];
        println!("{} {:#?} cutoff {cutoff:?}", LIVE.name(), experiment.model);
        Ok(())
    }

    pub fn train(
        records: &[Recording<'_>],
        scores: &[Scores],
        held_out: Option<usize>,
        mode: usize,
        backend: usize,
    ) -> Self {
        let consistency = mode & CONSISTENCY != 0;
        let train = || {
            records.iter().enumerate().filter(|(_, record)| {
                Some(record.fold) != held_out
                    && matches!(record.condition, "original" | "normalized")
            })
        };
        let scale = Scale::fit(
            train().flat_map(|(index, _)| scores[index].0.iter().flatten()),
            consistency,
        );
        let mut values = Vec::new();
        let mut trials = records
            .iter()
            .zip(scores)
            .map(|(record, scores)| {
                let mut history = OverlapHistory::default();
                let decisions = record
                    .track
                    .turns
                    .iter()
                    .zip(&scores.0)
                    .map(|(turn, pairs)| {
                        let near = history.observe(turn.start..turn.end, turn.overlap);
                        values.clear();
                        values.extend(
                            pairs
                                .iter()
                                .map(|pair| scale.apply(pair.values(consistency))[backend]),
                        );
                        decision(
                            &values,
                            turn.duration as f32 / SAMPLE_RATE as f32,
                            turn.quality,
                            near,
                        )
                    })
                    .collect();
                Trial {
                    decisions,
                    calibrated: Vec::new(),
                }
            })
            .collect::<Vec<_>>();
        let mut totals = Rates::default();
        for (_, record) in train() {
            totals += record.denominators;
        }
        assert!(totals.enrolled > 0 && totals.withheld > 0);
        let mut examples = Vec::new();
        for (index, record) in train() {
            for (choice, solo) in trials[index].decisions.iter().zip(&record.solo) {
                let Some(choice) = choice else { continue };
                if choice
                    .evidence
                    .margin
                    .is_some_and(|margin| margin < MIN_MARGIN)
                {
                    continue;
                }
                let correct = solo.enrolled[choice.winner] as f64 / totals.enrolled as f64;
                let impostor = solo.withheld as f64 / totals.withheld as f64;
                if correct + impostor > 0.0 {
                    examples.push(Example {
                        evidence: choice.evidence,
                        correct,
                        impostor,
                    });
                }
            }
        }
        let model = calibration::fit(&examples);
        for trial in &mut trials {
            trial.calibrated = trial
                .decisions
                .iter()
                .map(|choice| choice.map_or(0.0, |choice| model.score(choice.evidence)))
                .collect();
        }
        let mut thresholds = [[0.35, 0.45, 0.0, 0.0]; 8];
        let mut points = Vec::with_capacity(examples.len());
        let calibrated = examples
            .iter()
            .map(|row| model.score(row.evidence))
            .collect::<Vec<_>>();
        for (mask, threshold) in thresholds.iter_mut().enumerate() {
            for (policy, value) in threshold.iter_mut().enumerate().skip(2) {
                points.clear();
                points.extend(examples.iter().zip(&calibrated).map(|(row, calibrated)| {
                    let penalty = row.evidence.penalty(mask as u8);
                    let score = if policy == 3 {
                        *calibrated - penalty * model.penalty_scale()
                    } else {
                        row.evidence.score - penalty
                    };
                    (score, row.correct - row.impostor)
                }));
                *value = calibration::cutoff(&mut points);
            }
        }
        Self {
            model,
            thresholds,
            trials,
        }
    }

    fn classify(&self, trial: &Trial, index: usize, rule: Rule) -> Option<Label> {
        let choice = trial.decisions[index]?;
        let penalty = choice.evidence.penalty(rule.penalty);
        let score = if rule.policy == 3 {
            trial.calibrated[index] - penalty * self.model.penalty_scale()
        } else {
            choice.evidence.score - penalty
        };
        Some(choice.label(score, self.thresholds[rule.penalty as usize][rule.policy]))
    }

    pub fn score(&self, index: usize, record: &Recording<'_>, rule: Rule) -> Rates {
        let trial = &self.trials[index];
        let mut rates = record.denominators;
        for (index, solo) in record.solo.iter().enumerate() {
            if let Some(Label::Known(winner)) = self.classify(trial, index, rule) {
                rates.correct += solo.enrolled[winner];
                rates.wrong += solo.named_total - solo.enrolled[winner];
                rates.false_name += solo.withheld;
            }
        }
        rates
    }

    pub fn turns(&self, index: usize, record: &Recording<'_>, rule: Rule) -> Vec<Turn> {
        let trial = &self.trials[index];
        record
            .track
            .turns
            .iter()
            .enumerate()
            .map(|(index, turn)| {
                let speaker = match self.classify(trial, index, rule) {
                    Some(Label::Known(winner)) => Speaker::Known(record.names[winner].clone()),
                    Some(Label::Unknown) => Speaker::Unknown,
                    None if turn.overlap => Speaker::Overlap,
                    _ => Speaker::Ambiguous,
                };
                Turn {
                    start: turn.start,
                    end: turn.end,
                    speaker,
                    score: None,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn competing_enrollments_require_a_margin_but_singletons_still_need_a_match() {
        let singleton = decision(&[0.36], 1.0, 0.9, false).unwrap();
        assert_eq!(singleton.evidence.margin, None);
        assert_eq!(
            singleton.label(singleton.evidence.score, 0.35),
            Label::Known(0)
        );
        assert_eq!(
            singleton.label(singleton.evidence.score, 0.45),
            Label::Unknown
        );
        let competitors = decision(&[0.52, 0.53, 0.21], 1.1, 0.8, true).unwrap();
        assert_eq!(competitors.winner, 1);
        assert_eq!(competitors.label(0.53, 0.35), Label::Ambiguous);
        assert_eq!(competitors.label(0.53, 0.6), Label::Unknown);
        assert!(decision(&[], 1.0, 0.8, false).is_none());
    }

    #[test]
    fn halves_and_multiple_clips_have_independent_effects() {
        let pair = Pair {
            full: [0.6; 3],
            weaker_half: Some([0.1; 3]),
        };
        assert_eq!(pair.values(false), [0.6; 3]);
        assert!(pair.values(true)[0] < 0.5);
        assert_eq!(
            Pair {
                weaker_half: None,
                ..pair
            }
            .values(true),
            [0.6; 3]
        );
        let centroid = mean([&[1.0_f32, 0.0][..], &[0.0, 1.0]]);
        assert!((centroid[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.00001);
        assert_eq!(centroid[0], centroid[1]);
    }

    #[test]
    #[ignore = "requires local models, AMI audio and cached speaker observations"]
    fn live_stream_matches_calibrated_meeting_turns_across_window_boundaries() -> Result<()> {
        use voice_turns::{Engine, Transcript};
        use voice_turns_meetings::{Audio, corpus};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let audio = root.join("fixtures/ami");
        let mut meetings = corpus::meetings(&audio)?;
        let mut cases = Vec::new();
        for (name, from) in [("IN1007", 60_u64), ("IN1001", 140)] {
            let index = meetings
                .iter()
                .position(|meeting| meeting.name == name)
                .unwrap();
            let meeting = &meetings[index];
            let mut reader = Audio::open(&audio, name, ROOM)?;
            let mut engine = Engine::calibrated(
                fs::read(root.join("models/speaker.onnx"))?,
                fs::read(root.join("models/segmentation.onnx"))?,
            )?;
            for (seat, speaker) in meeting.participants.iter().enumerate() {
                if seat != meeting.withheld
                    && let Some(range) = corpus::enrollment(&meeting.reference, speaker)
                {
                    engine.enroll(speaker, &reader.samples(range)?)?;
                }
            }
            let start = from * SAMPLE_RATE as u64;
            let source = corpus::SCORE.start + start;
            let samples = reader.samples(source..source + 13 * SAMPLE_RATE as u64)?;
            let mut stream = engine.stream();
            let mut transcript = Transcript::default();
            for chunk in samples.chunks(2789) {
                transcript.append(stream.push(chunk)?);
            }
            transcript.append(stream.finish()?);
            cases.push((index, start, transcript.turns));
        }

        let (experiment, records) = Experiment::live(&mut meetings)?;
        for (index, start, actual) in cases {
            let expected = experiment.turns(index, &records[index], LIVE);
            let interior = (start + 4 * SAMPLE_RATE as u64)..(start + 12 * SAMPLE_RATE as u64);
            let expected = expected
                .iter()
                .enumerate()
                .filter(|(_, turn)| interior.contains(&turn.start))
                .map(|(position, turn)| Turn {
                    start: turn.start - start,
                    end: turn.end - start,
                    speaker: turn.speaker.clone(),
                    score: experiment.trials[index].decisions[position]
                        .map(|choice| choice.evidence.score),
                })
                .collect::<Vec<_>>();
            let actual = actual
                .into_iter()
                .filter(|turn| interior.contains(&(turn.start + start)))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{}", records[index].meeting.name);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires cached AMI speaker observations"]
    fn held_out_and_perturbed_tracks_cannot_change_calibration() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ami");
        let mut meetings = voice_turns_meetings::corpus::meetings(&root)?;
        meetings
            .retain(|meeting| matches!(meeting.name.as_str(), "EN2001b" | "EN2002a" | "IN1001"));
        for meeting in &mut meetings {
            voice_turns_meetings::corpus::scoring_window(&mut meeting.reference);
        }
        let mut records = meetings
            .iter()
            .enumerate()
            .map(|(fold, meeting)| Recording::load(meeting, fold, "original"))
            .collect::<Result<Vec<_>>>()?;
        let [backend, _] = backends()?;
        let mut scores = records
            .iter()
            .map(|record| Scores::build(record, 0, &backend))
            .collect::<Vec<_>>();
        let original = Experiment::train(&records, &scores, Some(2), 0, 1);
        for pair in scores[2].0.iter_mut().flatten() {
            pair.full = [1.0, 1000.0, 10.0];
        }
        records.push(Recording::load(&meetings[0], 0, "quiet")?);
        scores.push(Scores::build(&records[3], 0, &backend));
        let changed = Experiment::train(&records, &scores, Some(2), 0, 1);
        assert_eq!(original.thresholds, changed.thresholds);
        assert_eq!(original.trials[0].calibrated, changed.trials[0].calibrated);
        assert_ne!(original.trials[2].calibrated, changed.trials[2].calibrated);
        Ok(())
    }
}
