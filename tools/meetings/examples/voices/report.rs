use std::fs::{self, File};
use std::io::{BufWriter, Write};

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::json;
use voice_turns_meetings::{
    corpus::{self, Meeting},
    speakers,
};

use crate::{
    FOLDS,
    backend::Backend,
    evaluate::{
        self, CLUSTER, CONSISTENCY, Experiment, HAMMING, MULTIPLE, NORMALIZED, Rates, Recording,
        Rule, Scores, TEMPORAL,
    },
    tracking,
};

const SCENARIOS: [&str; 10] = [
    "room",
    "paired_room",
    "headset",
    "cross",
    "quiet",
    "loud",
    "noise",
    "reverb",
    "clip",
    "combined",
];
const NORMALIZED_STRESS: [&str; 6] = [
    "normalized_quiet",
    "normalized_loud",
    "normalized_noise",
    "normalized_reverb",
    "normalized_clip",
    "normalized_combined",
];
const OUTPUT: &str = "target/voice-results";

struct ResultRow {
    rule: Rule,
    training: [Rates; FOLDS],
    test: [[Rates; 10]; FOLDS],
    cutoffs: [f32; FOLDS],
}

impl ResultRow {
    fn new(rule: Rule) -> Self {
        Self {
            rule,
            training: [Rates::default(); FOLDS],
            test: [[Rates::default(); 10]; FOLDS],
            cutoffs: [0.0; FOLDS],
        }
    }

    fn totals(&self, scenario: usize) -> Rates {
        let mut total = Rates::default();
        for fold in &self.test {
            total += fold[scenario];
        }
        total
    }
}

fn select(rows: &[ResultRow], fold: usize, live: bool) -> &ResultRow {
    rows.iter()
        .filter(|row| !live || row.rule.mode & CLUSTER == 0)
        .max_by(|left, right| {
            left.training[fold]
                .balance()
                .total_cmp(&right.training[fold].balance())
                .then_with(|| {
                    right
                        .rule
                        .mode
                        .count_ones()
                        .cmp(&left.rule.mode.count_ones())
                })
                .then_with(|| {
                    right
                        .rule
                        .penalty
                        .count_ones()
                        .cmp(&left.rule.penalty.count_ones())
                })
        })
        .unwrap()
}

fn scenarios(condition: &str) -> usize {
    match condition {
        "original" | "normalized" => 0,
        condition => SCENARIOS
            .iter()
            .position(|&item| item == condition.strip_prefix("normalized_").unwrap_or(condition))
            .unwrap(),
    }
}

fn load<'a>(
    meetings: &'a [Meeting],
    folds: &[usize],
    normalized: bool,
    stress: bool,
) -> Result<Vec<Recording<'a>>> {
    let conditions = if normalized {
        &["normalized", "normalized_headset", "normalized_cross"][..]
    } else {
        &["original", "headset", "cross"][..]
    };
    let extras = match (stress, normalized) {
        (false, _) => &[][..],
        (true, false) => &SCENARIOS[4..],
        (true, true) => &NORMALIZED_STRESS[..],
    };
    conditions
        .iter()
        .chain(extras)
        .flat_map(|&condition| {
            meetings
                .iter()
                .zip(folds)
                .filter(move |(meeting, _)| {
                    !matches!(scenarios(condition), 2 | 3) || meeting.name.starts_with("EN2002")
                })
                .map(move |(meeting, &fold)| (meeting, fold, condition))
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(meeting, fold, condition)| Recording::load(meeting, fold, condition))
        .collect()
}

fn grid(mode: usize, records: &[Recording<'_>], backend: &Backend) -> Vec<ResultRow> {
    let scores = records
        .iter()
        .map(|record| Scores::build(record, mode, backend))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for mode in [mode, mode | CONSISTENCY] {
        for method in 0..evaluate::METHODS.len() {
            let experiments: [_; FOLDS] = std::array::from_fn(|fold| {
                Experiment::train(records, &scores, Some(fold), mode, method)
            });
            for penalty in 0..8 {
                for policy in 0..evaluate::POLICIES.len() {
                    let rule = Rule {
                        mode,
                        backend: method,
                        penalty,
                        policy,
                    };
                    let mut row = ResultRow::new(rule);
                    for (fold, experiment) in experiments.iter().enumerate() {
                        row.cutoffs[fold] = experiment.thresholds[penalty as usize][policy];
                        for (index, record) in records.iter().enumerate() {
                            let scenario = scenarios(record.condition);
                            if record.fold == fold {
                                let rates = experiment.score(index, record, rule);
                                row.test[fold][scenario] += rates;
                                if scenario == 0 && record.meeting.name.starts_with("EN2002") {
                                    row.test[fold][1] += rates;
                                }
                            } else if scenario == 0 {
                                row.training[fold] += experiment.score(index, record, rule);
                            }
                        }
                    }
                    rows.push(row);
                }
            }
        }
    }
    rows
}

fn matched_scores(
    original: &[crate::Observation],
    changed: &[crate::Observation],
    window: usize,
    values: &mut Vec<f32>,
) {
    let mut changed = changed.iter().peekable();
    for first in original {
        if first.duration != first.end - first.start {
            continue;
        }
        while changed.peek().is_some_and(|turn| turn.start < first.start) {
            changed.next();
        }
        let Some(second) = changed.peek() else { break };
        if (first.start, first.end, first.duration) == (second.start, second.end, second.duration)
            && let (Some(left), Some(right)) = (&first.full, &second.full)
        {
            values.push(crate::backend::cosine(&left[0], &right[window]));
        }
    }
}

fn sensitivity(sets: &[Vec<Recording<'_>>; 2]) -> Result<()> {
    let mut output = BufWriter::new(File::create(format!("{OUTPUT}/sensitivity.csv"))?);
    writeln!(
        output,
        "Condition,Original complete embeddings,Matching intervals,Mean cosine,5th percentile,Median"
    )?;
    let originals = &sets[0][..sets[0].partition_point(|record| record.condition == "original")];
    for condition in [
        "hamming",
        "normalized",
        "quiet",
        "loud",
        "noise",
        "reverb",
        "clip",
        "combined",
    ] {
        let mut values = Vec::new();
        let mut eligible = 0;
        for original in originals {
            let Some(changed) = (if condition == "hamming" {
                Some(original)
            } else {
                sets[usize::from(condition == "normalized")]
                    .iter()
                    .find(|other| {
                        other.condition == condition
                            && other.track.meeting == original.track.meeting
                    })
            }) else {
                continue;
            };
            eligible += original
                .track
                .turns
                .iter()
                .filter(|turn| turn.duration == turn.end - turn.start && turn.full.is_some())
                .count();
            matched_scores(
                &original.track.turns,
                &changed.track.turns,
                usize::from(condition == "hamming"),
                &mut values,
            );
        }
        if values.is_empty() {
            continue;
        }
        values.sort_unstable_by(f32::total_cmp);
        let count = values.len();
        let mean = values.iter().map(|&value| f64::from(value)).sum::<f64>() / count as f64;
        writeln!(
            output,
            "{condition},{eligible},{count},{mean:.8},{:.8},{:.8}",
            values[count / 20],
            values[count / 2]
        )?;
    }
    output.flush()?;
    Ok(())
}

fn write_table(rows: &[ResultRow]) -> Result<()> {
    let mut summary = BufWriter::new(File::create(format!("{OUTPUT}/combinations.csv"))?);
    let mut raw = BufWriter::new(File::create(format!("{OUTPUT}/counts.jsonl"))?);
    writeln!(
        summary,
        "Method,Correct enrolled %,Wrong enrolled %,False name on withheld %,Balanced accuracy %,Correct seconds,Wrong seconds,Falsely named seconds"
    )?;
    for row in rows {
        let name = row.rule.name();
        let rates = row.totals(0);
        let seconds = |count: u64| count as f64 / 16000.0;
        writeln!(
            summary,
            "{name},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5}",
            100.0 * rates.correct as f64 / rates.enrolled as f64,
            100.0 * rates.wrong as f64 / rates.enrolled as f64,
            100.0 * rates.false_name as f64 / rates.withheld as f64,
            50.0 * (1.0 + rates.balance()),
            seconds(rates.correct),
            seconds(rates.wrong),
            seconds(rates.false_name)
        )?;
        let scenarios = SCENARIOS
            .iter()
            .enumerate()
            .filter_map(|(index, &key)| {
                let value = row.totals(index);
                (value.enrolled > 0).then(|| (key, json!(value)))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        writeln!(
            raw,
            "{}",
            json!({"method":name,"cutoffs":row.cutoffs,"train":row.training,
            "room_by_fold":row.test.map(|fold|fold[0]),"test":scenarios})
        )?;
    }
    summary.flush()?;
    raw.flush()?;
    Ok(())
}

fn detail(
    records: &[Recording<'_>],
    backend: &Backend,
    rule: Rule,
    fold: usize,
    label: &str,
    writer: &mut impl Write,
) -> Result<()> {
    let scores = records
        .iter()
        .map(|record| Scores::build(record, rule.mode, backend))
        .collect::<Vec<_>>();
    let experiment = Experiment::train(records, &scores, Some(fold), rule.mode, rule.backend);
    for (index, record) in records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.fold == fold)
    {
        let turns = experiment.turns(index, record, rule);
        let withheld = &record.meeting.participants[record.meeting.withheld];
        let counts = speakers::score(&record.meeting.reference, &turns, &record.names, withheld);
        let rates = experiment.score(index, record, rule);
        ensure!(
            rates
                == Rates {
                    enrolled: counts.enrolled_single,
                    withheld: counts.withheld_single,
                    correct: counts.enrolled_correct,
                    wrong: counts.enrolled_wrong,
                    false_name: counts.withheld_named
                },
            "Speaker counter mismatch"
        );
        let tracking = tracking::guest_scores(record, &turns, rule.mode & HAMMING, false);
        let hidden = (label == "baseline" || label == "hamming")
            .then(|| tracking::guest_scores(record, &turns, rule.mode & HAMMING, true));
        writeln!(
            writer,
            "{}",
            json!({"label":label,"rule":rule.name(),"fold":fold,"meeting":record.meeting.name,
            "cutoff":experiment.thresholds[rule.penalty as usize][rule.policy],
            "counts":counts,"guest_cutoffs":tracking::THRESHOLDS,"rejected":tracking,"hidden":hidden,
            "profiles":record.track.profiles.iter().map(|profile|profile.clips.len()).collect::<Vec<_>>()})
        )?;
    }
    Ok(())
}

fn selections(
    rows: &[ResultRow],
    sets: &[Vec<Recording<'_>>; 2],
    backends: &[Backend; 2],
) -> Result<()> {
    let mut output = BufWriter::new(File::create(format!("{OUTPUT}/meetings.jsonl"))?);
    for fold in 0..FOLDS {
        let baseline = Rule {
            mode: 0,
            backend: 0,
            penalty: 0,
            policy: 0,
        };
        for (label, rule) in [
            ("baseline", baseline),
            (
                "rms",
                Rule {
                    mode: NORMALIZED,
                    ..baseline
                },
            ),
            (
                "asnorm",
                Rule {
                    backend: 1,
                    ..baseline
                },
            ),
            (
                "plda",
                Rule {
                    backend: 2,
                    ..baseline
                },
            ),
            (
                "fusion",
                Rule {
                    backend: 3,
                    ..baseline
                },
            ),
            (
                "short",
                Rule {
                    penalty: 1,
                    ..baseline
                },
            ),
            (
                "quality",
                Rule {
                    penalty: 2,
                    ..baseline
                },
            ),
            (
                "overlap",
                Rule {
                    penalty: 4,
                    ..baseline
                },
            ),
            (
                "halves",
                Rule {
                    mode: CONSISTENCY,
                    ..baseline
                },
            ),
            (
                "temporal",
                Rule {
                    mode: TEMPORAL,
                    ..baseline
                },
            ),
            (
                "cluster",
                Rule {
                    mode: CLUSTER,
                    ..baseline
                },
            ),
            (
                "tuned",
                Rule {
                    policy: 2,
                    ..baseline
                },
            ),
            (
                "calibrated",
                Rule {
                    policy: 3,
                    ..baseline
                },
            ),
            (
                "multi45",
                Rule {
                    policy: 1,
                    mode: MULTIPLE,
                    ..baseline
                },
            ),
            (
                "hamming",
                Rule {
                    mode: HAMMING,
                    ..baseline
                },
            ),
            (
                "threshold45",
                Rule {
                    policy: 1,
                    ..baseline
                },
            ),
            (
                "multiple",
                Rule {
                    mode: MULTIPLE,
                    ..baseline
                },
            ),
            (
                "all_live",
                Rule {
                    mode: HAMMING | MULTIPLE | NORMALIZED | TEMPORAL | CONSISTENCY,
                    backend: 3,
                    penalty: 7,
                    policy: 3,
                },
            ),
            (
                "all_offline",
                Rule {
                    mode: 63,
                    backend: 3,
                    penalty: 7,
                    policy: 3,
                },
            ),
            ("selected_live", select(rows, fold, true).rule),
            ("selected_offline", select(rows, fold, false).rule),
        ] {
            let records = &sets[usize::from(rule.mode & NORMALIZED != 0)];
            let end = records.partition_point(|record| scenarios(record.condition) == 0);
            detail(
                &records[..end],
                &backends[rule.mode & HAMMING],
                rule,
                fold,
                label,
                &mut output,
            )?;
        }
    }
    output.flush()?;
    Ok(())
}

pub fn run(mut meetings: Vec<Meeting>, folds: &[usize], stress: bool) -> Result<()> {
    fs::create_dir_all(OUTPUT)?;
    for meeting in &mut meetings {
        corpus::scoring_window(&mut meeting.reference);
    }
    let backends = evaluate::backends()?;
    let sets = [
        load(&meetings, folds, false, stress)?,
        load(&meetings, folds, true, stress)?,
    ];
    sensitivity(&sets)?;
    let rows = (0..32_usize)
        .into_par_iter()
        .flat_map_iter(|index| {
            let normalized = index / 16;
            let mode = index % 16 + normalized * NORMALIZED;
            grid(mode, &sets[normalized], &backends[mode & HAMMING])
        })
        .collect::<Vec<_>>();
    ensure!(rows.len() == 8192, "Incomplete factorial grid");
    write_table(&rows)?;
    selections(&rows, &sets, &backends)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(mode: usize, train: u64, test: u64) -> ResultRow {
        let rates = |correct| Rates {
            enrolled: 100,
            withheld: 100,
            correct,
            ..Rates::default()
        };
        let mut row = ResultRow::new(Rule {
            mode,
            policy: 0,
            backend: 0,
            penalty: 0,
        });
        row.training[0] = rates(train);
        row.training[1] = rates(test);
        row.test[0][0] = rates(test);
        row.test[1][0] = rates(train);
        row
    }

    #[test]
    fn live_selection_ignores_test_scores_and_future_dependent_clustering() {
        let rows = [
            result(0, 30, 95),
            result(MULTIPLE, 70, 10),
            result(CLUSTER, 95, 20),
        ];
        assert_eq!(select(&rows, 0, true).rule.mode, MULTIPLE);
        assert_eq!(select(&rows, 0, false).rule.mode, CLUSTER);
        assert_eq!(select(&rows, 1, true).rule.mode, 0);
    }

    #[test]
    fn normalized_stress_stays_out_of_the_calibration_set() {
        for (index, condition) in NORMALIZED_STRESS.iter().enumerate() {
            assert_eq!(scenarios(condition), index + 4);
            assert_ne!(scenarios(condition), scenarios("normalized"));
            assert_eq!(
                condition.strip_prefix("normalized_"),
                Some(SCENARIOS[index + 4])
            );
        }
    }

    #[test]
    fn sensitivity_separates_boundary_changes_from_embedding_changes() {
        let turn = |start, duration, vector: Vec<f32>| crate::Observation {
            start,
            end: start + 100,
            duration,
            quality: 1.0,
            overlap: false,
            full: Some([vector, vec![0.0, 1.0]]),
            halves: None,
        };
        let original = [
            turn(0, 100, vec![1.0, 0.0]),
            turn(100, 110, vec![0.0, 1.0]),
            turn(200, 100, vec![0.0, 1.0]),
        ];
        let changed = [
            turn(0, 100, vec![0.6, 0.8]),
            turn(100, 120, vec![1.0, 0.0]),
            turn(201, 100, vec![1.0, 0.0]),
        ];
        let mut values = Vec::new();
        matched_scores(&original, &changed, 0, &mut values);
        assert_eq!(values, [0.6]);
    }

    #[test]
    fn balance_weights_strangers_equally_despite_different_speech_times() {
        let strong = Rates {
            enrolled: 10_000,
            correct: 9000,
            withheld: 100,
            false_name: 1,
            wrong: 0,
        };
        let weak = Rates {
            correct: 9300,
            false_name: 6,
            ..strong
        };
        assert!(strong.balance() > weak.balance());
    }
}
