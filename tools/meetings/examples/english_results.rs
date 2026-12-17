use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use voice_turns_meetings::english::{DIRECTORY, clips};

#[derive(serde::Deserialize)]
struct ResultRow {
    recording: String,
    speaker: String,
    model: String,
    step_seconds: usize,
    reference_words: i64,
    substitutions: i64,
    deletions: i64,
    insertions: i64,
}

impl ResultRow {
    fn edits(&self) -> i64 {
        self.substitutions + self.deletions + self.insertions
    }
}

#[derive(Clone, Copy, Default, derive_more::AddAssign)]
struct Change {
    words: i64,
    edits: i64,
}

impl Change {
    fn points(self) -> f64 {
        100.0 * self.edits as f64 / self.words as f64
    }
}

/// Resample whole conversations so every comparison keeps both speakers and all paired clips together.
fn interval(conversations: &[Change]) -> (f64, f64, f64) {
    let mut total = Change::default();
    for &conversation in conversations {
        total += conversation;
    }
    let mut state = 0x564f494345u64;
    let mut draws = Vec::with_capacity(10_000);
    for _ in 0..10_000 {
        let mut sample = Change::default();
        for _ in conversations {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sample += conversations[state as usize % conversations.len()];
        }
        draws.push(sample.points());
    }
    draws.sort_unstable_by(f64::total_cmp);
    (total.points(), draws[249], draws[9749])
}

fn main() -> Result<()> {
    let clips = clips()?;
    let mut runs = BTreeMap::<(String, usize), BTreeMap<String, ResultRow>>::new();
    for name in ["conformer", "parakeet", "whisper"] {
        let file = Path::new(DIRECTORY).join(format!("{name}.jsonl"));
        for line in fs::read_to_string(file)?.lines() {
            let row: ResultRow = serde_json::from_str(line)?;
            let run = runs
                .entry((row.model.clone(), row.step_seconds))
                .or_default();
            ensure!(
                run.insert(row.recording.clone(), row).is_none(),
                "Repeated clip"
            );
        }
    }
    ensure!(runs.len() == 34, "Incomplete model grid");
    for run in runs.values() {
        ensure!(run.len() == clips.len(), "Incomplete clip grid");
        for clip in &clips {
            let row = run.get(&clip.recording).context("Unmatched clip")?;
            ensure!(
                row.speaker == clip.speaker
                    && row.reference_words == clip.text.split_whitespace().count() as i64,
                "Mismatched reference for {}",
                clip.recording
            );
        }
    }
    println!(
        "Group,Model,Step seconds (0 = whole),Conversations,Speakers,Clips,Words,Substitutions,Deletions,Insertions,WER %,Comparison model,Comparison step seconds,Delta pp,Paired 95% low,Paired 95% high"
    );
    for (group, english_first) in [
        ("All", None),
        ("English L1", Some(true)),
        ("Other L1", Some(false)),
    ] {
        let subset: Vec<_> = clips
            .iter()
            .filter(|clip| {
                english_first.is_none_or(|first| clip.first_language.ends_with("English") == first)
            })
            .collect();
        let speakers = subset
            .iter()
            .map(|clip| &clip.speaker)
            .collect::<BTreeSet<_>>()
            .len();
        for ((model, step), run) in &runs {
            let comparison = if *step != 4 {
                (model.clone(), 4)
            } else if model == "conformer" {
                ("live".to_owned(), 4)
            } else {
                ("conformer".to_owned(), 4)
            };
            let baseline = runs.get(&comparison).context("Missing baseline")?;
            let mut conversations = BTreeMap::<_, Change>::new();
            let (mut words, mut substitutions, mut deletions, mut insertions) = (0, 0, 0, 0);
            for clip in &subset {
                let row = &run[&clip.recording];
                let conversation = clip.speaker.rsplit_once('-').context("Invalid speaker")?.0;
                words += row.reference_words;
                substitutions += row.substitutions;
                deletions += row.deletions;
                insertions += row.insertions;
                *conversations.entry(conversation).or_default() += Change {
                    words: row.reference_words,
                    edits: row.edits() - baseline[&clip.recording].edits(),
                };
            }
            let count = conversations.len();
            let (delta, lower, upper) = interval(&conversations.into_values().collect::<Vec<_>>());
            let rate = 100.0 * (substitutions + deletions + insertions) as f64 / words as f64;
            println!(
                "{group},{model},{step},{count},{speakers},{},{words},{substitutions},{deletions},{insertions},{rate:.2},{},{},{delta:.2},{lower:.2},{upper:.2}",
                subset.len(),
                comparison.0,
                comparison.1
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_percentage_points_with_word_weighting_and_pairing() {
        let changes = [
            Change {
                words: 100,
                edits: -10,
            },
            Change {
                words: 10,
                edits: 5,
            },
        ];
        let (estimate, lower, upper) = interval(&changes);
        assert!((estimate + 500.0 / 110.0).abs() < 0.00001);
        assert_eq!((lower, upper), (-10.0, 50.0));
    }

    #[test]
    fn opposite_changes_within_one_conversation_cancel_in_every_resample() {
        let mut conversation = Change::default();
        conversation += Change {
            words: 8,
            edits: -3,
        };
        conversation += Change {
            words: 20,
            edits: 3,
        };
        assert_eq!(interval(&[conversation]), (0.0, 0.0, 0.0));
    }
}
