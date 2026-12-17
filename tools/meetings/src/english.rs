use crate::{Reference, words};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::Path;
use voice_turns::{SAMPLE_RATE, Word};

pub const DIRECTORY: &str = "target/english";
pub const STEPS: [usize; 3] = [4, 8, 0];

#[derive(Serialize, Deserialize)]
pub struct Clip {
    pub recording: String,
    pub speaker: String,
    pub first_language: String,
    pub text: String,
    pub samples: usize,
    pub contrast_db: f32,
    pub quality: f32,
}

impl Clip {
    pub fn path(&self) -> std::path::PathBuf {
        Path::new(DIRECTORY).join(&self.recording)
    }

    pub fn audio(&self) -> Result<Vec<f32>> {
        let mut reader = hound::WavReader::open(self.path())?;
        ensure!(reader.spec().sample_rate == SAMPLE_RATE as u32 && reader.spec().channels == 1);
        let audio = reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| f32::from(value) / 32768.0))
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(audio.len() == self.samples, "Truncated {}", self.recording);
        Ok(audio)
    }

    pub fn report(&self, model: &str, step: usize, hypothesis: &[Word]) {
        let reference: Vec<_> = self
            .text
            .split_whitespace()
            .map(|text| Reference {
                start: 0,
                end: self.samples as u64,
                speaker: String::new(),
                text: text.to_owned(),
            })
            .collect();
        let counts = words::score(&reference, hypothesis, &[]);
        println!(
            "{}",
            json!({
                "recording": self.recording, "speaker": self.speaker,
                "english_first": self.first_language.ends_with("English"),
                "model": model, "step_seconds": step, "reference_words": counts.reference_words,
                "substitutions": counts.substitutions, "deletions": counts.deletions,
                "insertions": counts.insertions,
                "hypothesis": hypothesis.iter().map(|word| word.text.as_str()).collect::<Vec<_>>().join(" ")
            })
        );
    }
}

pub fn clips() -> Result<Vec<Clip>> {
    let clips: Vec<Clip> =
        serde_json::from_slice(&fs::read(Path::new(DIRECTORY).join("clips.json"))?)?;
    ensure!(!clips.is_empty(), "No clips selected");
    Ok(clips)
}

/// A zero step scores the entire utterance. Other steps reserve one second of context on each side.
pub fn transcribe_many<const COUNT: usize>(
    audio: &[f32],
    seconds: usize,
    mut recognize: impl FnMut(&[f32]) -> Result<[Vec<Word>; COUNT]>,
) -> Result<[Vec<Word>; COUNT]> {
    if seconds == 0 {
        return recognize(audio);
    }
    let step = seconds * SAMPLE_RATE;
    let mut output: [Vec<Word>; COUNT] = std::array::from_fn(|_| Vec::new());
    let mut start = 0;
    while start < audio.len() {
        let left = start.saturating_sub(SAMPLE_RATE);
        let end = if start + step + SAMPLE_RATE <= audio.len() {
            start + step
        } else {
            audio.len()
        };
        let right = (end + SAMPLE_RATE).min(audio.len());
        let window = &audio[left..right];
        for (transcript, words) in output.iter_mut().zip(recognize(window)?) {
            let previous_end = transcript.last().map_or(0, |word| word.end);
            for mut word in words {
                ensure!(
                    word.end > word.start && word.end <= window.len() as u64,
                    "Invalid decoder interval"
                );
                word.start += left as u64;
                word.end += left as u64;
                if (start as u64..end as u64).contains(&word.start) && word.start >= previous_end {
                    transcript.push(word);
                }
            }
        }
        start = end;
    }
    Ok(output)
}

fn transcribe(
    audio: &[f32],
    seconds: usize,
    mut recognize: impl FnMut(&[f32]) -> Result<Vec<Word>>,
) -> Result<Vec<Word>> {
    let [words] = transcribe_many(audio, seconds, |window| Ok([recognize(window)?]))?;
    Ok(words)
}

pub fn compare(model: &str, mut recognize: impl FnMut(&[f32]) -> Result<Vec<Word>>) -> Result<()> {
    for clip in clips()? {
        let audio = clip.audio()?;
        let whole = recognize(&audio).with_context(|| clip.recording.clone())?;
        for step in STEPS {
            if step == 0 || audio.len() < (step + 1) * SAMPLE_RATE {
                clip.report(model, step, &whole);
            } else {
                let words = transcribe(&audio, step, &mut recognize)
                    .with_context(|| clip.recording.clone())?;
                clip.report(model, step, &words);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_turns::{SAMPLE_RATE as RATE, Speaker};

    #[test]
    fn keeps_subsecond_tail_with_last_update_and_removes_duplicate_context() -> Result<()> {
        let audio = vec![0.0; 8 * RATE + 4_000];
        let mut lengths = Vec::new();
        let words = transcribe(&audio, 4, |window| {
            lengths.push(window.len());
            let word = |start, end| Word {
                start,
                end,
                speaker: Speaker::Unknown,
                text: "yes".to_owned(),
            };
            Ok(if lengths.len() == 1 {
                vec![word(62_000, 65_000), word(66_000, 67_000)]
            } else {
                vec![
                    word(16_000, 17_000),
                    word(18_000, 19_000),
                    word(82_000, 84_000),
                ]
            })
        })?;
        assert_eq!(lengths, [80_000, 84_000]);
        assert_eq!(
            words.iter().map(|word| word.start).collect::<Vec<_>>(),
            [62_000, 66_000, 130_000]
        );
        Ok(())
    }

    #[test]
    fn one_full_second_of_lookahead_triggers_commit() -> Result<()> {
        let mut lengths = Vec::new();
        transcribe(&vec![0.0; 5 * RATE], 4, |window| {
            lengths.push(window.len());
            Ok(Vec::new())
        })?;
        assert_eq!(lengths, [5 * RATE, 2 * RATE]);
        Ok(())
    }
}
