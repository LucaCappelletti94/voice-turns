use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use parakeet_rs::{ExecutionConfig, ParakeetTDT, TimestampMode, Transcriber};
use voice_turns::{Speaker, Word};

static ENVIRONMENT: Mutex<Option<parakeet_rs::ort::environment::Environment>> = Mutex::new(None);

pub struct Recognizer {
    model: ParakeetTDT,
}

impl Recognizer {
    pub fn load(directory: &Path) -> Result<Self> {
        let mut environment = ENVIRONMENT
            .lock()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        if environment.is_none() {
            *environment = Some(parakeet_rs::ort::init().build()?);
        }
        let configuration = ExecutionConfig::new()
            .with_environment(environment.as_ref().unwrap().clone())
            .with_intra_threads(4)
            .with_inter_threads(1);
        Ok(Self {
            model: ParakeetTDT::from_pretrained(directory, Some(configuration))
                .context("Loading Parakeet TDT")?,
        })
    }

    pub fn recognize(&mut self, audio: &[f32]) -> Result<Vec<Word>> {
        anyhow::ensure!(!audio.is_empty(), "Expected nonempty audio");
        let length = u64::try_from(audio.len())?;
        let result =
            self.model
                .transcribe_samples(audio.to_vec(), 16_000, 1, Some(TimestampMode::Words))?;
        let mut words: Vec<Word> = Vec::with_capacity(result.tokens.len());
        for token in result.tokens {
            if token.text.is_empty() || token.text == "<unk>" {
                continue;
            }
            let (start, end) = word_bounds(token.start, token.end, length);
            if token
                .text
                .chars()
                .all(|character| character.is_ascii_punctuation())
                && let Some(previous) = words.last_mut()
            {
                previous.text.push_str(&token.text);
                previous.end = previous.end.max(end);
            } else {
                words.push(Word {
                    start,
                    end,
                    text: token.text,
                    speaker: Speaker::Unknown,
                });
            }
        }
        Ok(words)
    }
}

fn word_bounds(start: f32, end: f32, length: u64) -> (u64, u64) {
    let start = sample_offset(start).min(length - 1);
    let end = sample_offset(end).min(length).max(start + 1);
    (start, end)
}

fn sample_offset(seconds: f32) -> u64 {
    let samples = (f64::from(seconds) * 16_000.0).round();
    debug_assert!(samples.is_finite() && (0.0..18_446_744_073_709_551_616.0).contains(&samples));
    samples as u64 // Quantize model times to the nearest audio sample.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_padded_times_and_keeps_zero_duration_words() {
        assert_eq!(word_bounds(4.96, 5.12, 80_123), (79_360, 80_123));
        assert_eq!(word_bounds(5.12, 5.12, 80_123), (80_122, 80_123));
        assert_eq!(word_bounds(0.08, 0.08, 80_123), (1280, 1281));
    }

    #[test]
    fn rounds_frame_times_to_samples() {
        assert_eq!(sample_offset(0.08), 1280);
        assert_eq!(sample_offset(1.36), 21760);
    }
}
