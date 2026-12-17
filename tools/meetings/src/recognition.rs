use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde_json::json;
use voice_turns::{SAMPLE_RATE, Turn, Word, attribution};

use crate::{Audio, Trace, channels, corpus, words};

fn transcribe(
    audio: &[f32],
    turns: &[Turn],
    step_seconds: usize,
    recognize: &mut impl FnMut(&[f32]) -> Result<Vec<Word>>,
) -> Result<Vec<Word>> {
    let step = step_seconds * SAMPLE_RATE;
    let mut output = Vec::new();
    let mut last_end = 0;
    for start in (0..audio.len()).step_by(step) {
        let end = (start + step).min(audio.len());
        let left = start.saturating_sub(SAMPLE_RATE);
        let right = (end + SAMPLE_RATE).min(audio.len());
        let active = &turns[turns.partition_point(|turn| turn.end <= left as u64)..];
        if active.first().is_none_or(|turn| turn.start >= right as u64) {
            continue;
        }
        let window = &audio[left..right];
        let previous_end = last_end;
        for mut word in recognize(window)? {
            ensure!(
                word.end > word.start && word.end <= window.len() as u64,
                "Invalid word bounds {}..{} for {} samples",
                word.start,
                word.end,
                window.len()
            );
            word.start += left as u64;
            word.end += left as u64;
            if !(start as u64..end as u64).contains(&word.start) || word.start < previous_end {
                continue;
            }
            last_end = last_end.max(word.end);
            word.speaker = attribution(active, word.start, word.end);
            output.push(word);
        }
    }
    Ok(output)
}

pub fn compare(model: &str, mut recognize: impl FnMut(&[f32]) -> Result<Vec<Word>>) -> Result<()> {
    let root = Path::new("fixtures/ami");
    let mut meetings = corpus::meetings(root)?;
    if let Some(name) = std::env::args().nth(1) {
        meetings.retain(|meeting| meeting.name == name);
        ensure!(!meetings.is_empty(), "Unknown meeting {name}");
    }
    for mut meeting in meetings {
        corpus::scoring_window(&mut meeting.reference);
        for channel in channels(&meeting.name) {
            let trace = Trace::load(&meeting.name, channel)?;
            let audio = Audio::open(root, &meeting.name, channel)?.samples(corpus::SCORE)?;
            for step in [4, 28] {
                let started = Instant::now();
                let transcript = transcribe(&audio, &trace.turns, step, &mut recognize)
                    .with_context(|| format!("{model} {} {channel} {step}s", meeting.name))?;
                let seconds = started.elapsed().as_secs_f64();
                let counts = words::score(&meeting.reference, &transcript, &trace.enrolled);
                println!(
                    "{}",
                    json!({
                        "model": model, "meeting": meeting.name, "channel": channel,
                        "step_seconds": step, "elapsed_seconds": seconds, "words": counts
                    })
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_turns::{SAMPLE_RATE as RATE, Speaker};

    fn word(start: usize, end: usize) -> Word {
        Word {
            start: start as u64,
            end: end as u64,
            text: "yes".to_owned(),
            speaker: Speaker::Unknown,
        }
    }

    fn known(start: usize, end: usize) -> Turn {
        Turn {
            start: start as u64,
            end: end as u64,
            speaker: Speaker::Known("Alice".into()),
            score: None,
        }
    }

    #[test]
    fn context_is_not_transcribed_twice_and_the_last_word_survives() {
        let audio = vec![0.0; 9 * RATE];
        let mut lengths = Vec::new();
        let result = transcribe(&audio, &[known(0, audio.len())], 4, &mut |samples| {
            lengths.push(samples.len());
            Ok(match lengths.len() {
                1 => vec![word(RATE, 2 * RATE), word(4 * RATE, 5 * RATE)],
                2 => vec![
                    word(0, RATE),
                    word(RATE, 2 * RATE),
                    word(5 * RATE, 6 * RATE),
                ],
                3 => vec![word(RATE, 2 * RATE)],
                _ => panic!("Unexpected window"),
            })
        })
        .unwrap();
        assert_eq!(lengths, [5 * RATE, 6 * RATE, 2 * RATE]);
        assert_eq!(
            result.iter().map(|word| word.start).collect::<Vec<_>>(),
            [16_000, 64_000, 128_000]
        );
        assert_eq!(result[2].end, 144_000);
        assert!(
            result
                .iter()
                .all(|word| word.speaker == Speaker::Known("Alice".into()))
        );
    }

    #[test]
    fn distinct_words_can_share_a_decoder_frame() {
        let audio = vec![0.0; RATE * 4];
        let result = transcribe(&audio, &[known(0, audio.len())], 4, &mut |_| {
            let first = word(0, 100);
            let mut second = word(0, 100);
            second.text = "indeed".into();
            Ok(vec![first, second])
        })
        .unwrap();
        assert_eq!(
            result
                .iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>(),
            ["yes", "indeed"]
        );
    }

    #[test]
    fn silence_and_boundary_duplicates_do_not_inflate_word_count() {
        let audio = vec![0.0; 12 * RATE];
        let mut calls = 0;
        let result = transcribe(&audio, &[known(3 * RATE, 6 * RATE)], 4, &mut |_| {
            calls += 1;
            Ok(if calls == 1 {
                vec![word(3 * RATE, 4 * RATE + 12)]
            } else {
                vec![word(RATE, RATE + 100), word(2 * RATE, 3 * RATE)]
            })
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.len(), 2);
        assert_eq!(result[1].start, 80_000);
    }
}
