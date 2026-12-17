mod beam;
mod frontend;

use anyhow::{Context, Result, ensure};
use frontend::Frontend;
use rayon::prelude::*;
use serde::Serialize;
use std::fs;
use voice_turns::{
    Engine, Phonon, SAMPLE_RATE, Word,
    benchmark::{self, English},
};
use voice_turns_meetings::english::{self, Clip, STEPS};

#[derive(Default, Serialize)]
struct Difference {
    samples: usize,
    squared_error: f64,
    interior_samples: usize,
    interior_squared_error: f64,
    maximum: f32,
}

fn difference(current: &[f32], reference: &[f32]) -> Difference {
    let frames = current.len() / 80;
    let reference_frames = reference.len() / 80;
    let mut result = Difference::default();
    for (row, target) in current
        .chunks_exact(frames)
        .zip(reference.chunks_exact(reference_frames))
    {
        for (frame, (left, right)) in row.iter().zip(target).enumerate() {
            let error = (left - right).abs();
            let squared = f64::from(error).powi(2);
            result.maximum = result.maximum.max(error);
            result.squared_error += squared;
            result.samples += 1;
            if frame >= 2 && frame + 2 < frames.min(reference_frames) {
                result.interior_squared_error += squared;
                result.interior_samples += 1;
            }
        }
    }
    result
}

const MODES: [&str; 7] = [
    "conformer",
    "beam8",
    "beam32",
    "zero",
    "reflect",
    "reflect-beam32",
    "dither",
];

fn recognize(
    model: &English,
    frontend: &Frontend,
    samples: &[f32],
    recording: Option<&str>,
) -> Result<[Vec<Word>; MODES.len()]> {
    let features = English::features(samples)?;
    let reference = frontend.features(samples);
    let zero = frontend.zero_padded(samples);
    let dithered = frontend.dithered(samples);
    if let Some(recording) = recording {
        eprintln!(
            "{}",
            serde_json::json!({
                "recording": recording, "frames": features.len() / 80, "reference_frames": reference.len() / 80,
                "zero": difference(&features, &zero), "reflect": difference(&features, &reference),
                "dither": difference(&features, &dithered)
            })
        );
    }
    let duration = u64::try_from(samples.len())?;
    let probabilities = model.log_probs(&features)?;
    let reflected = model.log_probs(&reference)?;
    for scores in [&probabilities, &reflected] {
        ensure!(
            scores.as_chunks::<1025>().0.iter().all(|frame| {
                (frame.iter().map(|value| value.exp()).sum::<f32>() - 1.0).abs() < 0.001
            }),
            "Expected normalized frame log probabilities"
        );
    }
    let search =
        |scores: &[f32], width| model.aligned_words(&beam::decode(scores, width), duration);
    Ok([
        model.greedy(&probabilities, duration),
        search(&probabilities, 8),
        search(&probabilities, 32),
        model.greedy(&model.log_probs(&zero)?, duration),
        model.greedy(&reflected, duration),
        search(&reflected, 32),
        model.greedy(&model.log_probs(&dithered)?, duration),
    ])
}

fn score(engine: &Engine, model: &English, frontend: &Frontend, clip: &Clip) -> Result<()> {
    let audio = clip.audio()?;
    clip.report(
        "live",
        benchmark::STEP / SAMPLE_RATE,
        &engine.analyze(&audio)?.words,
    );
    let whole = recognize(model, frontend, &audio, Some(&clip.recording))?;
    for step in STEPS {
        let windowed;
        let words = if step == 0 || audio.len() < (step + 1) * SAMPLE_RATE {
            &whole
        } else {
            windowed = english::transcribe_many(&audio, step, |window| {
                recognize(model, frontend, window, None)
            })?;
            &windowed
        };
        for (mode, transcript) in MODES.into_iter().zip(words) {
            clip.report(mode, step, transcript);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut engine = Engine::calibrated(
        fs::read("models/speaker.onnx")?,
        fs::read("models/segmentation.onnx")?,
    )?;
    engine.enable_english(Phonon::load(&fs::read("models/phonon-2.bps.tar.zst")?)?);
    let conformer = English::load(
        fs::read("models/english.onnx")?,
        &fs::read_to_string("models/tokens.txt")?,
    )?;
    let frontend = Frontend::new();
    let mut clips = english::clips()?;
    if let Some(recording) = std::env::args().nth(1) {
        clips.retain(|clip| clip.recording == recording);
        ensure!(clips.len() == 1, "Unknown recording {recording}");
    }
    clips.par_iter().try_for_each(|clip| {
        score(&engine, &conformer, &frontend, clip).with_context(|| clip.recording.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolates_edge_errors_and_missing_final_frames_per_band() {
        let mut current = vec![0.0; 80 * 6];
        let mut reference = vec![0.0; 80 * 7];
        for band in 0..80 {
            current[6 * band..6 * band + 6].fill(band as f32);
            reference[7 * band..7 * band + 7].fill(band as f32);
            reference[7 * band + 6] = 100.0;
        }
        current[0] = 2.0;
        current[8] = 4.0;
        let errors = difference(&current, &reference);
        assert_eq!(errors.samples, 480);
        assert_eq!(errors.squared_error, 13.0);
        assert_eq!(errors.interior_squared_error, 9.0);
    }
}
