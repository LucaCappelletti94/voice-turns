use anyhow::{Result, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::Path;
use voice_turns::{Engine, Error, SAMPLE_RATE, benchmark};
use voice_turns_meetings::english::{Clip, DIRECTORY};

const PER_SPEAKER: usize = 6;

/// Decimate 32 kHz PCM with a centered Blackman-windowed half-band filter.
fn downsample(audio: &[f32]) -> Vec<f32> {
    let mut taps = [0.0; 16];
    for (index, weight) in taps.iter_mut().enumerate() {
        let angle = std::f64::consts::PI * (2 * index + 1) as f64;
        let window = 0.42 + 0.5 * (angle / 32.0).cos() + 0.08 * (angle / 16.0).cos();
        *weight = (window * (angle / 2.0).sin() / angle) as f32;
    }
    (0..audio.len())
        .step_by(2)
        .map(|center| {
            let mut sample = audio[center] * 0.5;
            for (index, weight) in taps.iter().enumerate() {
                let distance = 2 * index + 1;
                let left = audio
                    .get(center.wrapping_sub(distance))
                    .copied()
                    .unwrap_or_default();
                let right = audio.get(center + distance).copied().unwrap_or_default();
                sample += (left + right) * weight;
            }
            sample
        })
        .collect()
}

fn utterance(text: &str) -> bool {
    text.split_whitespace().count() >= 9
        && text
            .chars()
            .all(|character| character.is_alphabetic() || matches!(character, ' ' | '\''))
}

fn contrast(audio: &[f32]) -> Option<f32> {
    if audio.iter().any(|sample| sample.abs() >= 0.999)
        || benchmark::root_mean_square(audio) < 0.018
    {
        return None;
    }
    let mut levels: Vec<_> = audio
        .as_chunks::<320>()
        .0
        .iter()
        .map(|frame| benchmark::root_mean_square(frame))
        .collect();
    levels.sort_unstable_by(f32::total_cmp);
    let contrast = 20.0
        * (levels[levels.len() * 9 / 10] / levels[levels.len() / 10].max(1.0 / 32768.0)).log10();
    (contrast >= 25.0).then_some(contrast)
}

fn main() -> Result<()> {
    let engine = Engine::calibrated(
        fs::read("models/speaker.onnx")?,
        fs::read("models/segmentation.onnx")?,
    )?;
    let mut selected: BTreeMap<String, Vec<(Clip, Vec<f32>)>> = BTreeMap::new();
    let mut rows = 0;
    let mut eligible = 0;
    for line in include_str!("../edacc.sha256").lines() {
        let (_, filename) = line.split_once("  ").unwrap();
        let file =
            SerializedFileReader::new(File::open(Path::new("fixtures/edacc").join(filename))?)?;
        for record in file.get_row_iter(None)? {
            let record = record?;
            rows += 1;
            let text = record.get_string(1)?;
            if !utterance(text) {
                continue;
            }
            let audio = record.get_group(6)?;
            let mut reader = hound::WavReader::new(audio.get_bytes(0)?.data())?;
            let format = reader.spec();
            ensure!(
                format.channels == 1
                    && format.sample_rate == 32_000
                    && format.bits_per_sample == 16
            );
            if !(160_000..=320_000).contains(&reader.duration()) {
                continue;
            }
            let input = reader
                .samples::<i16>()
                .map(|sample| sample.map(|value| f32::from(value) / 32768.0))
                .collect::<Result<Vec<_>, _>>()?;
            if input.iter().any(|sample| sample.abs() >= 0.999) {
                continue;
            }
            let samples = downsample(&input);
            let Some(contrast_db) = contrast(&samples) else {
                continue;
            };
            let speaker = record.get_string(0)?;
            let choice = selected.entry(speaker.clone()).or_default();
            let quality = benchmark::quality(&samples);
            let position = choice.partition_point(|(clip, _)| clip.quality >= quality);
            if position >= PER_SPEAKER {
                continue;
            }
            match benchmark::enrollment(&engine, &samples) {
                Ok(_) => {}
                Err(Error::Enrollment) => continue,
                Err(error) => return Err(error.into()),
            }
            eligible += 1;
            let recording = audio.get_string(1)?;
            ensure!(
                recording.starts_with("EDACC-")
                    && recording.ends_with(".wav")
                    && !recording.contains('/')
            );
            choice.insert(
                position,
                (
                    Clip {
                        recording: recording.clone(),
                        speaker: speaker.clone(),
                        first_language: record.get_string(5)?.clone(),
                        text: text.clone(),
                        samples: samples.len(),
                        contrast_db,
                        quality,
                    },
                    samples,
                ),
            );
            choice.truncate(PER_SPEAKER);
        }
    }
    ensure!(rows == 9289, "Incomplete EdAcc test split");
    fs::create_dir_all(DIRECTORY)?;
    let mut recordings = HashSet::new();
    let mut clips = Vec::new();
    for (clip, audio) in selected.into_values().flatten() {
        ensure!(
            recordings.insert(clip.recording.clone()),
            "Duplicate {}",
            clip.recording
        );
        let mut writer = hound::WavWriter::create(
            clip.path(),
            hound::WavSpec {
                channels: 1,
                sample_rate: SAMPLE_RATE as u32,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for sample in audio {
            writer.write_sample((sample * 32768.0).round() as i16)?;
        }
        writer.finalize()?;
        clips.push(clip);
    }
    eprintln!(
        "{} selected from {rows} rows, {eligible} passed selection at insertion",
        clips.len()
    );
    fs::write(
        Path::new(DIRECTORY).join("clips.json"),
        serde_json::to_vec_pretty(&clips)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_speech_and_rejects_aliasing() {
        let tone = |frequency: f32| {
            let input: Vec<_> = (0..32_000)
                .map(|index| {
                    (std::f64::consts::TAU * f64::from(frequency) * f64::from(index) / 32_000.0)
                        .sin() as f32
                        * 0.5
                })
                .collect();
            downsample(&input)
        };
        let speech = tone(3_000.0);
        assert_eq!(speech.len(), 16_000);
        assert!((speech[4_002] - 0.35355).abs() < 0.001);
        assert!(benchmark::root_mean_square(&tone(12_000.0)[40..15_960]) < 0.001);
    }

    #[test]
    fn rejects_activity_tags_flat_noise_and_clipping() {
        assert!(utterance("I THINK IT'S BEEN A WHILE SINCE WE LAST MET"));
        assert!(!utterance(
            "I THINK <LAUGH> IT'S BEEN A WHILE SINCE WE LAST MET"
        ));
        let mut audio = vec![0.1; 80_000];
        assert!(contrast(&audio).is_none());
        audio[..16_000].fill(0.001);
        assert!((contrast(&audio).unwrap() - 40.0).abs() < 0.01);
        audio[50_000] = -1.0;
        assert!(contrast(&audio).is_none());
    }
}
