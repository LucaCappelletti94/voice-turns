use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use voice_turns::benchmark::{self, CONTEXT, STEP, Window};
use voice_turns::{Engine, Error, SAMPLE_RATE};
use voice_turns_meetings::corpus::{self, Meeting, SCORE};
use voice_turns_meetings::{Audio, ROOM, Trace, channels};

use crate::{CACHE, Observation, Profile, Track, Views, acoustics, visible};

fn engine() -> Result<Engine> {
    Ok(Engine::new(
        fs::read("models/speaker.onnx")?,
        fs::read("models/segmentation.onnx")?,
    )?)
}

fn views(engine: &Engine, audio: &[f32]) -> Result<Views> {
    Ok([
        benchmark::embedding(engine, audio, Window::Povey)?,
        benchmark::embedding(engine, audio, Window::Hamming)?,
    ])
}

fn entries(path: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = fs::read_dir(path)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort_unstable();
    Ok(paths)
}

pub fn cohort() -> Result<()> {
    let engine = engine()?;
    let mut voices = Vec::new();
    for directory in entries(Path::new("fixtures/cohort"))? {
        let mut clips = Vec::new();
        for path in entries(&directory)? {
            let mut reader = hound::WavReader::open(path)?;
            ensure!(
                reader.spec().channels == 1 && reader.spec().sample_rate == SAMPLE_RATE as u32,
                "Invalid cohort format"
            );
            let audio = reader
                .samples::<i16>()
                .map(|sample| Ok(f32::from(sample?) / 32768.0))
                .collect::<Result<Vec<_>>>()?;
            clips.push(views(&engine, &audio)?);
        }
        ensure!(
            clips.len() == 6,
            "Expected six independent clips per background speaker"
        );
        voices.push(clips);
    }
    ensure!(voices.len() == 40, "Expected 40 background voices");
    fs::create_dir_all(CACHE)?;
    fs::write(format!("{CACHE}/cohort.json"), serde_json::to_vec(&voices)?)?;
    Ok(())
}

fn profiles(
    engine: &Engine,
    meeting: &Meeting,
    audio: &mut Audio,
    names: &[String],
    normalize: bool,
) -> Result<Vec<Profile>> {
    let mut profiles = Vec::new();
    for name in names {
        let mut clips = Vec::new();
        let candidates = corpus::enrollment_candidates(&meeting.reference, name);
        ensure!(
            candidates.first() == corpus::enrollment(&meeting.reference, name).as_ref(),
            "Enrollment mismatch"
        );
        for (index, passage) in candidates.into_iter().enumerate() {
            let samples = audio.samples(passage)?;
            let mut speech = match benchmark::enrollment(engine, &samples) {
                Ok(speech) => speech,
                Err(Error::Enrollment) if index > 0 => continue,
                Err(error) => return Err(error.into()),
            };
            if normalize {
                acoustics::normalize(&mut speech);
            }
            clips.push(views(engine, &speech)?);
            if clips.len() == 3 {
                break;
            }
        }
        ensure!(!clips.is_empty(), "Missing enrollment for {name}");
        profiles.push(Profile {
            name: name.clone(),
            clips,
        });
    }
    Ok(profiles)
}

fn observations(engine: &Engine, samples: &[f32], normalize: bool) -> Result<Vec<Observation>> {
    let mut turns = Vec::new();
    let mut buffer = Vec::new();
    for start in (0..samples.len()).step_by(STEP) {
        let left = start.saturating_sub(CONTEXT);
        let end = (start + STEP).min(samples.len());
        let window = &samples[left..(end + CONTEXT).min(samples.len())];
        let window = if normalize {
            buffer.clear();
            buffer.extend_from_slice(window);
            acoustics::normalize(&mut buffer);
            &buffer[..]
        } else {
            window
        };
        for (region, overlap) in benchmark::regions(engine, window)? {
            let Some(visible) = visible(region.start + left..region.end + left, start..end) else {
                continue;
            };
            let speech = &window[region];
            let usable = !overlap && speech.len() >= SAMPLE_RATE * 3 / 4;
            let full = usable.then(|| views(engine, speech)).transpose()?;
            let halves = if usable && speech.len() >= SAMPLE_RATE * 3 / 2 {
                let (first, second) = speech.split_at(speech.len() / 2);
                Some([views(engine, first)?, views(engine, second)?])
            } else {
                None
            };
            turns.push(Observation {
                start: visible.start as u64,
                end: visible.end as u64,
                duration: speech.len() as u64,
                overlap,
                quality: if usable {
                    acoustics::quality(speech)
                } else {
                    0.0
                },
                full,
                halves,
            });
        }
    }
    Ok(turns)
}

pub fn recording(meeting: &Meeting, condition: &str) -> Result<()> {
    let root = Path::new("fixtures/ami");
    let engine = engine()?;
    let name = &meeting.name;
    let normalize = condition == "normalized" || condition.starts_with("normalized_");
    fs::create_dir_all(CACHE)?;
    for channel in channels(name)
        .filter(|channel| *channel == ROOM || matches!(condition, "original" | "normalized"))
    {
        let mut reader = Audio::open(root, name, channel)?;
        let trace = Trace::load(name, channel)?;
        let mut samples = reader.samples(SCORE)?;
        match condition.strip_prefix("normalized_").unwrap_or(condition) {
            "original" | "normalized" => (),
            "quiet" => acoustics::gain(&mut samples, -20.0),
            "loud" => acoustics::gain(&mut samples, 12.0),
            "noise" => acoustics::noise(&mut samples),
            "reverb" => acoustics::reverb(&mut samples),
            "clip" => acoustics::clip(&mut samples),
            "combined" => {
                acoustics::reverb(&mut samples);
                acoustics::noise(&mut samples);
                acoustics::clip(&mut samples);
            }
            _ => anyhow::bail!("Unknown condition {condition}"),
        }
        let profiles = if matches!(condition, "original" | "normalized") {
            profiles(&engine, meeting, &mut reader, &trace.enrolled, normalize)?
        } else {
            let source = if normalize { "normalized" } else { "original" };
            let input = fs::read(format!("{CACHE}/{source}.{name}.{channel}.json"))?;
            serde_json::from_slice::<Track>(&input)?.profiles
        };
        let turns = observations(&engine, &samples, normalize)
            .with_context(|| format!("{name} {channel} {condition}"))?;
        if condition == "original" {
            ensure!(
                turns.len() == trace.turns.len(),
                "Segmentation count mismatch"
            );
            for (turn, original) in turns.iter().zip(&trace.turns) {
                ensure!(
                    (turn.start, turn.end) == (original.start, original.end),
                    "Segmentation boundary mismatch"
                );
                let score = turn.full.as_ref().and_then(|vector| {
                    profiles
                        .iter()
                        .map(|profile| {
                            vector[0]
                                .iter()
                                .zip(&profile.clips[0][0])
                                .map(|(left, right)| left * right)
                                .sum::<f32>()
                        })
                        .max_by(f32::total_cmp)
                });
                ensure!(
                    score == original.score,
                    "{name} {} expected {:?} got {score:?}",
                    turn.start,
                    original.score
                );
            }
        }
        let track = Track {
            meeting: name.clone(),
            channel: channel.to_owned(),
            profiles,
            turns,
        };
        let file = format!("{CACHE}/{condition}.{name}.{channel}.json");
        let temporary = format!("{file}.part");
        fs::write(&temporary, serde_json::to_vec(&track)?)?;
        fs::rename(temporary, file)?;
        eprintln!("{condition} {name} {channel} {} turns", track.turns.len());
    }
    Ok(())
}
