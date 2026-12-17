pub mod corpus;
pub mod english;
pub mod recognition;
pub mod speakers;
pub mod words;

use std::fs::{self, File};
use std::io::BufReader;
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use hound::WavReader;
use voice_turns::{SAMPLE_RATE, Turn};

pub const ROOM: &str = "Array1-01";
pub const HEADSETS: &str = "Mix-Headset";

pub fn channels(meeting: &str) -> impl Iterator<Item = &'static str> {
    std::iter::once(ROOM).chain(meeting.starts_with("EN2002").then_some(HEADSETS))
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Trace {
    pub enrolled: Vec<String>,
    pub turns: Vec<Turn>,
}

impl Trace {
    fn path(meeting: &str, channel: &str) -> PathBuf {
        Path::new("target/ami-turns").join(format!("{meeting}.{channel}.json"))
    }

    pub fn load(meeting: &str, channel: &str) -> Result<Self> {
        let path = Self::path(meeting, channel);
        Ok(serde_json::from_slice(
            &fs::read(&path).with_context(|| path.display().to_string())?,
        )?)
    }

    pub fn save(&self, meeting: &str, channel: &str) -> Result<()> {
        let path = Self::path(meeting, channel);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, serde_json::to_vec(self)?)?;
        Ok(())
    }
}

pub struct Audio(WavReader<BufReader<File>>);

impl Audio {
    pub fn open(root: &Path, meeting: &str, channel: &str) -> Result<Self> {
        let path = root.join(format!("{meeting}.{channel}.wav"));
        let reader = WavReader::open(&path).with_context(|| path.display().to_string())?;
        let format = reader.spec();
        ensure!(
            format.channels == 1
                && format.sample_rate == SAMPLE_RATE as u32
                && format.bits_per_sample == 16
                && format.sample_format == hound::SampleFormat::Int,
            "Expected mono 16 kHz PCM16"
        );
        Ok(Self(reader))
    }

    pub fn samples(&mut self, range: Range<u64>) -> Result<Vec<f32>> {
        ensure!(
            range.end <= u64::from(self.0.duration()),
            "Truncated recording"
        );
        self.0.seek(range.start.try_into()?)?;
        let count = usize::try_from(range.end - range.start)?;
        let audio = self
            .0
            .samples::<i16>()
            .take(count)
            .map(|sample| sample.map(|value| f32::from(value) / 32768.0))
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(audio.len() == count, "Short read");
        Ok(audio)
    }
}

pub struct Reference {
    pub start: u64,
    pub end: u64,
    pub speaker: String,
    pub text: String,
}
