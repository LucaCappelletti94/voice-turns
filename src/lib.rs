#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

#[cfg(any(feature = "gpu", all(feature = "webgl", target_arch = "wasm32")))]
mod choice;
#[cfg(feature = "benchmark")]
mod conformer;
#[cfg(feature = "benchmark")]
mod english;
mod phonon;
mod resnet;
mod segmentation;
mod speakers;
mod stream;
mod weights;

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub use choice::Native;
#[cfg(any(feature = "gpu", all(feature = "webgl", target_arch = "wasm32")))]
pub use choice::{Platform, software_renderer};
use kaldi_fbank::{FbankOptions, OnlineFbank};
pub use phonon::{Backend, Encoder, Phonon};
use serde::{Deserialize, Serialize};
#[cfg(feature = "benchmark")]
pub use speakers::benchmark;
use speakers::{Recognizer, Scoring};
pub use stream::{Finalized, Segment, Stream};

pub const SAMPLE_RATE: usize = phonon_core::SAMPLE_RATE;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Model(String),
    #[error("Expected finite mono samples at 16 kHz")]
    Audio,
    #[error("Use a unique, nonempty speaker name")]
    Name,
    #[error(
        "Enroll one speaker with at least two seconds of clear speech in a clip up to ten seconds long"
    )]
    Enrollment,
    #[error("{0}")]
    Encoder(String),
}

fn model_error(error: impl core::fmt::Display) -> Error {
    Error::Model(error.to_string())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Speaker {
    Known(String),
    Unknown,
    Ambiguous,
    Overlap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub start: u64,
    pub end: u64,
    pub speaker: Speaker,
    pub score: Option<f32>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Word {
    pub start: u64,
    pub end: u64,
    pub text: String,
    pub speaker: Speaker,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Transcript {
    pub turns: Vec<Turn>,
    pub words: Vec<Word>,
}

impl Transcript {
    pub fn append(&mut self, other: Self) {
        self.turns.extend(other.turns);
        self.words.extend(other.words);
    }
}

pub struct Engine {
    recognizer: std::sync::Arc<Recognizer>,
    english: Option<std::sync::Arc<Phonon>>,
}

impl Engine {
    pub fn new(speaker: Vec<u8>, segmentation: Vec<u8>) -> Result<Self, Error> {
        Self::with_scoring(speaker, segmentation, Scoring::Cosine)
    }

    /// Uses Hamming features and the AMI calibration for the demo's WeSpeaker model.
    pub fn calibrated(speaker: Vec<u8>, segmentation: Vec<u8>) -> Result<Self, Error> {
        Self::with_scoring(speaker, segmentation, Scoring::Calibrated)
    }

    fn with_scoring(
        speaker: Vec<u8>,
        segmentation: Vec<u8>,
        scoring: Scoring,
    ) -> Result<Self, Error> {
        Ok(Self {
            recognizer: Recognizer::new(speaker, segmentation, scoring)?.into(),
            english: None,
        })
    }

    /// Enables Phonon-2 for [`Engine::analyze`] and English segments in subsequent streams.
    /// Multiple engines can share the same model.
    pub fn enable_english(&mut self, model: impl Into<std::sync::Arc<Phonon>>) {
        self.english = Some(model.into());
    }

    pub fn enroll(&mut self, name: &str, samples: &[f32]) -> Result<(), Error> {
        std::sync::Arc::get_mut(&mut self.recognizer)
            .ok_or_else(|| Error::Model("Finish recognition before enrolling".into()))?
            .enroll(name, samples)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.recognizer.names()
    }

    /// Drops every enrolled voice.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Model`] while a stream is open.
    pub fn forget(&mut self) -> Result<(), Error> {
        std::sync::Arc::get_mut(&mut self.recognizer)
            .ok_or_else(|| Error::Model("Finish recognition before forgetting voices".into()))?
            .forget();
        Ok(())
    }

    /// Drops the voice enrolled under `name`, returning whether one was.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Model`] while a stream is open.
    pub fn forget_voice(&mut self, name: &str) -> Result<bool, Error> {
        Ok(std::sync::Arc::get_mut(&mut self.recognizer)
            .ok_or_else(|| Error::Model("Finish recognition before forgetting a voice".into()))?
            .forget_voice(name))
    }

    /// Opens a stream with English segments when Phonon-2 is enabled.
    pub fn stream(&self) -> Stream {
        self.stream_with_english(self.english.is_some())
    }

    /// Opens a stream that cuts English segments when `enabled`, for any [`Phonon`] to transcribe.
    pub fn stream_with_english(&self, enabled: bool) -> Stream {
        Stream::new(std::sync::Arc::clone(&self.recognizer), enabled)
    }

    /// Finalizes every turn of `samples` and transcribes them on the CPU when English is enabled.
    pub fn analyze(&self, samples: &[f32]) -> Result<Transcript, Error> {
        let mut stream = self.stream();
        let mut finalized = stream.push(samples)?;
        finalized.append(stream.finish()?);
        let mut words = Vec::new();
        if let Some(model) = &self.english {
            let mut encoder = Encoder::cpu();
            for segment in &finalized.segments {
                words.extend(pollster::block_on(model.transcribe(segment, &mut encoder))?);
            }
        }
        Ok(Transcript {
            turns: finalized.turns,
            words,
        })
    }
}

/// Attributes a word's half-open sample interval to the speakers active during it.
pub fn attribution(turns: &[Turn], start: u64, end: u64) -> Speaker {
    let mut matched = None;
    let mut conflict = false;
    for turn in turns
        .iter()
        .filter(|turn| turn.start < end && turn.end > start)
    {
        if turn.speaker == Speaker::Overlap {
            return Speaker::Overlap;
        }
        if matched.is_some_and(|speaker| speaker != &turn.speaker) {
            conflict = true;
        }
        matched = Some(&turn.speaker);
    }
    if conflict {
        Speaker::Ambiguous
    } else {
        matched.cloned().unwrap_or(Speaker::Unknown)
    }
}

fn speaker_features(samples: &[f32], window: kaldi_fbank::WindowType) -> OnlineFbank {
    let mut options = FbankOptions::default();
    options.frame_opts.window_type = window;
    options.frame_opts.dither = 0.0;
    options.frame_opts.snip_edges = true;
    options.mel_opts.num_bins = 80;
    let mut filter = OnlineFbank::new(options);
    for chunk in samples.chunks(1024) {
        let mut scaled = [0.0; 1024];
        for (value, sample) in scaled.iter_mut().zip(chunk) {
            *value = sample * 32768.0;
        }
        filter.accept_waveform(16000.0, &scaled[..chunk.len()]);
    }
    filter.input_finished();
    filter
}

fn best(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .unwrap()
        .0
}
