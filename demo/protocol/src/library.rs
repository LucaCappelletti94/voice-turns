use crate::{Backend, Failure, RATE, Segment};
use voice_turns::{Speaker, Turn, Word};

impl From<voice_turns::Backend> for Backend {
    fn from(backend: voice_turns::Backend) -> Self {
        match backend {
            voice_turns::Backend::Cpu => Self::Cpu,
            voice_turns::Backend::Gpu => Self::Gpu,
            voice_turns::Backend::WebGl => Self::WebGl,
        }
    }
}

impl From<Backend> for voice_turns::Backend {
    fn from(backend: Backend) -> Self {
        match backend {
            Backend::Cpu => Self::Cpu,
            Backend::Gpu => Self::Gpu,
            Backend::WebGl => Self::WebGl,
        }
    }
}

impl From<voice_turns::Error> for Failure {
    fn from(error: voice_turns::Error) -> Self {
        Self::Engine(error.to_string())
    }
}

/// Converts a sample offset in the recording to seconds.
pub fn seconds(offset: u64) -> Result<f64, Failure> {
    u32::try_from(offset)
        .map(|samples| f64::from(samples) / RATE as f64)
        .map_err(|_| Failure::Channel)
}

impl Segment {
    fn new(
        start: u64,
        end: u64,
        speaker: Speaker,
        score: Option<f32>,
        text: Option<String>,
    ) -> Result<Self, Failure> {
        let speaker = match speaker {
            Speaker::Known(name) => name,
            Speaker::Unknown => "Unknown".into(),
            Speaker::Overlap => "Overlap".into(),
            Speaker::Ambiguous => "Ambiguous".into(),
        };
        Ok(Self {
            start: seconds(start)?,
            end: seconds(end)?,
            speaker,
            score,
            text,
            provisional: false,
        })
    }

    pub fn turn(turn: Turn) -> Result<Self, Failure> {
        Self::new(turn.start, turn.end, turn.speaker, turn.score, None)
    }

    pub fn word(word: Word) -> Result<Self, Failure> {
        Self::new(word.start, word.end, word.speaker, None, Some(word.text))
    }
}
