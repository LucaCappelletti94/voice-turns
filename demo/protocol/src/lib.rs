#[cfg(feature = "library")]
mod library;
#[cfg(feature = "library")]
pub use library::seconds;

use js_sys::wasm_bindgen::JsValue;
use serde::{Deserialize, Serialize};

pub const RATE: usize = 16_000;
/// Samples in a batch for the speaker side, from the microphone.
pub const BATCH: usize = RATE / 2;
pub const MAX_ENROLLMENT: usize = RATE * 10;

#[derive(Debug, thiserror::Error, Serialize, Deserialize)]
pub enum Failure {
    #[error("{0}")]
    Enrollment(String),
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Engine(String),
    #[error("The local worker stopped responding")]
    Timeout,
    #[error("The browser could not communicate with the local worker")]
    Channel,
    #[error("The local engine cannot keep up with the microphone")]
    Overrun,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ticket {
    pub generation: u32,
    pub sequence: u32,
}

impl Ticket {
    pub fn accepts(self, reply: Self) -> bool {
        self == reply
    }
}

/// What a worker hosts. The page names each worker after its role and generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Speakers,
    English,
}

impl Role {
    pub fn name(self, generation: u32) -> String {
        let role = match self {
            Self::Speakers => "speakers",
            Self::English => "english",
        };
        format!("{role} {generation}")
    }

    pub fn parse(name: &str) -> Option<(Self, u32)> {
        let (role, generation) = name.split_once(' ')?;
        let role = match role {
            "speakers" => Self::Speakers,
            "english" => Self::English,
            _ => return None,
        };
        Some((role, generation.parse().ok()?))
    }
}

#[derive(Serialize, Deserialize)]
pub struct Request {
    pub ticket: Ticket,
    pub operation: Operation,
}

#[derive(Serialize, Deserialize)]
pub enum Operation {
    Enroll {
        name: String,
        audio: Audio,
    },
    /// Drops the voice enrolled under `name`. The reply carries the remaining names.
    ForgetVoice {
        name: String,
    },
    /// Replies to later samples carry the English segments the stream finalized.
    Begin,
    /// With `draft`, the reply also carries the open audio after the last cut.
    Samples {
        audio: Audio,
        draft: bool,
    },
    Finish,
    /// Loads Phonon-2 in the English worker. `backend` is the encoder it last reported on this browser.
    LoadEnglish {
        backend: Option<Backend>,
    },
    Transcribe(EnglishSegment),
}

impl Operation {
    /// The audio to transfer with the request instead of copying it.
    pub fn audio(&self) -> Option<&Audio> {
        match self {
            Self::Enroll { audio, .. }
            | Self::Samples { audio, .. }
            | Self::Transcribe(EnglishSegment { audio, .. }) => Some(audio),
            Self::ForgetVoice { .. } | Self::Begin | Self::Finish | Self::LoadEnglish { .. } => {
                None
            }
        }
    }
}

/// Where the English encoder runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Backend {
    Cpu,
    Gpu,
    WebGl,
}

#[derive(Serialize, Deserialize)]
pub struct Audio(#[serde(with = "serde_wasm_bindgen::preserve")] pub js_sys::Float32Array);

/// Audio between pauses for the English worker, with the speaker turns that label its words.
#[derive(Serialize, Deserialize)]
pub struct EnglishSegment {
    /// The first sample, counted from the start of the recording.
    pub start: u64,
    pub audio: Audio,
    /// The engine's own turns, which the page relays without reading.
    #[serde(with = "serde_wasm_bindgen::preserve")]
    pub turns: JsValue,
    /// The first sample whose words the English worker keeps. The audio before it gives the decoder context.
    pub from: u64,
    /// Marks a draft, whose words outside every turn are dropped.
    pub draft: bool,
}

#[derive(Serialize, Deserialize)]
pub struct Reply {
    pub ticket: Ticket,
    pub result: Result<Update, Failure>,
}

/// What a worker posts to the page.
#[derive(Serialize, Deserialize)]
pub enum Posted {
    /// How far the load of the request under `ticket` got.
    Progress {
        ticket: Ticket,
        progress: Progress,
    },
    Reply(Reply),
}

impl Posted {
    pub fn ticket(&self) -> Ticket {
        match self {
            Self::Progress { ticket, .. } | Self::Reply(Reply { ticket, .. }) => *ticket,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stage {
    /// Bytes a browser worker received.
    Download,
    /// Phonon-2's weights read, or a bundled file read without a total.
    Unpack,
    /// Building the speaker models or choosing the English encoder, without a measure.
    Prepare,
}

/// How far a load got. `total` is zero when the stage has no measure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    pub stage: Stage,
    pub done: u64,
    pub total: u64,
}

impl Progress {
    /// The start of a stage, before anything is measured.
    pub const fn begin(stage: Stage) -> Self {
        Self {
            stage,
            done: 0,
            total: 0,
        }
    }

    /// Whole percent done, or `None` without a total.
    pub fn percent(self) -> Option<u64> {
        (self.total > 0).then(|| self.done.min(self.total) * 100 / self.total)
    }

    /// What a report shows, in whole percent with a total and in whole megabytes without one.
    fn step(self) -> (Stage, Option<u64>, Option<u64>) {
        let megabytes = self.percent().is_none().then_some(self.done / 1_000_000);
        (self.stage, self.percent(), megabytes)
    }
}

/// Passes on the progress of one load when a stage begins and when its step changes.
pub struct Reporter<'a> {
    send: &'a mut dyn FnMut(Progress),
    last: Option<Progress>,
}

impl<'a> Reporter<'a> {
    pub fn new(send: &'a mut dyn FnMut(Progress)) -> Self {
        Self { send, last: None }
    }

    pub fn report(&mut self, progress: Progress) {
        if self.last.is_none_or(|last| last.step() != progress.step()) {
            self.last = Some(progress);
            (self.send)(progress);
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
pub struct Update {
    pub names: Option<Vec<String>>,
    pub turns: Vec<Segment>,
    pub words: Vec<Segment>,
    /// English segments for the page to relay to the English worker.
    pub segments: Vec<EnglishSegment>,
    /// The open audio after the last cut, when the samples asked for it.
    pub draft: Option<EnglishSegment>,
    /// The English encoder after a Load English or a switch to the CPU.
    pub backend: Option<Backend>,
    /// The seconds whose provisional words a transcribed draft's words replace.
    pub replaces: Option<core::ops::Range<f64>>,
}

/// The session phase the page shows. The native app reports it in events.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    #[default]
    Loading,
    Idle,
    Starting,
    Recording,
    Stopping,
    Failed,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Recording => "recording",
            Self::Stopping => "stopping",
            Self::Failed => "failed",
        }
    }
}

/// What the native app sends the page through its event channel.
#[derive(Serialize, Deserialize)]
pub enum Event {
    /// Everything the page shows, replacing what it showed.
    Snapshot(Snapshot),
    Phase {
        phase: Phase,
        status: String,
        error: String,
    },
    /// Finalized turns and words to merge into the chat.
    Timeline {
        turns: Vec<Segment>,
        words: Vec<Segment>,
    },
    /// Words decoded from the newest draft, replacing the provisional words the page shows.
    Provisional(Vec<Segment>),
    Names(Vec<String>),
    /// Seconds of audio recorded in the current session.
    Seconds(f64),
    /// The English encoder after loading English or a switch to the CPU.
    Backend(Backend),
    /// The stage of a running load, or `None` when it ends.
    Progress(Option<Progress>),
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Snapshot {
    pub phase: Phase,
    pub status: String,
    pub error: String,
    pub names: Vec<String>,
    pub turns: Vec<Segment>,
    pub words: Vec<Segment>,
    pub provisional: Vec<Segment>,
    pub seconds: f64,
    pub progress: Option<Progress>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
    pub score: Option<f32>,
    pub text: Option<String>,
    /// Marks a word the chat replaces with the next draft's words or the final words.
    pub provisional: bool,
}

pub fn enrollment(samples: &[f32]) -> Result<&[f32], Failure> {
    if samples.len() < 2 * RATE {
        return Err(Failure::Enrollment(
            "Enrollment needs at least two seconds of audio".into(),
        ));
    }
    Ok(&samples[..samples.len().min(MAX_ENROLLMENT)])
}

pub fn batches(samples: &[f32]) -> core::slice::Chunks<'_, f32> {
    samples.chunks(BATCH)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(stage: Stage, done: u64, total: u64) -> Progress {
        Progress { stage, done, total }
    }

    fn passed(reports: &[Progress]) -> Vec<Progress> {
        let mut passed = Vec::new();
        let mut send = |progress| passed.push(progress);
        let mut reporter = Reporter::new(&mut send);
        for &report in reports {
            reporter.report(report);
        }
        passed
    }

    #[test]
    fn reporter_passes_stage_starts_and_whole_percentages() {
        let download = |done| progress(Stage::Download, done, 200);
        let unpack = |done| progress(Stage::Unpack, done, 1000);
        let reports = [
            download(0),
            download(1),
            download(2),
            download(3),
            download(4),
            Progress::begin(Stage::Unpack),
            Progress::begin(Stage::Unpack),
            unpack(10),
            unpack(15),
            unpack(20),
            Progress::begin(Stage::Prepare),
            Progress::begin(Stage::Prepare),
        ];
        assert_eq!(
            passed(&reports),
            [
                download(0),
                download(2),
                download(4),
                Progress::begin(Stage::Unpack),
                unpack(10),
                unpack(20),
                Progress::begin(Stage::Prepare),
            ]
        );
    }

    #[test]
    fn reporter_passes_each_megabyte_without_a_total() {
        let download = |done| progress(Stage::Download, done, 0);
        let reports = [
            download(0),
            download(999_999),
            download(1_000_000),
            download(1_500_000),
            download(2_000_000),
        ];
        assert_eq!(
            passed(&reports),
            [download(0), download(1_000_000), download(2_000_000)]
        );
    }
}
