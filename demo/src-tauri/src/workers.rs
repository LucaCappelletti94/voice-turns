use crate::session::{Host, Input};
use crossbeam_channel::{Receiver, Sender};
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};
use voice_turns::{Encoder, Engine, Finalized, Native, Phonon, Stream};
use voice_turns_protocol::{Backend, Failure, Progress, Reporter, Role, Stage, Ticket};

pub enum SpeakerJob {
    Enroll {
        name: String,
        samples: Vec<f32>,
    },
    Begin,
    /// With `draft`, the output also carries the open audio after the last cut.
    Samples {
        samples: Vec<f32>,
        draft: bool,
    },
    Finish,
    /// Closes the stream and drops every enrolled voice.
    Forget,
    /// Drops the voice with the exact name.
    ForgetVoice {
        name: String,
    },
}

pub enum SpeakerOutput {
    Loaded,
    Names(Vec<String>),
    /// A voice was dropped. The session already removed its name.
    Forgotten,
    Begun,
    Finalized {
        finalized: Finalized,
        draft: Option<voice_turns::Segment>,
    },
}

pub enum EnglishJob {
    Load {
        remembered: Option<Backend>,
    },
    /// Transcribes a final segment, or a draft whose words are provisional.
    Transcribe(voice_turns::Segment),
}

pub enum EnglishOutput {
    Loaded(Backend),
    /// The words of a segment ending at `end`, the samples whose provisional words a draft's words replace,
    /// and whether the encoder moved to the CPU.
    Words {
        words: Vec<voice_turns::Word>,
        replaces: core::ops::Range<u64>,
        end: u64,
        draft: bool,
        moved: bool,
    },
}

/// Loads the speaker models, then runs speaker jobs until the session drops its queue.
/// Profile removal survives abandoned generations, while stream and enrollment jobs are skipped.
fn serve_speakers(
    host: &impl Host,
    jobs: &Receiver<(Ticket, SpeakerJob)>,
    replies: &Sender<Input>,
    current: &AtomicU32,
) {
    let mut send = |progress| {
        let _ = replies.send(Input::Progress(Role::Speakers, Ticket::default(), progress));
    };
    let mut reporter = Reporter::new(&mut send);
    reporter.report(Progress::begin(Stage::Unpack));
    let loaded = (|| {
        let speaker = host.model("speaker.onnx")?;
        let segmentation = host.model("segmentation.onnx")?;
        reporter.report(Progress::begin(Stage::Prepare));
        Engine::calibrated(speaker, segmentation).map_err(Failure::from)
    })();
    let reply = |ticket, result| replies.send(Input::Speaker(ticket, result)).is_ok();
    let mut engine = match loaded {
        Ok(engine) => {
            if !reply(Ticket::default(), Ok(SpeakerOutput::Loaded)) {
                return;
            }
            engine
        }
        Err(failure) => {
            reply(Ticket::default(), Err(failure));
            return;
        }
    };
    let mut stream: Option<(u32, Stream)> = None;
    for (ticket, job) in jobs {
        if ticket.generation < current.load(Ordering::Acquire)
            && !matches!(job, SpeakerJob::Forget | SpeakerJob::ForgetVoice { .. })
        {
            continue;
        }
        if stream
            .as_ref()
            .is_some_and(|(generation, _)| *generation != ticket.generation)
        {
            stream = None;
        }
        let result = match job {
            SpeakerJob::Enroll { name, samples } => engine
                .enroll(&name, &samples)
                .map(|()| SpeakerOutput::Names(engine.names().map(str::to_owned).collect()))
                .map_err(|error| Failure::Enrollment(error.to_string())),
            SpeakerJob::Begin => {
                stream = Some((ticket.generation, engine.stream_with_english(true)));
                Ok(SpeakerOutput::Begun)
            }
            SpeakerJob::Samples { samples, draft } => match &mut stream {
                Some((_, stream)) => stream
                    .push(&samples)
                    .and_then(|finalized| {
                        let draft = if draft { stream.draft()? } else { None };
                        Ok(SpeakerOutput::Finalized { finalized, draft })
                    })
                    .map_err(Failure::from),
                None => Err(Failure::Channel),
            },
            SpeakerJob::Finish => match stream.take() {
                Some((_, stream)) => stream
                    .finish()
                    .map(|finalized| SpeakerOutput::Finalized {
                        finalized,
                        draft: None,
                    })
                    .map_err(Failure::from),
                None => Err(Failure::Channel),
            },
            SpeakerJob::ForgetVoice { name } => engine
                .forget_voice(&name)
                .map(|_| SpeakerOutput::Forgotten)
                .map_err(Failure::from),
            SpeakerJob::Forget => {
                stream = None;
                engine
                    .forget()
                    .map(|()| SpeakerOutput::Names(Vec::new()))
                    .map_err(Failure::from)
            }
        };
        if !reply(ticket, result) {
            return;
        }
    }
}

/// Loads Phonon-2 on the first load job and transcribes English segments on the chosen encoder.
fn serve_english(
    host: &impl Host,
    jobs: &Receiver<(Ticket, EnglishJob)>,
    replies: &Sender<Input>,
    current: &AtomicU32,
) {
    let mut loaded: Option<(Phonon, Encoder)> = None;
    for (ticket, job) in jobs {
        if ticket.generation < current.load(Ordering::Acquire) {
            continue;
        }
        let result = match job {
            EnglishJob::Load { remembered } => match &loaded {
                Some((_, encoder)) => Ok(EnglishOutput::Loaded(encoder.backend().into())),
                None => {
                    let mut send = |progress| {
                        let _ = replies.send(Input::Progress(Role::English, ticket, progress));
                    };
                    let mut reporter = Reporter::new(&mut send);
                    reporter.report(Progress::begin(Stage::Unpack));
                    host.model("phonon-2.bps.tar.zst")
                        .and_then(|archive| {
                            Phonon::load_with_progress(&archive, |done, total| {
                                reporter.report(Progress {
                                    stage: Stage::Unpack,
                                    done,
                                    total,
                                });
                            })
                            .map_err(Failure::from)
                        })
                        .map(|model| {
                            reporter.report(Progress::begin(Stage::Prepare));
                            let encoder = pollster::block_on(
                                model.choose(remembered.map(Into::into), &Native::default()),
                            );
                            let backend = encoder.backend().into();
                            loaded = Some((model, encoder));
                            EnglishOutput::Loaded(backend)
                        })
                }
            },
            EnglishJob::Transcribe(segment) => match &mut loaded {
                Some((model, encoder)) => {
                    pollster::block_on(model.transcribe_or_fall_back(&segment, encoder))
                        .map(|(words, moved)| EnglishOutput::Words {
                            replaces: segment.replaces(&words),
                            words,
                            end: segment.start + segment.samples.len() as u64,
                            draft: segment.draft,
                            moved,
                        })
                        .map_err(Failure::from)
                }
                None => Err(Failure::Channel),
            },
        };
        if replies.send(Input::English(ticket, result)).is_err() {
            return;
        }
    }
}

/// Starts both worker threads with their bounded speaker queue and unbounded English queue.
pub struct Workers {
    pub speaker: Sender<(Ticket, SpeakerJob)>,
    pub english: Sender<(Ticket, EnglishJob)>,
    pub current: Arc<AtomicU32>,
}

impl Workers {
    pub fn start<H: Host>(host: &Arc<H>, replies: &Sender<Input>, capacity: usize) -> Self {
        let current = Arc::new(AtomicU32::new(0));
        let (speaker, speaker_jobs) = crossbeam_channel::bounded(capacity);
        let (english, english_jobs) = crossbeam_channel::unbounded();
        {
            let (host, replies, current) =
                (Arc::clone(host), replies.clone(), Arc::clone(&current));
            std::thread::Builder::new()
                .name("speakers".into())
                .spawn(move || serve_speakers(&*host, &speaker_jobs, &replies, &current))
                .expect("Cannot start the speaker thread");
        }
        {
            let (host, replies, current) =
                (Arc::clone(host), replies.clone(), Arc::clone(&current));
            std::thread::Builder::new()
                .name("english".into())
                .spawn(move || serve_english(&*host, &english_jobs, &replies, &current))
                .expect("Cannot start the English thread");
        }
        Self {
            speaker,
            english,
            current,
        }
    }
}
