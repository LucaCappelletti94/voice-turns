use super::*;
use std::{path::PathBuf, sync::Mutex};
use voice_turns::{Engine, Phonon};
use voice_turns_protocol::Stage;

/// Bounds each wait for an event, including model loads and English on the CPU.
const BOUND: Duration = Duration::from_secs(300);

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn audio(identifier: &str) -> Vec<f32> {
    hound::WavReader::open(repository().join(format!("fixtures/{identifier}.wav")))
        .unwrap()
        .samples::<i16>()
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect()
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(repository().join("models").join(name)).unwrap()
}

/// A host whose microphone delivers fixed 16 kHz audio and then stays open.
#[derive(Clone, Default)]
struct Fake {
    permission: Arc<Mutex<Option<String>>>,
    microphone: Arc<Mutex<Option<Vec<f32>>>>,
    recording: Option<Sender<bool>>,
    /// Paces the microphone at real time and reports when it delivered all its audio, which it otherwise delivers at once.
    delivered: Arc<Mutex<Option<Sender<()>>>>,
}

impl Host for Fake {
    /// Holds the sink, so the device stays open until the session closes it.
    type Microphone = Sink;

    fn model(&self, name: &str) -> Result<Vec<u8>, Failure> {
        Ok(read(name))
    }

    fn request_microphone(&self) -> Result<(), String> {
        self.permission.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    fn open_microphone(&self, sink: Sink) -> Result<(Sink, usize), String> {
        let audio = self
            .microphone
            .lock()
            .unwrap()
            .clone()
            .ok_or("No microphone is available")?;
        let device = sink.clone();
        let delivered = self.delivered.lock().unwrap().clone();
        let paced = delivered.is_some();
        let deliver = move || {
            for chunk in audio.chunks(1600) {
                device.push(chunk.to_vec());
                if delivered.is_some() {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            if let Some(delivered) = delivered {
                delivered.send(()).unwrap();
            }
        };
        if paced {
            std::thread::spawn(deliver);
        } else {
            deliver();
        }
        Ok((sink, RATE))
    }

    fn recording(&self, active: bool) {
        if let Some(recording) = &self.recording {
            recording.send(active).unwrap();
        }
    }
}

/// What the page would show, rebuilt from events.
struct Page {
    events: Receiver<Event>,
    view: Snapshot,
    backends: Vec<Backend>,
    /// Every load stage the page showed.
    progress: Vec<Progress>,
}

impl Page {
    fn open(session: &Session) -> Self {
        let (sender, events) = crossbeam_channel::unbounded();
        session
            .send(
                Command::Subscribe(Box::new(move |event| {
                    let _ = sender.send(event);
                })),
                BOUND,
            )
            .unwrap();
        let mut page = Self {
            events,
            view: Snapshot::default(),
            backends: Vec::new(),
            progress: Vec::new(),
        };
        page.until(|view| view.phase == Phase::Idle);
        page
    }

    /// Applies events until the view satisfies `reached`.
    fn until(&mut self, reached: impl Fn(&Snapshot) -> bool) {
        let deadline = Instant::now() + BOUND;
        while !reached(&self.view) {
            match self.events.recv_deadline(deadline).unwrap() {
                Event::Snapshot(snapshot) => self.view = snapshot,
                Event::Phase {
                    phase,
                    status,
                    error,
                } => {
                    self.view.phase = phase;
                    self.view.status = status;
                    self.view.error = error;
                }
                Event::Timeline { turns, words } => {
                    self.view.turns.extend(turns);
                    self.view.words.extend(words);
                }
                Event::Provisional(words) => self.view.provisional = words,
                Event::Names(names) => self.view.names = names,
                Event::Seconds(seconds) => self.view.seconds = seconds,
                Event::Backend(backend) => self.backends.push(backend),
                Event::Progress(progress) => {
                    self.progress.extend(progress);
                    self.view.progress = progress;
                }
            }
        }
    }

    fn status(&mut self, phase: Phase, status: &str) {
        self.until(|view| view.phase == phase && view.status == status);
    }
}

fn enroll(session: &Session, page: &mut Page, host: &Fake) {
    let permission = host.permission.lock().unwrap().take();
    let microphone = host.microphone.lock().unwrap().take();
    let delivered = host.delivered.lock().unwrap().take();
    let backends = page.backends.len();
    for (name, identifier) in [("Alice", "2277-149896-0000"), ("Bob", "2035-147960-0000")] {
        *host.microphone.lock().unwrap() = Some(enrollment(&audio(identifier)).unwrap().to_vec());
        session
            .send(Command::RecordVoice { name: name.into() }, BOUND)
            .unwrap();
        page.until(|view| view.phase == Phase::Recording);
        session.send(Command::Stop, BOUND).unwrap();
        page.status(Phase::Idle, &format!("Voice saved for {name}"));
    }
    *host.microphone.lock().unwrap() = microphone;
    *host.permission.lock().unwrap() = permission;
    assert_eq!(page.view.names, ["Alice", "Bob"]);
    *host.delivered.lock().unwrap() = delivered;
    assert_eq!(page.backends.len(), backends);
}

fn known() -> Engine {
    let mut engine = Engine::calibrated(read("speaker.onnx"), read("segmentation.onnx")).unwrap();
    engine.enroll("Alice", &audio("2277-149896-0000")).unwrap();
    engine.enroll("Bob", &audio("2035-147960-0000")).unwrap();
    engine
}

fn segments<T>(items: Vec<T>, convert: fn(T) -> Result<Segment, Failure>) -> Vec<Segment> {
    items
        .into_iter()
        .map(|item| convert(item).unwrap())
        .collect()
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn listening_shows_the_library_transcript() {
    let host = Fake {
        microphone: Arc::new(Mutex::new(Some(audio("conversation")))),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    page.progress.clear();
    let samples = audio("conversation");
    let command = Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(command, BOUND).unwrap();
    page.until(|view| view.phase == Phase::Recording);
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");
    let mut stages = page
        .progress
        .iter()
        .map(|progress| progress.stage)
        .collect::<Vec<_>>();
    stages.dedup();
    assert_eq!(stages, [Stage::Unpack, Stage::Prepare]);
    assert!(
        page.progress
            .iter()
            .any(|progress| progress.total > 0 && progress.done == progress.total)
    );
    assert_eq!(page.view.progress, None);

    let mut engine = known();
    engine.enable_english(Phonon::load(&read("phonon-2.bps.tar.zst")).unwrap());
    let expected = engine.analyze(&samples).unwrap();
    assert!(!expected.words.is_empty());
    assert_eq!(page.view.turns, segments(expected.turns, Segment::turn));
    assert_eq!(page.view.words, segments(expected.words, Segment::word));
    assert_eq!(page.view.seconds, seconds(samples.len()));
    assert_eq!(page.backends, [Backend::Cpu]);
    assert!(page.view.error.is_empty());
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn forgetting_a_voice_keeps_other_voices_and_idle_status() {
    let host = Fake::default();
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    let status = page.view.status.clone();
    session
        .send(
            Command::ForgetVoice {
                name: "Alice".into(),
            },
            BOUND,
        )
        .unwrap();
    page.until(|view| view.names == ["Bob"]);
    assert_eq!(page.view.phase, Phase::Idle);
    assert_eq!(page.view.status, status);
    for (identifier, speaker) in [
        ("2277-149896-0002", None),
        ("2035-147960-0001", Some("Bob")),
    ] {
        *host.microphone.lock().unwrap() = Some(audio(identifier));
        session
            .send(
                Command::Listen {
                    remembered: Some(Backend::Cpu),
                },
                BOUND,
            )
            .unwrap();
        page.until(|view| view.phase == Phase::Recording);
        assert_eq!(
            session.send(Command::ForgetVoice { name: "Bob".into() }, BOUND),
            Err("Wait for the current session to finish".into())
        );
        session.send(Command::Stop, BOUND).unwrap();
        page.status(Phase::Idle, "Listening complete");
        assert!(!page.view.turns.is_empty());
        assert!(!page.view.words.is_empty());
        assert!(
            page.view
                .turns
                .iter()
                .chain(&page.view.words)
                .all(|segment| segment.speaker != "Alice")
        );
        if let Some(speaker) = speaker {
            assert!(
                page.view
                    .turns
                    .iter()
                    .any(|segment| segment.speaker == speaker)
            );
            assert!(
                page.view
                    .words
                    .iter()
                    .any(|segment| segment.speaker == speaker)
            );
        }
        assert_eq!(page.view.names, ["Bob"]);
        assert!(page.view.error.is_empty());
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn stopped_microphone_session_drains_the_device_and_releases_it() {
    let samples = audio("conversation");
    let (sender, recording) = crossbeam_channel::unbounded();
    let host = Fake {
        microphone: Arc::new(Mutex::new(Some(samples.clone()))),
        recording: Some(sender),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    recording.try_iter().for_each(drop);
    let command = Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(command, BOUND).unwrap();
    page.until(|view| view.phase == Phase::Recording);
    assert_eq!(
        session.send(
            Command::RecordVoice {
                name: "Carol".into()
            },
            BOUND
        ),
        Err("Wait for the current session to finish".into())
    );
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");

    let mut engine = known();
    engine.enable_english(Phonon::load(&read("phonon-2.bps.tar.zst")).unwrap());
    let expected = engine.analyze(&samples).unwrap();
    assert_eq!(page.view.turns, segments(expected.turns, Segment::turn));
    assert_eq!(page.view.words, segments(expected.words, Segment::word));
    assert_eq!(page.view.seconds, seconds(samples.len()));
    assert_eq!(recording.try_iter().collect::<Vec<_>>(), [true, false]);
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn live_english_shows_provisional_words_until_the_final_transcript() {
    let samples = audio("conversation");
    let (sender, delivered) = crossbeam_channel::unbounded();
    let host = Fake {
        microphone: Arc::new(Mutex::new(Some(samples.clone()))),
        delivered: Arc::new(Mutex::new(Some(sender))),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    let command = Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(command, BOUND).unwrap();
    page.until(|view| !view.provisional.is_empty());
    assert_eq!(page.view.phase, Phase::Recording);
    assert!(page.view.words.is_empty());
    delivered.recv_timeout(BOUND).unwrap();
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");

    let mut engine = known();
    engine.enable_english(Phonon::load(&read("phonon-2.bps.tar.zst")).unwrap());
    let expected = engine.analyze(&samples).unwrap();
    assert_eq!(page.view.words, segments(expected.words, Segment::word));
    assert!(page.view.provisional.is_empty());
}

/// The microphone delivers all its audio at once, so no batch follows the first final segment,
/// and only the English thread going idle can ask for a draft of the open sentence.
#[test]
#[ignore = "requires local models and LibriSpeech"]
fn an_idle_english_thread_drafts_audio_that_no_later_batch_brings() {
    let host = Fake {
        microphone: Arc::new(Mutex::new(Some(audio("conversation")))),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    let command = Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(command, BOUND).unwrap();
    page.until(|view| !view.provisional.is_empty());
    assert_eq!(page.view.phase, Phase::Recording);
    assert!(!page.view.words.is_empty());
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");
    assert!(page.view.provisional.is_empty());
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn microphone_problems_keep_the_voices_and_return_to_idle() {
    let (sender, recording) = crossbeam_channel::unbounded();
    let host = Fake {
        permission: Arc::new(Mutex::new(Some("Microphone permission was denied".into()))),
        recording: Some(sender.clone()),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    recording.try_iter().for_each(drop);
    let command = Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(command, BOUND).unwrap();
    page.until(|view| view.phase == Phase::Starting);
    page.status(Phase::Idle, "Try another recording");
    assert_eq!(page.view.error, "Microphone permission was denied");
    assert_eq!(page.view.names, ["Alice", "Bob"]);
    assert_eq!(recording.try_iter().count(), 0);

    let host = Fake {
        recording: Some(sender),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    recording.try_iter().for_each(drop);
    session
        .send(
            Command::RecordVoice {
                name: "Carol".into(),
            },
            BOUND,
        )
        .unwrap();
    page.until(|view| view.phase == Phase::Starting);
    page.status(Phase::Idle, "Try another recording");
    assert_eq!(page.view.error, "No microphone is available");
    assert_eq!(page.view.names, ["Alice", "Bob"]);
    assert_eq!(recording.try_iter().collect::<Vec<_>>(), [true, false]);
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn canceled_start_and_reset_leave_a_clean_session() {
    let host = Fake {
        microphone: Arc::new(Mutex::new(Some(audio("conversation")))),
        ..Fake::default()
    };
    let session = Session::start(host.clone());
    let mut page = Page::open(&session);
    enroll(&session, &mut page, &host);
    let listen = || Command::Listen {
        remembered: Some(Backend::Cpu),
    };
    session.send(listen(), BOUND).unwrap();
    page.status(Phase::Starting, "Loading English transcription…");
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Capture canceled");
    assert!(page.view.turns.is_empty());
    assert_eq!(page.view.progress, None);

    session.send(listen(), BOUND).unwrap();
    page.until(|view| view.phase == Phase::Recording);
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");
    assert!(!page.view.words.is_empty());

    *host.microphone.lock().unwrap() = Some(audio("2277-149896-0002"));
    session.send(Command::Reset, BOUND).unwrap();
    session.send(listen(), BOUND).unwrap();
    page.until(|view| view.phase == Phase::Recording);
    session.send(Command::Stop, BOUND).unwrap();
    page.status(Phase::Idle, "Listening complete");
    assert!(page.view.names.is_empty());
    assert!(!page.view.turns.is_empty());
    assert!(!page.view.words.is_empty());
    assert!(
        page.view
            .turns
            .iter()
            .chain(&page.view.words)
            .all(|segment| segment.speaker != "Alice")
    );

    session.send(Command::Reset, BOUND).unwrap();
    page.until(|view| view.names.is_empty() && view.turns.is_empty());
    assert_eq!(page.view.phase, Phase::Idle);
    assert_eq!(page.view.seconds, 0.0);
    enroll(&session, &mut page, &host);
}
