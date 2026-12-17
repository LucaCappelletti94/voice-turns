use crate::workers::{EnglishJob, EnglishOutput, SpeakerJob, SpeakerOutput, Workers};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use voice_turns_capture::Capture;
use voice_turns_protocol::{
    BATCH, Backend, Event, Failure, MAX_ENROLLMENT, Phase, Progress, RATE, Role, Segment, Snapshot,
    Ticket, batches, enrollment,
};

const SESSION_SECONDS: usize = 600;
/// How long a worker may stay silent on one job.
const REPLY_BOUND: Duration = Duration::from_secs(120);
/// How long a load may go without a progress report.
const LOAD_BOUND: Duration = Duration::from_secs(180);
/// How long the user may take to answer the microphone prompt.
const PERMISSION_BOUND: Duration = Duration::from_secs(130);
/// Device callbacks the session may fall behind by before the recording overruns.
const SOUND_CAPACITY: usize = 1024;
/// Recorded samples between duration updates.
const SECONDS_STEP: usize = RATE / 4;

/// What the session needs from the app around it.
pub trait Host: Send + Sync + 'static {
    /// Closes the device when dropped.
    type Microphone;
    /// Reads a bundled model by file name.
    fn model(&self, name: &str) -> Result<Vec<u8>, Failure>;
    /// Blocks until the user grants or refuses the microphone.
    fn request_microphone(&self) -> Result<(), String>;
    /// Opens the default microphone, returning it with its sample rate.
    fn open_microphone(&self, sink: Sink) -> Result<(Self::Microphone, usize), String>;
    /// Runs with true right before the device opens and with false once the session that recorded ends,
    /// so a locked screen does not stop the analysis after the device closes.
    fn recording(&self, active: bool);
}

pub enum Sound {
    Samples(Vec<f32>),
    Failed(String),
}

/// Where a microphone delivers mono audio at its device rate.
#[derive(Clone)]
pub struct Sink {
    sound: Sender<Sound>,
    overrun: Arc<AtomicBool>,
}

impl Sink {
    pub fn push(&self, samples: Vec<f32>) {
        self.send(Sound::Samples(samples));
    }

    /// Ends the recording with the reason the device stopped.
    pub fn fail(&self, reason: String) {
        self.send(Sound::Failed(reason));
    }

    fn send(&self, sound: Sound) {
        if let Err(TrySendError::Full(_)) = self.sound.try_send(sound) {
            self.overrun.store(true, Ordering::Release);
        }
    }
}

pub enum Command {
    /// Replaces the event listener and sends it a snapshot.
    Subscribe(Box<dyn Fn(Event) + Send>),
    Listen {
        remembered: Option<Backend>,
    },
    RecordVoice {
        name: String,
    },
    ForgetVoice {
        name: String,
    },
    Stop,
    Reset,
}

pub enum Input {
    Command(Command, Sender<Result<(), String>>),
    Permission(u32, Result<(), String>),
    Speaker(Ticket, Result<SpeakerOutput, Failure>),
    English(Ticket, Result<EnglishOutput, Failure>),
    /// How far the load of a job under the ticket got on the thread of the role.
    Progress(Role, Ticket, Progress),
}

/// The app's handle on the session thread.
#[derive(Clone)]
pub struct Session {
    inbox: Sender<Input>,
}

impl Session {
    /// Starts the session thread, which loads the speaker models at once.
    pub fn start<H: Host>(host: H) -> Self {
        let (inbox, receiver) = crossbeam_channel::bounded(256);
        let host = Arc::new(host);
        let workers = Workers::start(&host, &inbox, RATE * SESSION_SECONDS / BATCH + 8);
        let replies = inbox.clone();
        // The device handle may be bound to the thread that opened it, so the session state starts on its thread.
        std::thread::Builder::new()
            .name("session".into())
            .spawn(move || {
                Coordinator {
                    host,
                    inbox: receiver,
                    replies,
                    speaker: Worker::new(workers.speaker, Some(LOAD_BOUND)),
                    english: Worker::new(workers.english, None),
                    current: workers.current,
                    generation: 0,
                    loaded: false,
                    draft: None,
                    holding: false,
                    listener: None,
                    view: Snapshot {
                        status: "Loading local models…".into(),
                        ..Snapshot::default()
                    },
                    activity: Activity::Idle,
                }
                .run();
            })
            .expect("Cannot start the session thread");
        Self { inbox }
    }

    /// Sends a command and waits until the session accepts or refuses it.
    pub fn send(&self, command: Command, bound: Duration) -> Result<(), String> {
        let deadline = Instant::now() + bound;
        let stopped = || "The local engine stopped responding".to_owned();
        let (reply, answer) = crossbeam_channel::bounded(1);
        self.inbox
            .send_deadline(Input::Command(command, reply), deadline)
            .map_err(|_| stopped())?;
        answer.recv_deadline(deadline).map_err(|_| stopped())?
    }
}

/// A worker thread's queue and the jobs it has not answered, oldest first.
struct Worker<J> {
    jobs: Sender<(Ticket, J)>,
    sequence: u32,
    pending: VecDeque<(u32, Duration)>,
    since: Instant,
}

impl<J> Worker<J> {
    /// The speaker thread answers its load under the default ticket without a job.
    fn new(jobs: Sender<(Ticket, J)>, loading: Option<Duration>) -> Self {
        Self {
            jobs,
            sequence: 0,
            pending: loading.into_iter().map(|bound| (0, bound)).collect(),
            since: Instant::now(),
        }
    }

    fn send(&mut self, generation: u32, job: J, bound: Duration) -> Result<(), Failure> {
        self.sequence += 1;
        let ticket = Ticket {
            generation,
            sequence: self.sequence,
        };
        self.jobs
            .try_send((ticket, job))
            .map_err(|error| match error {
                TrySendError::Full(_) => Failure::Overrun,
                TrySendError::Disconnected(_) => Failure::Channel,
            })?;
        if self.pending.is_empty() {
            self.since = Instant::now();
        }
        self.pending.push_back((self.sequence, bound));
        Ok(())
    }

    /// Whether a reply answers the oldest pending job of this generation.
    /// Fails on a reply of this generation out of order.
    fn accept(&mut self, generation: u32, ticket: Ticket) -> Result<bool, Failure> {
        if ticket.generation != generation {
            return Ok(false);
        }
        match self.pending.front() {
            Some(&(sequence, _)) if sequence == ticket.sequence => {
                self.pending.pop_front();
                self.since = Instant::now();
                Ok(true)
            }
            _ => Err(Failure::Channel),
        }
    }

    /// Whether a progress report belongs to the oldest pending job of this generation, restarting its bound.
    fn heard(&mut self, generation: u32, ticket: Ticket) -> bool {
        let current = ticket.generation == generation
            && self
                .pending
                .front()
                .is_some_and(|&(sequence, _)| sequence == ticket.sequence);
        if current {
            self.since = Instant::now();
        }
        current
    }

    fn deadline(&self) -> Option<Instant> {
        self.pending.front().map(|&(_, bound)| self.since + bound)
    }
}

enum Plan {
    Listen { remembered: Option<Backend> },
    Voice { name: String },
}

struct Recording<M> {
    microphone: M,
    sound: Receiver<Sound>,
    overrun: Arc<AtomicBool>,
    capture: Capture,
    /// Samples already queued for the speaker thread.
    sent: usize,
    /// Samples in the last reported duration.
    shown: usize,
    voice: Option<String>,
    deadline: Instant,
}

enum Activity<M> {
    Idle,
    /// Waiting for microphone access.
    Asking {
        plan: Plan,
        deadline: Instant,
    },
    /// Waiting for Phonon-2 to load.
    Loading {
        plan: Plan,
    },
    /// Waiting for the speaker stream to open.
    Beginning,
    Recording(Box<Recording<M>>),
    /// Waiting for the finish reply and then for the English queue to drain.
    Finishing {
        finished: bool,
        lost: Option<String>,
    },
    Enrolling {
        name: String,
        seconds: f64,
    },
}

struct Coordinator<H: Host> {
    host: Arc<H>,
    inbox: Receiver<Input>,
    replies: Sender<Input>,
    speaker: Worker<SpeakerJob>,
    english: Worker<EnglishJob>,
    current: Arc<std::sync::atomic::AtomicU32>,
    generation: u32,
    loaded: bool,
    /// The newest draft, kept until the English thread has nothing queued.
    draft: Option<voice_turns::Segment>,
    /// Whether the host keeps recording alive for this session.
    holding: bool,
    listener: Option<Box<dyn Fn(Event) + Send>>,
    view: Snapshot,
    activity: Activity<H::Microphone>,
}

fn seconds(samples: usize) -> f64 {
    f64::from(u32::try_from(samples).expect("Audio is capped at ten minutes")) / RATE as f64
}

impl<H: Host> Coordinator<H> {
    fn run(mut self) {
        loop {
            let sound = match &self.activity {
                Activity::Recording(recording) => recording.sound.clone(),
                _ => crossbeam_channel::never(),
            };
            let wait = self
                .deadline()
                .map_or(Duration::from_secs(3600), |deadline| {
                    deadline.saturating_duration_since(Instant::now())
                });
            crossbeam_channel::select! {
                recv(self.inbox) -> input => match input {
                    Ok(input) => self.handle(input),
                    Err(_) => return,
                },
                recv(sound) -> sound => self.sound(sound.ok()),
                default(wait) => self.expire(),
            }
        }
    }

    fn deadline(&self) -> Option<Instant> {
        let activity = match &self.activity {
            Activity::Asking { deadline, .. } => Some(*deadline),
            Activity::Recording(recording) => Some(recording.deadline),
            _ => None,
        };
        [activity, self.speaker.deadline(), self.english.deadline()]
            .into_iter()
            .flatten()
            .min()
    }

    fn emit(&self, event: Event) {
        if let Some(listener) = &self.listener {
            listener(event);
        }
    }

    fn phase(&mut self, phase: Phase, status: &str) {
        self.view.phase = phase;
        self.view.status = status.into();
        self.emit(Event::Phase {
            phase,
            status: status.into(),
            error: self.view.error.clone(),
        });
    }

    fn duration(&mut self, value: f64) {
        self.view.seconds = value;
        self.emit(Event::Seconds(value));
    }

    fn names(&mut self, names: Vec<String>) {
        self.view.names.clone_from(&names);
        self.emit(Event::Names(names));
    }

    fn timeline(&mut self, turns: Vec<Segment>, words: Vec<Segment>) {
        if turns.is_empty() && words.is_empty() {
            return;
        }
        self.view.turns.extend(turns.iter().cloned());
        self.view.words.extend(words.iter().cloned());
        self.emit(Event::Timeline { turns, words });
    }

    /// Replaces the provisional words the page shows.
    fn provisional(&mut self, words: Vec<Segment>) {
        if words.is_empty() && self.view.provisional.is_empty() {
            return;
        }
        self.view.provisional.clone_from(&words);
        self.emit(Event::Provisional(words));
    }

    /// Shows the stage of a load, or hides the bar with `None`.
    fn progress(&mut self, progress: Option<Progress>) {
        if progress.is_none() && self.view.progress.is_none() {
            return;
        }
        self.view.progress = progress;
        self.emit(Event::Progress(progress));
    }

    /// Sends the kept draft once the English thread has nothing queued.
    fn transcribe_draft(&mut self) -> Result<(), Failure> {
        if self.english.pending.is_empty()
            && let Some(segment) = self.draft.take()
        {
            self.english.send(
                self.generation,
                EnglishJob::Transcribe(segment),
                REPLY_BOUND,
            )?;
        }
        Ok(())
    }

    /// Abandons the work in flight and closes the device. Late replies of the old generation are ignored.
    fn abandon(&mut self) {
        self.generation += 1;
        self.current.store(self.generation, Ordering::Release);
        self.speaker.pending.clear();
        self.english.pending.clear();
        self.draft = None;
        self.provisional(Vec::new());
        self.progress(None);
        self.activity = Activity::Idle;
        self.release();
    }

    fn release(&mut self) {
        if self.holding {
            self.holding = false;
            self.host.recording(false);
        }
    }

    fn handle(&mut self, input: Input) {
        let result = match input {
            Input::Command(command, reply) => {
                let _ = reply.send(self.command(command));
                Ok(())
            }
            Input::Permission(generation, result) => {
                if generation == self.generation {
                    self.permission(result)
                } else {
                    Ok(())
                }
            }
            Input::Speaker(ticket, result) => match self.speaker.accept(self.generation, ticket) {
                Ok(true) => result.and_then(|output| self.speaker_output(output)),
                Ok(false) => Ok(()),
                Err(failure) => Err(failure),
            },
            Input::English(ticket, result) => match self.english.accept(self.generation, ticket) {
                Ok(true) => result.and_then(|output| self.english_output(output)),
                Ok(false) => Ok(()),
                Err(failure) => Err(failure),
            },
            Input::Progress(role, ticket, progress) => {
                let worker_heard = match role {
                    Role::Speakers => self.speaker.heard(self.generation, ticket),
                    Role::English => self.english.heard(self.generation, ticket),
                };
                if worker_heard {
                    self.progress(Some(progress));
                }
                Ok(())
            }
        };
        if let Err(failure) = result {
            self.fail(failure);
        }
    }

    fn command(&mut self, command: Command) -> Result<(), String> {
        let refusal = match self.view.phase {
            Phase::Idle => None,
            Phase::Loading => Some("The local models are still loading"),
            Phase::Failed => Some("Reset to start a new session"),
            _ => Some("Wait for the current session to finish"),
        };
        let plan = match command {
            Command::Subscribe(listener) => {
                self.listener = Some(listener);
                self.emit(Event::Snapshot(self.view.clone()));
                return Ok(());
            }
            Command::Stop => {
                self.stop();
                return Ok(());
            }
            Command::Reset => {
                self.reset();
                return Ok(());
            }
            _ if refusal.is_some() => return Err(refusal.unwrap_or_default().into()),
            Command::ForgetVoice { name } => {
                self.view.names.retain(|enrolled| enrolled != &name);
                self.emit(Event::Names(self.view.names.clone()));
                if let Err(failure) = self.speaker.send(
                    self.generation,
                    SpeakerJob::ForgetVoice { name },
                    REPLY_BOUND,
                ) {
                    self.fail(failure);
                }
                return Ok(());
            }
            Command::Listen { remembered } => Plan::Listen { remembered },
            Command::RecordVoice { name } => {
                let name = name.trim();
                if name.is_empty() {
                    return Err("Enter a name for the voice".into());
                }
                Plan::Voice { name: name.into() }
            }
        };
        self.start(plan);
        Ok(())
    }

    fn start(&mut self, plan: Plan) {
        self.abandon();
        self.view.error.clear();
        self.view.seconds = 0.0;
        self.view.turns.clear();
        self.view.words.clear();
        self.view.phase = Phase::Starting;
        self.view.status = "Waiting for microphone access…".into();
        self.emit(Event::Snapshot(self.view.clone()));
        self.activity = Activity::Asking {
            plan,
            deadline: Instant::now() + PERMISSION_BOUND,
        };
        let (host, replies, generation) = (
            Arc::clone(&self.host),
            self.replies.clone(),
            self.generation,
        );
        std::thread::spawn(move || {
            let _ = replies.send(Input::Permission(generation, host.request_microphone()));
        });
    }

    fn permission(&mut self, result: Result<(), String>) -> Result<(), Failure> {
        let Activity::Asking { plan, .. } = core::mem::replace(&mut self.activity, Activity::Idle)
        else {
            return Ok(());
        };
        result.map_err(Failure::Input)?;
        self.prepare(plan)
    }

    /// Loads English when the plan needs it, then begins.
    fn prepare(&mut self, plan: Plan) -> Result<(), Failure> {
        let remembered = match &plan {
            Plan::Listen { remembered } => *remembered,
            Plan::Voice { .. } => return self.begin(plan),
        };
        self.english
            .send(self.generation, EnglishJob::Load { remembered }, LOAD_BOUND)?;
        self.phase(Phase::Starting, "Loading English transcription…");
        self.activity = Activity::Loading { plan };
        Ok(())
    }

    fn begin(&mut self, plan: Plan) -> Result<(), Failure> {
        if let Plan::Voice { name } = plan {
            return match self.open(Some(name)) {
                Ok(()) => Ok(()),
                Err(reason) => Err(Failure::Input(reason)),
            };
        }
        self.speaker
            .send(self.generation, SpeakerJob::Begin, REPLY_BOUND)?;
        self.activity = Activity::Beginning;
        Ok(())
    }

    /// Opens the microphone, for a voice to enroll or for the stream already begun.
    fn open(&mut self, voice: Option<String>) -> Result<(), String> {
        let (sender, sound) = crossbeam_channel::bounded(SOUND_CAPACITY);
        let overrun = Arc::new(AtomicBool::new(false));
        let sink = Sink {
            sound: sender,
            overrun: Arc::clone(&overrun),
        };
        self.holding = true;
        self.host.recording(true);
        let (microphone, rate) = match self.host.open_microphone(sink) {
            Ok(opened) => opened,
            Err(reason) => {
                self.release();
                return Err(reason);
            }
        };
        let limit = if voice.is_some() {
            MAX_ENROLLMENT
        } else {
            RATE * SESSION_SECONDS
        };
        let capture = match Capture::new(rate, limit) {
            Ok(capture) => capture,
            Err(error) => {
                drop(microphone);
                self.release();
                return Err(error.to_string());
            }
        };
        let enrolling = voice.is_some();
        self.activity = Activity::Recording(Box::new(Recording {
            microphone,
            sound,
            overrun,
            capture,
            sent: 0,
            shown: 0,
            voice,
            deadline: Instant::now() + Duration::from_secs((limit / RATE + 5) as u64),
        }));
        self.phase(
            Phase::Recording,
            if enrolling {
                "Speak naturally for 2–10 seconds"
            } else {
                "Listening · results appear as you speak"
            },
        );
        Ok(())
    }

    fn sound(&mut self, sound: Option<Sound>) {
        let result = match sound {
            Some(Sound::Samples(samples)) => self.record(&samples),
            Some(Sound::Failed(reason)) => self.close(Some(reason)),
            None => self.close(Some("The microphone stopped".into())),
        };
        if let Err(failure) = result {
            self.fail(failure);
        }
    }

    fn record(&mut self, samples: &[f32]) -> Result<(), Failure> {
        let Activity::Recording(recording) = &mut self.activity else {
            return Ok(());
        };
        if recording.overrun.load(Ordering::Acquire) {
            return Err(Failure::Overrun);
        }
        if let Err(error) = recording.capture.push(samples) {
            return self.close(Some(error.to_string()));
        }
        if recording.voice.is_none() && recording.capture.samples.len() >= BATCH {
            self.send_batch(self.speaker.pending.is_empty() && self.english.pending.is_empty())?;
        }
        let Activity::Recording(recording) = &mut self.activity else {
            return Ok(());
        };
        let total = recording.sent + recording.capture.samples.len();
        let full = recording.capture.full();
        if total >= recording.shown + SECONDS_STEP {
            recording.shown = total;
            self.duration(seconds(total));
        }
        if full {
            return self.close(None);
        }
        Ok(())
    }

    /// Sends the samples captured since the last batch, possibly none, to the speaker thread.
    fn send_batch(&mut self, draft: bool) -> Result<(), Failure> {
        if let Activity::Recording(recording) = &mut self.activity {
            let samples = core::mem::take(&mut recording.capture.samples);
            recording.sent += samples.len();
            let job = SpeakerJob::Samples { samples, draft };
            self.speaker.send(self.generation, job, REPLY_BOUND)?;
        }
        Ok(())
    }

    /// Ends the current batch early asking for a draft, once the English thread of a recording has nothing queued.
    fn end_batch(&mut self) -> Result<(), Failure> {
        if self.english.pending.is_empty()
            && matches!(&self.activity, Activity::Recording(recording) if recording.voice.is_none())
        {
            self.send_batch(true)?;
        }
        Ok(())
    }

    /// Closes the device, queues the tail and finishes, or enrolls a recorded voice.
    /// `lost` is why the device stopped on its own.
    fn close(&mut self, lost: Option<String>) -> Result<(), Failure> {
        let Activity::Recording(recording) = core::mem::replace(&mut self.activity, Activity::Idle)
        else {
            return Ok(());
        };
        let Recording {
            microphone,
            sound,
            overrun,
            mut capture,
            sent,
            voice,
            ..
        } = *recording;
        drop(microphone);
        self.draft = None;
        if overrun.load(Ordering::Acquire) {
            return Err(Failure::Overrun);
        }
        for sound in sound.try_iter() {
            if let Sound::Samples(samples) = sound {
                capture.push(&samples)?;
            }
        }
        let tail = capture.finish()?;
        self.duration(seconds(sent + tail.len()));
        if let Some(name) = voice {
            if let Some(reason) = lost {
                return Err(Failure::Input(reason));
            }
            self.enroll(name, &tail);
            return Ok(());
        }
        for batch in batches(&tail) {
            let job = SpeakerJob::Samples {
                samples: batch.to_vec(),
                draft: false,
            };
            self.speaker.send(self.generation, job, REPLY_BOUND)?;
        }
        self.finish(lost)
    }

    fn finish(&mut self, lost: Option<String>) -> Result<(), Failure> {
        self.speaker
            .send(self.generation, SpeakerJob::Finish, REPLY_BOUND)?;
        self.activity = Activity::Finishing {
            finished: false,
            lost,
        };
        self.phase(Phase::Stopping, "Finishing local analysis…");
        Ok(())
    }

    fn enroll(&mut self, name: String, samples: &[f32]) {
        self.view.error.clear();
        let result = enrollment(samples).and_then(|samples| {
            self.speaker.send(
                self.generation,
                SpeakerJob::Enroll {
                    name: name.clone(),
                    samples: samples.to_vec(),
                },
                REPLY_BOUND,
            )?;
            Ok(seconds(samples.len()))
        });
        match result {
            Ok(seconds) => {
                self.activity = Activity::Enrolling { name, seconds };
                self.phase(Phase::Stopping, "Analyzing recording…");
            }
            Err(failure) => self.fail(failure),
        }
    }

    fn speaker_output(&mut self, output: SpeakerOutput) -> Result<(), Failure> {
        match output {
            SpeakerOutput::Loaded => {
                self.loaded = true;
                self.progress(None);
                self.phase(Phase::Idle, "Ready to listen");
            }
            SpeakerOutput::Begun => {
                if !matches!(self.activity, Activity::Beginning) {
                    return Err(Failure::Channel);
                }
                if let Err(reason) = self.open(None) {
                    self.finish(Some(reason))?;
                }
            }
            SpeakerOutput::Forgotten => {}
            SpeakerOutput::Names(names) => {
                if matches!(self.activity, Activity::Enrolling { .. })
                    && let Activity::Enrolling { name, seconds } =
                        core::mem::replace(&mut self.activity, Activity::Idle)
                {
                    self.release();
                    self.names(names);
                    self.duration(seconds);
                    self.phase(Phase::Idle, &format!("Voice saved for {name}"));
                }
            }
            SpeakerOutput::Finalized { finalized, draft } => {
                let turns = finalized
                    .turns
                    .into_iter()
                    .map(Segment::turn)
                    .collect::<Result<_, _>>()?;
                self.timeline(turns, Vec::new());
                for segment in finalized.segments {
                    self.english.send(
                        self.generation,
                        EnglishJob::Transcribe(segment),
                        REPLY_BOUND,
                    )?;
                }
                if let Some(draft) = draft
                    && matches!(self.activity, Activity::Recording(_))
                {
                    self.draft = Some(draft);
                    self.transcribe_draft()?;
                }
                match &mut self.activity {
                    Activity::Finishing { finished, .. } if self.speaker.pending.is_empty() => {
                        *finished = true;
                        self.complete();
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn english_output(&mut self, output: EnglishOutput) -> Result<(), Failure> {
        match output {
            EnglishOutput::Loaded(backend) => {
                self.progress(None);
                self.emit(Event::Backend(backend));
                let Activity::Loading { plan } =
                    core::mem::replace(&mut self.activity, Activity::Idle)
                else {
                    return Err(Failure::Channel);
                };
                self.begin(plan)?;
            }
            EnglishOutput::Words {
                words,
                replaces,
                end,
                draft,
                moved,
            } => {
                if moved {
                    self.emit(Event::Backend(Backend::Cpu));
                }
                let words = words
                    .into_iter()
                    .map(Segment::word)
                    .collect::<Result<Vec<_>, _>>()?;
                if draft {
                    let second = |sample| {
                        usize::try_from(sample)
                            .map(seconds)
                            .map_err(|_| Failure::Channel)
                    };
                    let replaced = second(replaces.start)?..second(replaces.end)?;
                    let mut shown: Vec<Segment> = self
                        .view
                        .provisional
                        .iter()
                        .filter(|word| !replaced.contains(&word.start))
                        .cloned()
                        .collect();
                    shown.extend(words);
                    shown.sort_by(|left, right| left.start.total_cmp(&right.start));
                    self.provisional(shown);
                } else {
                    self.timeline(Vec::new(), words);
                    let end = seconds(usize::try_from(end).map_err(|_| Failure::Channel)?);
                    if self.view.provisional.iter().any(|word| word.start < end) {
                        let kept = self
                            .view
                            .provisional
                            .iter()
                            .filter(|word| word.start >= end)
                            .cloned()
                            .collect();
                        self.provisional(kept);
                    }
                }
                self.transcribe_draft()?;
                self.end_batch()?;
                self.complete();
            }
        }
        Ok(())
    }

    /// Returns to idle once the stream finished and the English queue drained.
    fn complete(&mut self) {
        let Activity::Finishing {
            finished: true,
            lost,
        } = &mut self.activity
        else {
            return;
        };
        if !self.english.pending.is_empty() {
            if self.view.status != "Finishing English transcription…" {
                self.phase(Phase::Stopping, "Finishing English transcription…");
            }
            return;
        }
        let lost = lost.take();
        self.activity = Activity::Idle;
        self.provisional(Vec::new());
        self.release();
        match lost {
            Some(reason) => {
                self.view.error = reason;
                self.phase(Phase::Idle, "Try another recording");
            }
            None => self.phase(Phase::Idle, "Listening complete"),
        }
    }

    fn stop(&mut self) {
        let result = match &mut self.activity {
            Activity::Asking { .. } | Activity::Loading { .. } | Activity::Beginning => {
                self.abandon();
                self.phase(Phase::Idle, "Capture canceled");
                Ok(())
            }
            Activity::Recording(_) => self.close(None),
            _ => Ok(()),
        };
        if let Err(failure) = result {
            self.fail(failure);
        }
    }

    fn reset(&mut self) {
        if !self.loaded {
            return;
        }
        self.abandon();
        let forgotten = self
            .speaker
            .send(self.generation, SpeakerJob::Forget, REPLY_BOUND);
        self.view = Snapshot {
            phase: Phase::Idle,
            status: "Ready to listen".into(),
            ..Snapshot::default()
        };
        self.emit(Event::Snapshot(self.view.clone()));
        if let Err(failure) = forgotten {
            self.fail(failure);
        }
    }

    /// Reports a failure. Microphone and enrollment problems return to idle with the voices kept.
    /// Anything else drops the voices and needs a reset.
    fn fail(&mut self, failure: Failure) {
        let recoverable = matches!(failure, Failure::Enrollment(_) | Failure::Input(_));
        self.abandon();
        self.view.error = failure.to_string();
        if recoverable {
            self.phase(Phase::Idle, "Try another recording");
            return;
        }
        if self.loaded {
            let _ = self
                .speaker
                .send(self.generation, SpeakerJob::Forget, REPLY_BOUND);
        }
        self.names(Vec::new());
        self.phase(Phase::Failed, "Listening stopped");
    }

    fn expire(&mut self) {
        let now = Instant::now();
        let expired = |deadline: Option<Instant>| deadline.is_some_and(|deadline| deadline <= now);
        if expired(self.speaker.deadline()) || expired(self.english.deadline()) {
            self.fail(Failure::Timeout);
            return;
        }
        let result = match &self.activity {
            Activity::Asking { deadline, .. } if *deadline <= now => Err(Failure::Input(
                "The microphone prompt was not answered".into(),
            )),
            Activity::Recording(recording) if recording.deadline <= now => self.close(None),
            _ => Ok(()),
        };
        if let Err(failure) = result {
            self.fail(failure);
        }
    }
}

#[cfg(test)]
mod tests;
