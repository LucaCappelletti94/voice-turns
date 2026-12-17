use crate::{Session, audio, client::Client};
use core::cell::{Cell, RefCell};
use futures_channel::{mpsc, oneshot};
use futures_util::{
    FutureExt, StreamExt,
    future::{AbortHandle, Abortable},
};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use std::{collections::VecDeque, rc::Rc};
use voice_turns_protocol::{
    Audio, BATCH, EnglishSegment, Failure, MAX_ENROLLMENT, Operation, Progress, RATE, Role,
    batches, enrollment,
};
use wasm_bindgen_futures::spawn_local;

const SESSION_SECONDS: usize = 600;

impl From<audio::AudioError> for Failure {
    fn from(error: audio::AudioError) -> Self {
        Self::Input(error.to_string())
    }
}

#[derive(Default)]
struct Control {
    native: Option<Rc<crate::native::Native>>,
    generation: u32,
    speakers: Option<Rc<Client>>,
    /// Opened on the first recognition.
    english: Option<Rc<Client>>,
    abort: Option<AbortHandle>,
    stop: Option<oneshot::Sender<()>>,
}

/// What the relay hands the English worker's queue.
enum English {
    Segment(EnglishSegment),
    /// The newest draft, or none once the microphone stopped.
    Draft(Option<EnglishSegment>),
}

/// Sends audio to the speaker worker, appends its turns and queues its English segments and drafts.
struct Relay<'a> {
    controller: Controller,
    speakers: &'a Client,
    english: mpsc::UnboundedSender<English>,
    /// Whether batches ask for drafts, which they do until the microphone stops.
    drafting: Cell<bool>,
    /// English segments and drafts queued, in flight or kept, which a batch waits out before asking for a draft.
    outstanding: &'a Cell<usize>,
}

impl Relay<'_> {
    /// Sends a batch, asking for a draft with `draft` while the microphone records.
    async fn submit(&self, audio: Audio, advance: usize, draft: bool) -> Result<(), Failure> {
        let draft = draft && self.drafting.get() && self.outstanding.get() == 0;
        let update = self
            .speakers
            .request(Operation::Samples { audio, draft })
            .await?;
        self.relay(update, advance);
        Ok(())
    }

    /// Drops the draft the English queue keeps and asks for no more.
    fn stop_drafting(&self) {
        if self.drafting.replace(false) {
            self.english
                .unbounded_send(English::Draft(None))
                .expect("The English queue outlives the relay");
        }
    }

    /// Finishes the stream and closes the English queue.
    async fn finish(self) -> Result<(), Failure> {
        let update = self.speakers.request(Operation::Finish).await?;
        self.relay(update, 0);
        Ok(())
    }

    fn relay(&self, mut update: voice_turns_protocol::Update, advance: usize) {
        let draft = update
            .draft
            .take()
            .filter(|_| self.drafting.get())
            .map(|draft| English::Draft(Some(draft)));
        for english in update.segments.drain(..).map(English::Segment).chain(draft) {
            self.outstanding.set(self.outstanding.get() + 1);
            self.english
                .unbounded_send(english)
                .expect("The English queue outlives the relay");
        }
        self.controller.append(update, advance);
    }
}

#[derive(Clone, Copy)]
pub struct Controller {
    state: RwSignal<Session>,
    control: StoredValue<Control, LocalStorage>,
}

impl Controller {
    pub fn new(state: RwSignal<Session>) -> Self {
        let controller = Self {
            state,
            control: StoredValue::new_local(Control {
                native: crate::native::Native::open(state),
                ..Control::default()
            }),
        };
        if controller.native().is_none() {
            controller.clear();
        }
        controller
    }

    /// Returns the app connection when Tauri hosts the page.
    fn native(self) -> Option<Rc<crate::native::Native>> {
        self.control
            .with_value(|control| control.native.as_ref().map(Rc::clone))
    }

    fn reset(self) {
        self.control.update_value(|control| {
            if let Some(handle) = control.abort.take() {
                handle.abort();
            }
            control.stop = None;
            control.speakers = None;
            control.english = None;
            control.generation += 1;
        });
    }

    pub fn clear(self) {
        if let Some(native) = self.native() {
            native.clear();
            return;
        }
        self.reset();
        self.state.set(Session::default());
        let generation = self.control.with_value(|control| control.generation);
        self.run(async move {
            let client = Client::open(Role::Speakers, generation, self.show()).await?;
            self.control
                .update_value(|control| control.speakers = Some(Rc::new(client)));
            self.status("idle", "Ready to listen");
            Ok(())
        });
    }

    fn run(self, task: impl Future<Output = Result<(), Failure>> + 'static) {
        let (handle, registration) = AbortHandle::new_pair();
        self.control
            .update_value(|control| control.abort = Some(handle));
        spawn_local(async move {
            if let Ok(Err(error)) = Abortable::new(task, registration).await {
                self.fail(error);
            }
        });
    }

    /// Shows a failure. Microphone and enrollment problems return to idle with the voices kept,
    /// anything else drops the workers and needs a reset.
    fn fail(self, error: Failure) {
        let recoverable = matches!(error, Failure::Enrollment(_) | Failure::Input(_));
        if !recoverable {
            self.reset();
        }
        self.state.update(|state| {
            state.provisional(Vec::new(), ..);
            state.error = error.to_string();
            if recoverable {
                state.phase = "idle";
                state.status = "Try another recording".into();
            } else {
                state.names.clear();
                state.phase = "failed";
                state.status = "Listening stopped".into();
            }
        });
    }

    /// Forgets the voice named `name`, which leaves the shown names before the speaker worker answers.
    /// The worker answers in arrival order, so a request sent after this one finds the voice gone.
    pub fn forget(self, name: &str) {
        if let Some(native) = self.native() {
            native.forget(name);
            return;
        }
        if !self.state.with_untracked(|state| state.phase == "idle") {
            return;
        }
        let Some((speakers, generation)) = self.control.with_value(|control| {
            let speakers = control.speakers.as_ref().map(Rc::clone)?;
            Some((speakers, control.generation))
        }) else {
            return;
        };
        let name = name.to_owned();
        self.state.update(|state| {
            state.names.retain(|existing| *existing != name);
            state.error.clear();
        });
        spawn_local(async move {
            if let Err(error) = speakers.request(Operation::ForgetVoice { name }).await
                && self.control.with_value(|control| control.generation) == generation
            {
                self.fail(error);
            }
        });
    }

    /// Shows the stage of a worker's load under the status.
    fn show(self) -> impl Fn(Option<Progress>) + 'static {
        move |progress| self.state.update(|state| state.progress = progress)
    }

    fn status(self, phase: &'static str, status: &str) {
        self.state.update(|state| {
            state.phase = phase;
            state.status = status.into();
        });
    }

    pub fn stop(self) {
        if let Some(native) = self.native() {
            native.stop();
            return;
        }
        match self.state.with_untracked(|state| state.phase) {
            "starting" => {
                self.reset();
                self.state.update(|state| {
                    state.phase = "failed";
                    state.status = "Capture canceled".into();
                    state.error = "Reset to start a new session".into();
                    state.names.clear();
                    state.progress = None;
                });
            }
            "recording" => {
                self.status("stopping", "Finishing local analysis…");
                self.control.update_value(|control| {
                    if let Some(stop) = control.stop.take() {
                        let _ = stop.send(());
                    }
                });
            }
            _ => {}
        }
    }

    /// Starts the microphone, recognizing speakers without `name` and recording that voice with one.
    pub fn start(self, name: &str) {
        if let Some(native) = self.native() {
            native.start(name);
            return;
        }
        if !self.state.with_untracked(|state| state.phase == "idle") {
            return;
        }
        let Some(speakers) = self
            .control
            .with_value(|control| control.speakers.as_ref().map(Rc::clone))
        else {
            return;
        };
        let name = name.trim().to_owned();
        self.state.update(|state| {
            state.error.clear();
            state.seconds = 0.0;
            if name.is_empty() {
                state.messages.clear();
            }
        });
        self.status("starting", "Preparing audio…");
        let (stop, stopped) = oneshot::channel();
        self.control
            .update_value(|control| control.stop = Some(stop));
        // Still inside the click, which Safari requires for starting audio.
        let opening = audio::Device::prepare();
        self.run(async move {
            let device = opening?;
            if !name.is_empty() {
                self.status("starting", "Waiting for microphone access…");
                let samples = self.record(stopped, device, None).await?;
                return self.enroll(&speakers, name, &samples).await;
            }
            self.recognize(&speakers, device, stopped).await?;
            self.status("idle", "Listening complete");
            Ok(())
        });
    }

    /// Opens the English worker on first use and loads Phonon-2 there.
    async fn english(self) -> Result<Rc<Client>, Failure> {
        let (generation, opened) = self
            .control
            .with_value(|control| (control.generation, control.english.as_ref().map(Rc::clone)));
        let client = match opened {
            Some(client) => client,
            None => {
                let client = Rc::new(Client::open(Role::English, generation, self.show()).await?);
                self.control
                    .update_value(|control| control.english = Some(Rc::clone(&client)));
                client
            }
        };
        client
            .request(Operation::LoadEnglish {
                backend: crate::client::remembered(),
            })
            .await?;
        Ok(client)
    }

    /// Streams the microphone to the speaker worker while the English worker drains the segments it finalizes.
    /// A lost microphone still finishes the stream and drains the queue before it is reported.
    async fn recognize(
        self,
        speakers: &Client,
        device: audio::Device,
        stopped: oneshot::Receiver<()>,
    ) -> Result<(), Failure> {
        self.state
            .update(|state| state.status = "Loading English transcription…".into());
        let english = self.english().await?;
        speakers.request(Operation::Begin).await?;
        let (queue, segments) = mpsc::unbounded();
        let outstanding = Cell::new(0);
        let (end_batch, batch_ends) = mpsc::unbounded();
        let relay = Relay {
            controller: self,
            speakers,
            english: queue,
            drafting: Cell::new(true),
            outstanding: &outstanding,
        };
        let feeding = async move {
            self.status("starting", "Waiting for microphone access…");
            let lost = match self.microphone(&relay, stopped, device, batch_ends).await {
                Ok(()) => None,
                Err(Failure::Input(input)) => Some(Failure::Input(input)),
                Err(error) => return Err(error),
            };
            relay.finish().await?;
            self.status("stopping", "Finishing English transcription…");
            Ok(lost)
        };
        let (lost, ()) = futures_util::try_join!(
            feeding,
            self.transcribe(&english, segments, &outstanding, end_batch)
        )?;
        lost.map_or(Ok(()), Err)
    }

    /// Sends queued English segments to the English worker one request at a time until the queue closes,
    /// and the newest draft whenever no segment waits, counting down `outstanding` for each job answered or dropped.
    /// After a reply that leaves nothing to send, it asks the capture through `end_batch` to end its batch early.
    async fn transcribe(
        self,
        english: &Client,
        mut queue: mpsc::UnboundedReceiver<English>,
        outstanding: &Cell<usize>,
        end_batch: mpsc::UnboundedSender<()>,
    ) -> Result<(), Failure> {
        let keep = |job: English,
                    segments: &mut VecDeque<EnglishSegment>,
                    draft: &mut Option<EnglishSegment>| {
            match job {
                English::Segment(segment) => segments.push_back(segment),
                English::Draft(newest) => {
                    if core::mem::replace(draft, newest).is_some() {
                        outstanding.set(outstanding.get() - 1);
                    }
                }
            }
        };
        let mut segments = VecDeque::new();
        let mut draft = None;
        loop {
            if segments.is_empty() && draft.is_none() {
                match queue.next().await {
                    Some(job) => keep(job, &mut segments, &mut draft),
                    None => break,
                }
            }
            while let Ok(job) = queue.try_recv() {
                keep(job, &mut segments, &mut draft);
            }
            let (segment, provisional) = match segments.pop_front() {
                Some(segment) => (segment, false),
                None => match draft.take() {
                    Some(draft) => (draft, true),
                    None => continue,
                },
            };
            let end = seconds(segment.start as usize + segment.audio.0.length() as usize);
            let update = english.request(Operation::Transcribe(segment)).await?;
            outstanding.set(outstanding.get() - 1);
            if provisional {
                let replaced = update.replaces.ok_or(Failure::Channel)?;
                self.state
                    .update(|state| state.provisional(update.words, replaced));
            } else {
                self.state.update(|state| state.settle(update.words, end));
            }
            while let Ok(job) = queue.try_recv() {
                keep(job, &mut segments, &mut draft);
            }
            if segments.is_empty() && draft.is_none() {
                // The capture stops listening once the microphone stops.
                let _ = end_batch.unbounded_send(());
            }
        }
        self.state.update(|state| state.provisional(Vec::new(), ..));
        Ok(())
    }

    async fn enroll(self, client: &Client, name: String, samples: &[f32]) -> Result<(), Failure> {
        let samples = enrollment(samples)?;
        let status = format!("Voice saved for {name}");
        let audio = Audio(samples.into());
        let update = client.request(Operation::Enroll { name, audio }).await?;
        self.state.update(|state| {
            state.names = update.names.unwrap_or_default();
            state.seconds = seconds(samples.len());
        });
        self.status("idle", &status);
        Ok(())
    }

    fn append(self, update: voice_turns_protocol::Update, count: usize) {
        self.state.update(|state| {
            state.seconds += seconds(count);
            state.append(update);
        });
    }

    async fn microphone(
        self,
        relay: &Relay<'_>,
        stopped: oneshot::Receiver<()>,
        device: audio::Device,
        batch_ends: mpsc::UnboundedReceiver<()>,
    ) -> Result<(), Failure> {
        let (sender, mut pending) = mpsc::channel(RATE * SESSION_SECONDS / BATCH - 1);
        let recording = async {
            let tail = self
                .record(stopped, device, Some((sender, batch_ends)))
                .await;
            relay.stop_drafting();
            tail
        };
        let analysis = async {
            let mut next = pending.next().await;
            while let Some(audio) = next {
                let waiting = pending.try_recv().ok();
                relay.submit(audio, 0, waiting.is_none()).await?;
                next = match waiting {
                    Some(audio) => Some(audio),
                    None => pending.next().await,
                };
            }
            Ok(())
        };
        let (tail, ()) = futures_util::try_join!(recording, analysis)?;
        for batch in batches(&tail) {
            relay.submit(Audio(batch.into()), 0, false).await?;
        }
        Ok(())
    }

    /// Records until stopped, sending batches to `analysis` and ending a batch early on each request it receives,
    /// or returns the whole recording for enrollment without `analysis`.
    async fn record(
        self,
        stopped: oneshot::Receiver<()>,
        device: audio::Device,
        analysis: Option<(mpsc::Sender<Audio>, mpsc::UnboundedReceiver<()>)>,
    ) -> Result<Vec<f32>, Failure> {
        let enrolling = analysis.is_none();
        let (mut analysis, batch_ends) = analysis.unzip();
        let mut batch_ends = match batch_ends {
            Some(batch_ends) => batch_ends.left_stream(),
            None => futures_util::stream::pending().right_stream(),
        };
        let limit = if enrolling {
            MAX_ENROLLMENT
        } else {
            RATE * SESSION_SECONDS
        };
        let mut capture = audio::Capture::new(device.rate(), limit)?;
        let (mut sender, mut chunks) = mpsc::channel::<Vec<f32>>(capture.queue_capacity());
        let (ended, ending) = oneshot::channel();
        let end = Rc::new(RefCell::new(Some(ended)));
        let input = audio::Microphone::open(
            device,
            {
                let end = Rc::clone(&end);
                move |samples| {
                    if sender.try_send(samples).is_err()
                        && let Some(sender) = end.take()
                    {
                        let _ = sender.send(Err(Failure::Overrun));
                    }
                }
            },
            move || {
                if let Some(sender) = end.take() {
                    let _ = sender.send(Ok(()));
                }
            },
        )
        .await?;
        let mut timeout = TimeoutFuture::new((limit / RATE * 1000) as u32).fuse();
        let mut stopped = stopped.fuse();
        let mut ending = ending.fuse();
        self.status(
            "recording",
            if enrolling {
                "Speak naturally for 2–10 seconds"
            } else {
                "Listening · results appear as you speak"
            },
        );
        let mut sent = 0;
        while !capture.full() {
            let next = futures_util::select_biased! {
                status = ending => { status.map_err(|_| Failure::Channel)??; break; },
                _ = stopped => break,
                _ = timeout => break,
                next = chunks.next().fuse() => next,
                ended = batch_ends.next() => {
                    if let (Some(()), Some(analysis)) = (ended, &mut analysis) {
                        send_batch(analysis, &mut capture, &mut sent)?;
                    }
                    continue;
                },
            };
            let Some(samples) = next else { break };
            capture.push(&samples)?;
            self.state
                .update(|state| state.seconds = seconds(sent + capture.samples.len()));
            if let Some(analysis) = &mut analysis
                && capture.samples.len() >= BATCH
            {
                send_batch(analysis, &mut capture, &mut sent)?;
            }
        }
        drop(input);
        self.status("stopping", "Finishing local analysis…");
        while let Ok(samples) = chunks.try_recv() {
            capture.push(&samples)?;
        }
        let tail = capture.finish()?;
        self.state
            .update(|state| state.seconds = seconds(sent + tail.len()));
        Ok(tail)
    }
}

/// Sends the samples captured since the last batch, possibly none, for recognition.
fn send_batch(
    analysis: &mut mpsc::Sender<Audio>,
    capture: &mut audio::Capture,
    sent: &mut usize,
) -> Result<(), Failure> {
    analysis
        .try_send(Audio(capture.samples.as_slice().into()))
        .map_err(|_| Failure::Overrun)?;
    *sent += capture.samples.len();
    capture.samples.clear();
    Ok(())
}

fn seconds(samples: usize) -> f64 {
    f64::from(u32::try_from(samples).expect("Audio is capped at ten minutes")) / 16000.0
}
