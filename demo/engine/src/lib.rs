mod choice;

use core::cell::{Cell, RefCell};
use sha2::{Digest, Sha256};
use std::rc::Rc;
use voice_turns::{Encoder, Engine, Finalized, Phonon, Stream};
use voice_turns_protocol::{
    Audio, EnglishSegment, Failure, Operation, Posted, Progress, Reply, Reporter, Request, Role,
    Segment, Stage, Ticket, Update,
};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    DedicatedWorkerGlobalScope, MessageEvent, ReadableStreamDefaultReader,
    ReadableStreamReadResult, Response,
};

/// A model file at a pinned Hugging Face revision, with the SHA-256 digest `scripts/models.sh` checks.
struct Model {
    name: &'static str,
    url: &'static str,
    sha256: &'static str,
}

const SPEAKER: Model = Model {
    name: "speaker.onnx",
    url: "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
    sha256: "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
};

const SEGMENTATION: Model = Model {
    name: "segmentation.onnx",
    url: "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx",
    sha256: "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25",
};

const PHONON: Model = Model {
    name: "phonon-2.bps.tar.zst",
    url: "https://huggingface.co/FermionResearch/Phonon-2/resolve/3e6ab3a81d73b4d424ff34cc72535deb606378ef/phonon-2.bps.tar.zst",
    sha256: "98125795b6dda72f5c6eee9ba33d19815df65dcb18b50a357bf9f73c9935309e",
};

/// What this worker hosts, from the role in its name.
enum Worker {
    Speakers(Speakers),
    /// Phonon-2 loads on the first Load English.
    English(Option<Box<English>>),
}

struct Speakers {
    engine: Engine,
    stream: Option<Stream>,
}

struct English {
    model: Phonon,
    encoder: Encoder,
}

impl English {
    async fn load(
        backend: Option<voice_turns_protocol::Backend>,
        reporter: &RefCell<Reporter<'_>>,
    ) -> Result<Self, Failure> {
        let model = {
            let [archive] = download([&PHONON], reporter).await?;
            let mut reporter = reporter.borrow_mut();
            reporter.report(Progress::begin(Stage::Unpack));
            Phonon::load_with_progress(&archive, |done, total| {
                reporter.report(Progress {
                    stage: Stage::Unpack,
                    done,
                    total,
                });
            })?
        };
        reporter
            .borrow_mut()
            .report(Progress::begin(Stage::Prepare));
        let encoder = model
            .choose(backend.map(Into::into), &choice::Browser)
            .await;
        Ok(Self { model, encoder })
    }

    async fn handle(
        english: &mut Option<Box<Self>>,
        ticket: Ticket,
        operation: Operation,
    ) -> Result<Update, Failure> {
        match operation {
            Operation::LoadEnglish { backend } => {
                if english.is_none() {
                    let mut send = |progress| progress_of(ticket, progress);
                    let reporter = RefCell::new(Reporter::new(&mut send));
                    *english = Some(Box::new(Self::load(backend, &reporter).await?));
                }
                Ok(Update {
                    backend: english
                        .as_ref()
                        .map(|english| english.encoder.backend().into()),
                    ..Update::default()
                })
            }
            Operation::Transcribe(relayed) => {
                let english = english.as_mut().ok_or(Failure::Channel)?;
                let relayed = voice_turns::Segment {
                    start: relayed.start,
                    samples: relayed.audio.0.to_vec(),
                    turns: serde_wasm_bindgen::from_value(relayed.turns)
                        .map_err(|_| Failure::Channel)?,
                    from: relayed.from,
                    draft: relayed.draft,
                };
                let (transcribed, moved) = english
                    .model
                    .transcribe_or_fall_back(&relayed, &mut english.encoder)
                    .await?;
                let replaces = relayed
                    .draft
                    .then(|| {
                        let samples = relayed.replaces(&transcribed);
                        Ok::<_, Failure>(
                            voice_turns_protocol::seconds(samples.start)?
                                ..voice_turns_protocol::seconds(samples.end)?,
                        )
                    })
                    .transpose()?;
                let words = transcribed
                    .into_iter()
                    .map(Segment::word)
                    .collect::<Result<_, _>>()?;
                Ok(Update {
                    words,
                    backend: moved.then_some(voice_turns_protocol::Backend::Cpu),
                    replaces,
                    ..Update::default()
                })
            }
            _ => Err(Failure::Channel),
        }
    }
}

fn scope() -> DedicatedWorkerGlobalScope {
    js_sys::global().unchecked_into()
}

fn failure(path: &str, cause: &str) -> Failure {
    Failure::Engine(format!("Could not load {path} ({cause})"))
}

fn rejected(path: &str) -> impl Fn(JsValue) -> Failure {
    move |error| {
        let cause = error.dyn_ref::<js_sys::Error>().map_or_else(
            || format!("{error:?}"),
            |error| format!("{}: {}", error.name(), error.message()),
        );
        failure(path, &cause)
    }
}

/// The body size the server declared, which counts received bytes only without a content encoding.
fn declared(response: &Response) -> Option<u64> {
    let headers = response.headers();
    if headers.get("content-encoding").ok()?.is_some() {
        return None;
    }
    headers.get("content-length").ok()??.parse().ok()
}

/// Fetches every model at once, reports the bytes received against their summed declared size
/// and rejects a body whose digest differs from the pinned one.
async fn download<const N: usize>(
    models: [&Model; N],
    reporter: &RefCell<Reporter<'_>>,
) -> Result<[Vec<u8>; N], Failure> {
    let fetches = models.map(|model| (model, scope().fetch_with_str(model.url)));
    let mut responses = Vec::with_capacity(N);
    for (model, fetch) in fetches {
        let response: Response = JsFuture::from(fetch)
            .await
            .map_err(rejected(model.name))?
            .dyn_into()
            .map_err(rejected(model.name))?;
        if !response.ok() {
            return Err(failure(model.name, &format!("HTTP {}", response.status())));
        }
        responses.push((model, response));
    }
    let total = responses
        .iter()
        .map(|(_, response)| declared(response))
        .sum::<Option<u64>>()
        .unwrap_or(0);
    let received = Cell::new(0);
    let report = || {
        reporter.borrow_mut().report(Progress {
            stage: Stage::Download,
            done: received.get(),
            total,
        });
    };
    report();
    let bodies = futures_util::future::try_join_all(responses.iter().map(|(model, response)| {
        let (received, report) = (&received, &report);
        async move {
            let reader: ReadableStreamDefaultReader = response
                .body()
                .ok_or_else(|| failure(model.name, "empty response"))?
                .get_reader()
                .unchecked_into();
            let capacity = declared(response).and_then(|size| usize::try_from(size).ok());
            let mut bytes = Vec::with_capacity(capacity.unwrap_or(0));
            let mut digest = Sha256::new();
            loop {
                let chunk: ReadableStreamReadResult = JsFuture::from(reader.read())
                    .await
                    .map_err(rejected(model.name))?
                    .unchecked_into();
                if chunk.get_done().unwrap_or(false) {
                    if format!("{:x}", digest.finalize()) != model.sha256 {
                        return Err(failure(model.name, "unexpected SHA-256 digest"));
                    }
                    return Ok::<_, Failure>(bytes);
                }
                let chunk: js_sys::Uint8Array = chunk.get_value().unchecked_into();
                let start = bytes.len();
                bytes.resize(start + chunk.length() as usize, 0);
                chunk.copy_to(&mut bytes[start..]);
                digest.update(&bytes[start..]);
                received.set(received.get() + u64::from(chunk.length()));
                report();
            }
        }
    }))
    .await?;
    Ok(bodies
        .try_into()
        .unwrap_or_else(|_| unreachable!("try_join_all yields one body per path")))
}

impl Speakers {
    async fn load(reporter: &RefCell<Reporter<'_>>) -> Result<Self, Failure> {
        let [speaker, segmentation] = download([&SPEAKER, &SEGMENTATION], reporter).await?;
        reporter
            .borrow_mut()
            .report(Progress::begin(Stage::Prepare));
        Ok(Self {
            engine: Engine::calibrated(speaker, segmentation)?,
            stream: None,
        })
    }

    fn relayed(english: voice_turns::Segment) -> Result<EnglishSegment, Failure> {
        Ok(EnglishSegment {
            start: english.start,
            audio: Audio(english.samples.as_slice().into()),
            turns: serde_wasm_bindgen::to_value(&english.turns).map_err(|_| Failure::Channel)?,
            from: english.from,
            draft: english.draft,
        })
    }

    /// Converts finalized turns for the chat and English segments for the English worker.
    fn timeline(result: Result<Finalized, voice_turns::Error>) -> Result<Update, Failure> {
        let finalized = result?;
        let segments = finalized
            .segments
            .into_iter()
            .map(Self::relayed)
            .collect::<Result<_, Failure>>()?;
        let turns = finalized
            .turns
            .into_iter()
            .map(Segment::turn)
            .collect::<Result<_, _>>()?;
        Ok(Update {
            turns,
            segments,
            ..Update::default()
        })
    }

    fn handle(&mut self, operation: Operation) -> Result<Update, Failure> {
        match operation {
            Operation::Enroll { name, audio } if self.stream.is_none() => {
                self.engine
                    .enroll(&name, &audio.0.to_vec())
                    .map_err(|error| Failure::Enrollment(error.to_string()))?;
                Ok(Update {
                    names: Some(self.engine.names().map(str::to_owned).collect()),
                    ..Update::default()
                })
            }
            Operation::ForgetVoice { name } if self.stream.is_none() => {
                self.engine.forget_voice(&name)?;
                Ok(Update {
                    names: Some(self.engine.names().map(str::to_owned).collect()),
                    ..Update::default()
                })
            }
            Operation::Begin if self.stream.is_none() => {
                self.stream = Some(self.engine.stream_with_english(true));
                Ok(Update::default())
            }
            Operation::Samples { audio, draft } => {
                let stream = self.stream.as_mut().ok_or(Failure::Channel)?;
                let mut update = Self::timeline(stream.push(&audio.0.to_vec()))?;
                if draft {
                    update.draft = stream.draft()?.map(Self::relayed).transpose()?;
                }
                Ok(update)
            }
            Operation::Finish => {
                Self::timeline(self.stream.take().ok_or(Failure::Channel)?.finish())
            }
            _ => Err(Failure::Channel),
        }
    }
}

impl Worker {
    async fn handle(&mut self, ticket: Ticket, operation: Operation) -> Result<Update, Failure> {
        match self {
            Self::Speakers(speakers) => speakers.handle(operation),
            Self::English(english) => English::handle(english, ticket, operation).await,
        }
    }
}

/// Posts how far the load of the request under `ticket` got.
fn progress_of(ticket: Ticket, progress: Progress) {
    let posted =
        serde_wasm_bindgen::to_value(&Posted::Progress { ticket, progress }).unwrap_throw();
    scope().post_message(&posted).unwrap_throw();
}

/// Replies with the segment audio transferred instead of copied.
fn reply(ticket: Ticket, result: Result<Update, Failure>) -> Result<(), JsValue> {
    let transfer = js_sys::Array::new();
    if let Ok(update) = &result {
        for english in update.segments.iter().chain(&update.draft) {
            transfer.push(&english.audio.0.buffer());
        }
    }
    let reply = serde_wasm_bindgen::to_value(&Posted::Reply(Reply { ticket, result }))?;
    scope().post_message_with_transfer(&reply, &transfer)
}

#[wasm_bindgen(start)]
pub async fn start() -> Result<(), JsValue> {
    let (role, generation) =
        Role::parse(&scope().name()).ok_or_else(|| JsValue::from_str("Invalid worker name"))?;
    let startup = Ticket {
        generation,
        sequence: 0,
    };
    #[cfg(feature = "threads")]
    {
        const MAX_THREADS: usize = 16;
        let threads = (scope().navigator().hardware_concurrency() as usize).clamp(1, MAX_THREADS);
        if JsFuture::from(wasm_bindgen_rayon::init_thread_pool(threads))
            .await
            .is_err()
        {
            let failure = Failure::Engine("Could not start the worker threads".into());
            return reply(startup, Err(failure));
        }
    }
    let worker = match role {
        Role::Speakers => {
            let mut send = |progress| progress_of(startup, progress);
            match Speakers::load(&RefCell::new(Reporter::new(&mut send))).await {
                Ok(speakers) => Worker::Speakers(speakers),
                Err(error) => return reply(startup, Err(error)),
            }
        }
        Role::English => Worker::English(None),
    };
    let worker = Rc::new(RefCell::new(Some(worker)));
    let handler = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
        let request: Request = serde_wasm_bindgen::from_value(event.data()).unwrap_throw();
        let worker = Rc::clone(&worker);
        spawn_local(async move {
            let Some(mut current) = worker.take() else {
                return reply(request.ticket, Err(Failure::Channel)).unwrap_throw();
            };
            let result = current.handle(request.ticket, request.operation).await;
            worker.replace(Some(current));
            reply(request.ticket, result).unwrap_throw();
        });
    });
    scope().set_onmessage(Some(handler.as_ref().unchecked_ref()));
    handler.forget();
    reply(startup, Ok(Update::default()))
}
