use core::cell::Cell;
use futures_channel::mpsc;
use futures_util::{
    StreamExt,
    future::{Either, select},
};
use gloo_events::EventListener;
use gloo_timers::future::TimeoutFuture;
use js_sys::Array;
use voice_turns_protocol::{
    Backend, Failure, Operation, Posted, Progress, Request, Role, Ticket, Update,
};
use wasm_bindgen::JsCast;
use web_sys::{MessageEvent, Worker, WorkerOptions, WorkerType};

/// The browser identity the remembered encoder belongs to.
fn browser() -> Option<(web_sys::Storage, String)> {
    let window = web_sys::window()?;
    let navigator = window.navigator();
    let key = format!(
        "voice-turns encoder {} {} {}",
        navigator.user_agent().ok()?,
        navigator.hardware_concurrency(),
        js_sys::Reflect::get(&window, &"crossOriginIsolated".into())
            .ok()?
            .is_truthy(),
    );
    Some((window.local_storage().ok()??, key))
}

/// The encoder the worker last reported on this browser.
pub fn remembered() -> Option<Backend> {
    let (storage, key) = browser()?;
    match storage.get_item(&key).ok()??.as_str() {
        "cpu" => Some(Backend::Cpu),
        "gpu" => Some(Backend::Gpu),
        "webgl" => Some(Backend::WebGl),
        _ => None,
    }
}

pub(crate) fn remember(backend: Backend) {
    let name = match backend {
        Backend::Cpu => "cpu",
        Backend::Gpu => "gpu",
        Backend::WebGl => "webgl",
    };
    if let Some((storage, key)) = browser() {
        let _ = storage.set_item(&key, name);
    }
}

pub struct Client {
    worker: Worker,
    generation: u32,
    sequence: Cell<u32>,
    /// Shows the stage of a load, or hides it with `None` when the load ends.
    show: Box<dyn Fn(Option<Progress>)>,
}

impl Drop for Client {
    fn drop(&mut self) {
        self.worker.terminate();
    }
}

impl Client {
    pub async fn open(
        role: Role,
        generation: u32,
        show: impl Fn(Option<Progress>) + 'static,
    ) -> Result<Self, Failure> {
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        options.set_name(&role.name(generation));
        let worker =
            Worker::new_with_options("./worker.js", &options).map_err(|_| Failure::Channel)?;
        let client = Self {
            worker,
            generation,
            sequence: Cell::new(0),
            show: Box::new(show),
        };
        client.receive(None).await?;
        Ok(client)
    }

    pub async fn request(&self, operation: Operation) -> Result<Update, Failure> {
        self.sequence.set(self.sequence.get() + 1);
        let update = self.receive(Some(operation)).await?;
        if let Some(backend) = update.backend {
            remember(backend);
        }
        Ok(update)
    }

    /// Waits for the reply under the current ticket, failing when the worker neither replies nor reports progress
    /// within the bound, 180 s for loads and 120 s for other requests.
    async fn receive(&self, operation: Option<Operation>) -> Result<Update, Failure> {
        let ticket = Ticket {
            generation: self.generation,
            sequence: self.sequence.get(),
        };
        let bound = match operation {
            None | Some(Operation::LoadEnglish { .. }) => 180_000,
            Some(_) => 120_000,
        };
        let (sender, mut posted) = mpsc::unbounded();
        let _message = {
            let sender = sender.clone();
            EventListener::new(&self.worker, "message", move |event| {
                let accepted = match serde_wasm_bindgen::from_value::<Posted>(
                    event.unchecked_ref::<MessageEvent>().data(),
                ) {
                    Ok(message) if ticket.accepts(message.ticket()) => Ok(message),
                    Ok(_) => return,
                    Err(_) => Err(Failure::Channel),
                };
                let _ = sender.unbounded_send(accepted);
            })
        };
        let _errors = ["error", "messageerror"].map(|kind| {
            let sender = sender.clone();
            EventListener::new(&self.worker, kind, move |_| {
                let _ = sender.unbounded_send(Err(Failure::Channel));
            })
        });
        if let Some(operation) = operation {
            let transfer = Array::new();
            if let Some(audio) = operation.audio() {
                transfer.push(&audio.0.buffer());
            }
            let request = serde_wasm_bindgen::to_value(&Request { ticket, operation })
                .map_err(|_| Failure::Channel)?;
            self.worker
                .post_message_with_transfer(&request, &transfer)
                .map_err(|_| Failure::Channel)?;
        }
        let mut shown = false;
        let result = loop {
            match select(posted.next(), TimeoutFuture::new(bound)).await {
                Either::Left((Some(Ok(Posted::Progress { progress, .. })), _)) => {
                    shown = true;
                    (self.show)(Some(progress));
                }
                Either::Left((Some(Ok(Posted::Reply(reply))), _)) => break reply.result,
                Either::Left((Some(Err(failure)), _)) => break Err(failure),
                Either::Left((None, _)) => break Err(Failure::Channel),
                Either::Right(_) => break Err(Failure::Timeout),
            }
        };
        if shown {
            (self.show)(None);
        }
        result
    }
}
