use crate::{Session, client};
use core::cell::{Cell, RefCell};
use futures_util::future::{Either, select};
use gloo_events::EventListener;
use gloo_timers::future::TimeoutFuture;
use js_sys::{Function, Object, Promise, Reflect};
use leptos::prelude::{Update as _, *};
use std::{collections::BTreeMap, rc::Rc};
use voice_turns_protocol::{Event, Failure, Update};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use wasm_bindgen_futures::{JsFuture, spawn_local};

pub struct Native {
    state: RwSignal<Session>,
    internals: JsValue,
    channel: RefCell<Option<Channel>>,
    visibility: RefCell<Option<EventListener>>,
    generation: Cell<u64>,
}

struct Channel {
    internals: JsValue,
    unregister: Function,
    identifier: JsValue,
    _callback: Closure<dyn FnMut(JsValue)>,
}

impl Drop for Channel {
    fn drop(&mut self) {
        let _ = self.unregister.call1(&self.internals, &self.identifier);
    }
}

/// Looks up a Tauri bridge method.
fn method(internals: &JsValue, name: &str) -> Result<Function, Failure> {
    Reflect::get(internals, &name.into())
        .map_err(reason)?
        .dyn_into::<Function>()
        .map_err(reason)
}

/// Preserves a rejected command's reason.
fn reason(error: JsValue) -> Failure {
    Failure::Input(error.as_string().unwrap_or_else(|| format!("{error:?}")))
}

/// Builds a command argument object.
fn object(fields: &[(&str, JsValue)]) -> Result<JsValue, Failure> {
    let object = Object::new();
    for (name, value) in fields {
        Reflect::set(&object, &(*name).into(), value).map_err(reason)?;
    }
    Ok(object.into())
}

/// Bounds a command acknowledgement to thirty seconds.
async fn acknowledgement(promise: Promise) -> Result<(), Failure> {
    match select(JsFuture::from(promise), TimeoutFuture::new(30_000)).await {
        Either::Left((result, _)) => result.map(|_| ()).map_err(reason),
        Either::Right(_) => Err(Failure::Timeout),
    }
}

/// The Tauri internals object when Tauri hosts the page.
fn internals() -> Option<JsValue> {
    let window = web_sys::window()?;
    let internals = Reflect::get(&window, &"__TAURI_INTERNALS__".into()).ok()?;
    (!internals.is_undefined() && !internals.is_null()).then_some(internals)
}

/// Whether Tauri hosts the page, whose navigation handler sends outside links to the system browser.
pub fn hosted() -> bool {
    internals().is_some()
}

impl Native {
    /// Connects only when the page is hosted by Tauri.
    pub fn open(state: RwSignal<Session>) -> Option<Rc<Self>> {
        let window = web_sys::window()?;
        let internals = internals()?;
        let native = Rc::new(Self {
            state,
            internals,
            channel: RefCell::new(None),
            visibility: RefCell::new(None),
            generation: Cell::new(0),
        });
        if let Some(document) = window.document() {
            let weak = Rc::downgrade(&native);
            let observed = document.clone();
            *native.visibility.borrow_mut() = Some(EventListener::new(
                &document,
                "visibilitychange",
                move |_| {
                    if Reflect::get(&observed, &"visibilityState".into())
                        .ok()
                        .and_then(|value| value.as_string())
                        .is_some_and(|value| value == "visible")
                        && let Some(native) = weak.upgrade()
                    {
                        native.subscribe();
                    }
                },
            ));
        }
        native.subscribe();
        Some(native)
    }

    /// Shows a command failure without changing the app's phase.
    fn report(&self, result: Result<(), Failure>) {
        if let Err(error) = result {
            self.state.update(|state| state.error = error.to_string());
        }
    }

    /// Invokes the bridge before waiting for its acknowledgement.
    fn invoke(
        &self,
        command: &str,
        payload: &JsValue,
        options: &JsValue,
    ) -> Result<Promise, Failure> {
        method(&self.internals, "invoke")?
            .call3(&self.internals, &command.into(), payload, options)
            .map_err(reason)?
            .dyn_into::<Promise>()
            .map_err(reason)
    }

    /// Reports the bounded result of an issued command.
    fn pending(self: &Rc<Self>, result: Result<Promise, Failure>) {
        let native = Rc::clone(self);
        spawn_local(async move {
            let result = match result {
                Ok(promise) => acknowledgement(promise).await,
                Err(error) => Err(error),
            };
            native.report(result);
        });
    }

    /// Replaces the channel and orders its messages by their channel index.
    fn subscribe(self: &Rc<Self>) {
        self.channel.borrow_mut().take();
        let weak = Rc::downgrade(self);
        let mut next = 0_u32;
        let mut buffered = BTreeMap::new();
        let mut ended = false;
        let callback = Closure::new(move |value: JsValue| {
            let Some(native) = weak.upgrade() else { return };
            if ended {
                return;
            }
            let result = (|| {
                let index = Reflect::get(&value, &"index".into()).map_err(reason)?;
                let index = serde_wasm_bindgen::from_value::<u32>(index)
                    .map_err(|error| Failure::Input(error.to_string()))?;
                if index < next {
                    return Ok(());
                }
                let end = Reflect::get(&value, &"end".into())
                    .map_err(reason)?
                    .is_truthy();
                let event = if end {
                    None
                } else {
                    let message = Reflect::get(&value, &"message".into()).map_err(reason)?;
                    Some(
                        serde_wasm_bindgen::from_value::<Event>(message)
                            .map_err(|error| Failure::Input(error.to_string()))?,
                    )
                };
                buffered.insert(index, event);
                while let Some(event) = buffered.remove(&next) {
                    next += 1;
                    if let Some(event) = event {
                        native.apply(event);
                    } else {
                        ended = true;
                        buffered.clear();
                        break;
                    }
                }
                Ok(())
            })();
            native.report(result);
        });
        let result = (|| {
            let unregister = method(&self.internals, "unregisterCallback")?;
            let identifier = method(&self.internals, "transformCallback")?
                .call1(&self.internals, callback.as_ref())
                .map_err(reason)?;
            let number = serde_wasm_bindgen::from_value::<u32>(identifier.clone())
                .map_err(|error| Failure::Input(error.to_string()))?;
            *self.channel.borrow_mut() = Some(Channel {
                internals: self.internals.clone(),
                unregister,
                identifier,
                _callback: callback,
            });
            let payload = object(&[("channel", format!("__CHANNEL__:{number}").into())])?;
            self.invoke("subscribe", &payload, &JsValue::UNDEFINED)
        })();
        self.pending(result);
    }

    /// Applies app state without predicting native transitions.
    fn apply(&self, event: Event) {
        if let Event::Backend(backend) = event {
            client::remember(backend);
            return;
        }
        self.state.update(|state| match event {
            Event::Snapshot(snapshot) => {
                *state = Session {
                    phase: snapshot.phase.as_str(),
                    status: snapshot.status,
                    error: snapshot.error,
                    names: snapshot.names,
                    messages: Vec::new(),
                    next_key: state.next_key,
                    seconds: snapshot.seconds,
                    progress: snapshot.progress,
                };
                state.append(Update {
                    turns: snapshot.turns,
                    words: snapshot.words,
                    ..Update::default()
                });
                state.provisional(snapshot.provisional, ..);
            }
            Event::Phase {
                phase,
                status,
                error,
            } => {
                state.phase = phase.as_str();
                state.status = status;
                state.error = error;
            }
            Event::Timeline { turns, words } => state.append(Update {
                turns,
                words,
                ..Update::default()
            }),
            Event::Provisional(words) => state.provisional(words, ..),
            Event::Names(names) => state.names = names,
            Event::Seconds(seconds) => state.seconds = seconds,
            Event::Progress(progress) => state.progress = progress,
            Event::Backend(_) => {}
        });
    }

    /// Stops recording.
    pub fn stop(self: &Rc<Self>) {
        self.generation.set(self.generation.get() + 1);
        self.pending(self.invoke("stop", &Object::new(), &JsValue::UNDEFINED));
    }

    /// Resubscribes and removes the app's private session data.
    pub fn clear(self: &Rc<Self>) {
        self.generation.set(self.generation.get() + 1);
        self.subscribe();
        self.pending(self.invoke("reset", &Object::new(), &JsValue::UNDEFINED));
    }

    /// Forgets the voice named `name`. The app reports the remaining names.
    pub fn forget(self: &Rc<Self>, name: &str) {
        self.pending(
            object(&[("name", name.into())])
                .and_then(|payload| self.invoke("forget_voice", &payload, &JsValue::UNDEFINED)),
        );
    }

    /// Starts listening without `name`, or records that voice with one.
    pub fn start(self: &Rc<Self>, name: &str) {
        if !self.state.with_untracked(|state| state.phase == "idle") {
            return;
        }
        let native = Rc::clone(self);
        let name = name.trim().to_owned();
        let generation = self.generation.get();
        spawn_local(async move {
            let result = native.starting(&name).await;
            if generation != native.generation.get() {
                return;
            }
            if let Err(error) = result {
                native.state.update(|state| state.error = error.to_string());
            }
        });
    }

    async fn starting(&self, name: &str) -> Result<(), Failure> {
        let promise = if name.is_empty() {
            let backend = serde_wasm_bindgen::to_value(&client::remembered())
                .map_err(|error| Failure::Input(error.to_string()))?;
            let backend = if backend.is_undefined() {
                JsValue::NULL
            } else {
                backend
            };
            self.invoke(
                "listen",
                &object(&[("backend", backend)])?,
                &JsValue::UNDEFINED,
            )?
        } else {
            self.invoke(
                "record_voice",
                &object(&[("name", name.into())])?,
                &JsValue::UNDEFINED,
            )?
        };
        acknowledgement(promise).await
    }
}
