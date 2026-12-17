use std::{cell::RefCell, future::Future, rc::Rc};

use futures_channel::oneshot;
use futures_util::future::{Either, select};
use gloo_timers::future::TimeoutFuture;
use js_sys::Promise;
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioContext, AudioProcessingEvent, Event, MediaDevices, MediaStream,
    MediaStreamAudioSourceNode, MediaStreamConstraints, MediaStreamTrack, MediaStreamTrackState,
    MediaTrackConstraints, ScriptProcessorNode,
};

pub use voice_turns_capture::Capture;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("{0}")]
    Browser(String),
    #[error("{0}")]
    Timeout(&'static str),
    #[error("For microphone access, open the demo over HTTPS or on localhost.")]
    Unsupported,
    #[error("This browser cannot provide 16 kHz audio.")]
    SampleRate,
    #[error("Microphone capture was canceled.")]
    Canceled,
    #[error("The microphone disconnected before capture started.")]
    Disconnected,
}

impl From<voice_turns_capture::RateError> for AudioError {
    fn from(_: voice_turns_capture::RateError) -> Self {
        Self::SampleRate
    }
}

impl From<JsValue> for AudioError {
    fn from(value: JsValue) -> Self {
        let message = value
            .as_string()
            .or_else(|| {
                value
                    .dyn_ref::<js_sys::Error>()
                    .map(|error| error.message().into())
            })
            .unwrap_or_else(|| format!("{value:?}"));
        Self::Browser(message)
    }
}

async fn bounded<Output>(
    future: impl Future<Output = Result<Output, AudioError>>,
    milliseconds: u32,
    message: &'static str,
) -> Result<Output, AudioError> {
    let timer = TimeoutFuture::new(milliseconds);
    futures_util::pin_mut!(future, timer);
    match select(future, timer).await {
        Either::Left((result, _)) => result,
        Either::Right(_) => Err(AudioError::Timeout(message)),
    }
}

async fn promise(
    promise: Promise,
    milliseconds: u32,
    message: &'static str,
) -> Result<JsValue, AudioError> {
    bounded(
        async { JsFuture::from(promise).await.map_err(AudioError::from) },
        milliseconds,
        message,
    )
    .await
}

struct Context(AudioContext);

impl Context {
    /// Resumes the context, which Safari allows inside a click or while the page captures the microphone.
    async fn running(&self) -> Result<(), AudioError> {
        match promise(self.0.resume()?, 10_000, "The audio device did not start.").await {
            Err(AudioError::Timeout(message)) => {
                // Safari reports states, such as interrupted, that web-sys cannot represent.
                let state = js_sys::Reflect::get(&self.0, &"state".into())?
                    .as_string()
                    .unwrap_or_default();
                Err(AudioError::Browser(format!(
                    "{message} Its state is {state}."
                )))
            }
            result => result.map(drop),
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Ok(closing) = self.0.close() {
            drop(JsFuture::from(closing));
        }
    }
}

struct Stream {
    media: MediaStream,
    tracks: Vec<MediaStreamTrack>,
}

impl Stream {
    fn new(media: MediaStream) -> Self {
        let tracks = media
            .get_tracks()
            .iter()
            .map(|track| track.unchecked_into::<MediaStreamTrack>())
            .collect();
        Self { media, tracks }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        for track in &self.tracks {
            track.set_onended(None);
            track.stop();
        }
    }
}

pub struct Device {
    context: Context,
    media: MediaDevices,
}

impl Device {
    /// Creates the audio context and asks it to resume while the click that calls this is still running.
    pub fn prepare() -> Result<Self, AudioError> {
        let window = web_sys::window().ok_or(AudioError::Unsupported)?;
        let media = window.navigator().media_devices()?;
        if media.is_undefined() {
            return Err(AudioError::Unsupported);
        }
        let context = Context(AudioContext::new()?);
        drop(context.0.resume()?);
        Ok(Self { context, media })
    }

    pub fn rate(&self) -> usize {
        self.context.0.sample_rate() as usize
    }
}

fn request_microphone(
    media: &MediaDevices,
) -> Result<oneshot::Receiver<Result<Stream, AudioError>>, AudioError> {
    let audio = MediaTrackConstraints::new();
    audio.set_channel_count_i32(1);
    audio.set_echo_cancellation_bool(false);
    audio.set_noise_suppression_bool(false);
    audio.set_auto_gain_control_bool(false);
    let constraints = MediaStreamConstraints::new();
    constraints.set_audio_media_track_constraints(&audio);
    let permission = media.get_user_media_with_constraints(&constraints)?;
    let (sender, receiver) = oneshot::channel();
    let settled = Closure::once(move |value: JsValue| {
        let result = value
            .dyn_into::<MediaStream>()
            .map(Stream::new)
            .map_err(AudioError::from);
        // A canceled receiver drops the returned stream and stops its tracks.
        let _ = sender.send(result);
    });
    let _ = permission.then2(&settled, &settled);
    // JavaScript owns this callback until permission settles, including after cancellation.
    settled.forget();
    Ok(receiver)
}

pub struct Microphone {
    context: Context,
    stream: Stream,
    source: MediaStreamAudioSourceNode,
    processor: ScriptProcessorNode,
    process: Closure<dyn FnMut(AudioProcessingEvent)>,
    ended: Closure<dyn FnMut(Event)>,
}

impl Microphone {
    pub async fn open(
        Device { context, media }: Device,
        mut on_samples: impl FnMut(Vec<f32>) + 'static,
        on_ended: impl FnMut() + 'static,
    ) -> Result<Self, AudioError> {
        let permission = request_microphone(&media)?;
        let stream = bounded(
            async { permission.await.map_err(|_| AudioError::Canceled)? },
            30_000,
            "Microphone permission timed out.",
        )
        .await?;
        context.running().await?;
        let source = context.0.create_media_stream_source(&stream.media)?;
        let processor = context.0
            .create_script_processor_with_buffer_size_and_number_of_input_channels_and_number_of_output_channels(
                voice_turns_capture::BLOCK as u32, 1, 1,
            )?;
        let on_ended = Rc::new(RefCell::new(Some(on_ended)));
        let process_ended = Rc::clone(&on_ended);
        let process = Closure::new(move |event: AudioProcessingEvent| {
            if process_ended.borrow().is_none() {
                return;
            }
            match event
                .input_buffer()
                .and_then(|buffer| buffer.get_channel_data(0))
            {
                Ok(samples) => on_samples(samples),
                Err(_) => {
                    let callback = process_ended.borrow_mut().take();
                    if let Some(mut callback) = callback {
                        callback();
                    }
                }
            }
        });
        let ended = Closure::new(move |_: Event| {
            let callback = on_ended.borrow_mut().take();
            if let Some(mut callback) = callback {
                callback();
            }
        });
        let microphone = Self {
            context,
            stream,
            source,
            processor,
            process,
            ended,
        };
        microphone
            .processor
            .set_onaudioprocess(Some(microphone.process.as_ref().unchecked_ref()));
        for track in &microphone.stream.tracks {
            track.set_onended(Some(microphone.ended.as_ref().unchecked_ref()));
            if track.ready_state() == MediaStreamTrackState::Ended {
                return Err(AudioError::Disconnected);
            }
        }
        microphone
            .source
            .connect_with_audio_node(&microphone.processor)?;
        microphone
            .processor
            .connect_with_audio_node(&microphone.context.0.destination())?;
        Ok(microphone)
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        self.processor.set_onaudioprocess(None);
        for track in &self.stream.tracks {
            track.set_onended(None);
        }
        let _ = self.source.disconnect();
        let _ = self.processor.disconnect();
    }
}
