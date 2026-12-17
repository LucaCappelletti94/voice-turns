mod audio;
mod chat;
mod client;
mod input;
mod native;

use chat::Message;
use leptos::prelude::*;
use voice_turns_protocol::{Progress, Stage};
use wasm_bindgen::prelude::*;

const REPOSITORY: &str = "https://github.com/LucaCappelletti94/voice-turns";
const SPONSOR: &str = "https://github.com/sponsors/LucaCappelletti94";
/// Font Awesome Free icons, CC BY 4.0, as view box and path.
const QUESTION: (&str, &str) = (
    "0 0 512 512",
    "M256 0C114.6 0 0 114.6 0 256s114.6 256 256 256s256-114.6 256-256S397.4 0 256 0zM256 400c-18 0-32-14-32-32s13.1-32 32-32c17.1 0 32 14 32 32S273.1 400 256 400zM325.1 258L280 286V288c0 13-11 24-24 24S232 301 232 288V272c0-8 4-16 12-21l57-34C308 213 312 206 312 198C312 186 301.1 176 289.1 176h-51.1C225.1 176 216 186 216 198c0 13-11 24-24 24s-24-11-24-24C168 159 199 128 237.1 128h51.1C329 128 360 159 360 198C360 222 347 245 325.1 258z",
);
const GITHUB: (&str, &str) = (
    "0 0 496 512",
    "M165.9 397.4c0 2-2.3 3.6-5.2 3.6-3.3.3-5.6-1.3-5.6-3.6 0-2 2.3-3.6 5.2-3.6 3-.3 5.6 1.3 5.6 3.6zm-31.1-4.5c-.7 2 1.3 4.3 4.3 4.9 2.6 1 5.6 0 6.2-2s-1.3-4.3-4.3-5.2c-2.6-.7-5.5.3-6.2 2.3zm44.2-1.7c-2.9.7-4.9 2.6-4.6 4.9.3 2 2.9 3.3 5.9 2.6 2.9-.7 4.9-2.6 4.6-4.6-.3-1.9-3-3.2-5.9-2.9zM244.8 8C106.1 8 0 113.3 0 252c0 110.9 69.8 205.8 169.5 239.2 12.8 2.3 17.3-5.6 17.3-12.1 0-6.2-.3-40.4-.3-61.4 0 0-70 15-84.7-29.8 0 0-11.4-29.1-27.8-36.6 0 0-22.9-15.7 1.6-15.4 0 0 24.9 2 38.6 25.8 21.9 38.6 58.6 27.5 72.9 20.9 2.3-16 8.8-27.1 16-33.7-55.9-6.2-112.3-14.3-112.3-110.5 0-27.5 7.6-41.3 23.6-58.9-2.6-6.5-11.1-33.3 2.6-67.9 20.9-6.5 69 27 69 27 20-5.6 41.5-8.5 62.8-8.5s42.8 2.9 62.8 8.5c0 0 48.1-33.6 69-27 13.7 34.7 5.2 61.4 2.6 67.9 16 17.7 25.8 31.5 25.8 58.9 0 96.5-58.9 104.2-114.8 110.5 9.2 7.9 17 22.9 17 46.4 0 33.7-.3 75.4-.3 83.6 0 6.5 4.6 14.4 17.3 12.1C428.2 457.8 496 362.9 496 252 496 113.3 383.5 8 244.8 8zM97.2 352.9c-1.3 1-1 3.3.7 5.2 1.6 1.6 3.9 2.3 5.2 1 1.3-1 1-3.3-.7-5.2-1.6-1.6-3.9-2.3-5.2-1zm-10.8-8.1c-.7 1.3.3 2.9 2.3 3.9 1.6 1 3.6.7 4.3-.7.7-1.3-.3-2.9-2.3-3.9-2-.6-3.6-.3-4.3.7zm32.4 35.6c-1.6 1.3-1 4.3 1.3 6.2 2.3 2.3 5.2 2.6 6.5 1 1.3-1.3.7-4.3-1.3-6.2-2.2-2.3-5.2-2.6-6.5-1zm-11.4-14.7c-1.6 1-1.6 3.6 0 5.9 1.6 2.3 4.3 3.3 5.6 2.3 1.6-1.3 1.6-3.9 0-6.2-1.4-2.3-4-3.3-5.6-2z",
);
const HEART: (&str, &str) = (
    "0 0 512 512",
    "M0 190.9V185.1C0 115.2 50.52 55.58 119.4 44.1C164.1 36.51 211.4 51.37 244 84.02L256 96L267.1 84.02C300.6 51.37 347 36.51 392.6 44.1C461.5 55.58 512 115.2 512 185.1V190.9C512 232.4 494.8 272.1 464.4 300.4L283.7 469.1C276.2 476.1 266.3 480 256 480C245.7 480 235.8 476.1 228.3 469.1L47.59 300.4C17.23 272.1 .0003 232.4 .0003 190.9L0 190.9z",
);

struct Session {
    phase: &'static str,
    status: String,
    error: String,
    names: Vec<String>,
    messages: Vec<Message>,
    next_key: u64,
    seconds: f64,
    /// The stage of a running load.
    progress: Option<Progress>,
}

impl Default for Session {
    fn default() -> Self {
        Self {
            phase: "loading",
            status: "Loading local models…".into(),
            error: String::new(),
            names: Vec::new(),
            messages: Vec::new(),
            next_key: 0,
            seconds: 0.0,
            progress: None,
        }
    }
}

/// Names a load's stage with its measure, in megabytes for downloads.
fn loading(progress: Progress) -> String {
    let megabytes = |bytes: u64| format!("{:.1}", bytes as f64 / 1e6);
    match (progress.stage, progress.percent()) {
        (Stage::Download, Some(_)) => format!(
            "Downloading {} of {} MB",
            megabytes(progress.done),
            megabytes(progress.total)
        ),
        (Stage::Download, None) => format!("Downloading {} MB", megabytes(progress.done)),
        (Stage::Unpack, Some(percent)) => format!("Unpacking {percent}%"),
        (Stage::Unpack, None) => "Unpacking".into(),
        (Stage::Prepare, _) => "Preparing".into(),
    }
}

fn timestamp(seconds: f64) -> String {
    format!("{:.2}s", seconds.max(0.0))
}

fn interval(start: f64, end: f64) -> String {
    format!("{} – {}", timestamp(start), timestamp(end))
}

/// Formats a recorded duration as minutes and seconds.
fn clock(seconds: f64) -> String {
    let seconds = seconds.max(0.0) as u64;
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

fn icon((view_box, path): (&'static str, &'static str)) -> impl IntoView + use<> {
    view! { <svg class="icon" viewBox=view_box width="16" height="16" aria-hidden="true"><path d=path/></svg> }
}

fn tone(position: usize) -> &'static str {
    const COLORS: [&str; 6] = ["pine", "blue", "plum", "clay", "teal", "indigo"];
    COLORS[position % COLORS.len()]
}

fn avatar(name: &str) -> impl IntoView + use<> {
    let initial = name
        .chars()
        .take(1)
        .flat_map(char::to_uppercase)
        .collect::<String>();
    view! { <span class="avatar" aria-hidden="true">{initial}</span> }
}

fn bubble(message: &Message) -> impl IntoView + use<> {
    let speaker = message.speaker();
    let runs = message.runs();
    let span = interval(message.start(), message.end);
    let guessed = message.segments.iter().all(|segment| segment.provisional);
    let color = message.participant.map_or("uncertain", tone);
    let right = message
        .participant
        .is_some_and(|position| position % 2 == 1);
    let timing = message.segments.iter().map(|segment| {
        let label = match (&segment.text, segment.score) {
            (Some(word), _) => word.clone(),
            (_, Some(score)) => format!("Match score {score:.2}"),
            _ => segment.speaker.clone(),
        };
        view! { <li><span>{label}</span><span>{interval(segment.start, segment.end)}</span></li> }
    }).collect_view();
    view! {
        <li class=format!("message {color}") class:right=right>
            {message.participant.map(|_| avatar(speaker))}
            <div class="bubble">
                <strong class="sender" class:guessed=guessed>{speaker.to_owned()}</strong>
                {if !runs.is_empty() {
                    let runs = runs.into_iter().enumerate().map(|(index, (provisional, text))| view! {
                        {(index > 0).then_some(" ")}<span class:provisional=provisional>{text}</span>
                    }).collect_view();
                    view! { <p class="transcript">{runs}</p> }.into_any()
                } else if message.participant.is_some() {
                    view! { <p class="speech"><span class="wave" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>{timestamp(message.end - message.start())}" of speech"</p> }.into_any()
                } else {
                    ().into_any()
                }}
                <details class="timing">
                    <summary title="Show timings and voice matches">{span}</summary>
                    <ul>{timing}</ul>
                </details>
            </div>
        </li>
    }
}

#[component]
fn Conversation(session: RwSignal<Session>) -> impl IntoView {
    let revision = Memo::new(move |_| {
        session.with(|state| {
            (
                state.messages.len(),
                state.messages.last().map_or(0, |message| message.key),
            )
        })
    });
    view! {
        <Show when=move || revision.get().0 != 0 fallback=|| view! {
            <div class="empty-state">
                <div class="chat-mark" aria-hidden="true"><span></span><span><i></i><i></i><i></i></span></div>
                <h3>"Your conversation starts here"</h3>
                <p>"Add a voice to name its speaker, then start the microphone."</p>
            </div>
        }>
            <ol class="chat" aria-label="Messages, newest first" aria-live="polite" tabindex="0">
                <For each=move || {
                    let (count, _) = revision.get();
                    (0..count).rev().map(move |index| session.with_untracked(|state| (index, state.messages[index].key)))
                } key=|(_, key)| *key children=move |(index, _)| {
                    session.with_untracked(|state| bubble(&state.messages[index]))
                } />
            </ol>
        </Show>
    }
}

#[component]
fn App() -> impl IntoView {
    let session = RwSignal::new(Session::default());
    let name = RwSignal::new(String::new());
    let adding = RwSignal::new(false);
    let help = RwSignal::new(false);
    let controller = input::Controller::new(session);
    let phase = move || session.with(|value| value.phase);
    let idle = move || phase() == "idle";
    let busy = move || matches!(phase(), "starting" | "recording" | "stopping");
    let capturing = move || matches!(phase(), "recording" | "stopping");
    let valid_name = move || name.with(|value| !value.trim().is_empty());
    let participants = Memo::new(move |_| session.with(|value| value.names.len()));
    let voices = move || participants.get() > 0;
    let alone = move || !voices() && !busy();
    let finished = move || idle() && session.with(|value| !value.messages.is_empty());
    let new_tab = (!native::hosted()).then_some("_blank");
    Effect::new(move |previous: Option<usize>| {
        let count = participants.get();
        if previous.is_some_and(|previous| count > previous) {
            adding.set(false);
            name.set(String::new());
        }
        count
    });

    view! {
        <main class="app">
            <nav class="corner" aria-label="Help and project links">
                <button class="icon-link" title="Help" aria-label="Help" aria-controls="help"
                    aria-expanded=move || help.get().to_string()
                    on:click=move |_| help.update(|open| *open = !*open)>{icon(QUESTION)}</button>
                <a class="icon-link" href=REPOSITORY target=new_tab rel="noopener noreferrer"
                    title="voice-turns on GitHub. Opens in a new tab." aria-label="voice-turns on GitHub. Opens in a new tab.">{icon(GITHUB)}</a>
                <a class="icon-link heart" class:pulse=finished href=SPONSOR target=new_tab rel="noopener noreferrer"
                    title="Support this project. Opens in a new tab." aria-label="Support this project. Opens in a new tab.">{icon(HEART)}</a>
            </nav>
            <Show when=move || help.get()>
                <section id="help" class="help" aria-label="Help">
                    <p>"Add each person's voice alone, then start the microphone. Messages show the newest first."</p>
                    <p>"Unknown means no voice matched. Ambiguous means the match is uncertain. Overlap means simultaneous voices. Grey words are a first guess that changes once the sentence ends."</p>
                    <p>"Open a message timestamp for word timings and voice matches. Words and speakers are estimates. Microphone sessions are limited to 10 minutes."</p>
                    <p>"Audio and voice profiles stay on this device. "<a href="./credits.html">"Models & credits"</a></p>
                    <button class="clear-button" on:click=move |_| {
                        adding.set(false);
                        name.set(String::new());
                        controller.clear();
                    }>"Clear private data & reset"</button>
                </section>
            </Show>
            <section class="conversation" aria-label="Conversation">
                <Conversation session />
            </section>
            <Show when=voices>
                <ul class="voices" aria-label="Voices">
                    <For each=move || session.with(|value| value.names.iter().cloned().enumerate().collect::<Vec<_>>())
                        key=|(index, name)| (*index, name.clone())
                        children=move |(index, name)| {
                            let label = format!("Remove {name}");
                            view! {
                                <li class=format!("pill {}", tone(index))>
                                    <span>{name.clone()}</span>
                                    <button class="pill-remove" title=label.clone() aria-label=label disabled=move || !idle()
                                        on:click=move |_| controller.forget(&name)>
                                        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7 7 17"/></svg>
                                    </button>
                                </li>
                            }
                        } />
                </ul>
            </Show>
            <Show when=move || adding.get()>
                <form class="voice-form" on:submit=move |event| {
                    event.prevent_default();
                    if idle() && valid_name() {
                        controller.start(name.get_untracked().trim());
                    }
                }>
                    <label for="speaker-name">"Name"</label>
                    <input id="speaker-name" type="text" placeholder="e.g. Alex" maxlength="60" autocomplete="off" autofocus
                        disabled=move || !idle()
                        prop:value=move || name.get()
                        on:input=move |event| name.set(event_target_value(&event)) />
                    <p class="read-aloud">"Then read this aloud for 2–10 seconds: "<q>"This morning I walked to the market for fresh bread and a jar of honey, then took the long way home along the river."</q></p>
                    <div class="form-buttons">
                        <button type="button" class="secondary" disabled=move || !idle()
                            on:click=move |_| { adding.set(false); name.set(String::new()); }>"Cancel"</button>
                        <button type="submit" class="primary" disabled=move || !idle() || !valid_name()>"Record voice"</button>
                    </div>
                </form>
            </Show>
            <div class="dock">
                <button class="round" class:large=alone class:primary=alone class:secondary=move || !alone()
                    title="Add voice" aria-label="Add voice" disabled=move || !idle()
                    aria-expanded=move || adding.get().to_string()
                    on:click=move |_| adding.update(|open| *open = !*open)>
                    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="4"/><path d="M2 21v-1a6 6 0 0 1 6-6h2a6 6 0 0 1 6 6v1M19 8v6M16 11h6"/></svg>
                </button>
                <Show when=busy fallback=move || view! {
                    <Show when=voices>
                        <button class="round large primary" title="Start microphone" aria-label="Start microphone" disabled=move || !idle()
                            on:click=move |_| { adding.set(false); controller.start(""); }>
                            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v2a7 7 0 0 0 14 0v-2M12 19v3"/></svg>
                        </button>
                    </Show>
                }>
                    <button class="round large stop" title="Stop microphone" aria-label="Stop microphone"
                        disabled=move || phase() == "stopping" on:click=move |_| controller.stop()>
                        <span class="stop-mark" aria-hidden="true"></span>
                    </button>
                </Show>
            </div>
            <div class="status" class:active=busy>
                <p class="status-line">
                    <span role="status" aria-live="polite">{move || session.with(|value| value.status.clone())}</span>
                    <Show when=capturing>
                        <span class="clock" title="Recorded duration">{move || session.with(|value| clock(value.seconds))}</span>
                    </Show>
                </p>
                <Show when=move || session.with(|value| value.progress.is_some())>
                    <label class="loading">
                        <span>{move || session.with(|value| value.progress.map(loading))}</span>
                        <progress max="1" value=move || session.with(|value| {
                            value.progress.and_then(|progress| progress.percent().map(|percent| percent as f64 / 100.0))
                        })></progress>
                    </label>
                </Show>
                <Show when=move || session.with(|value| !value.error.is_empty())>
                    <p class="error" role="alert">{move || session.with(|value| value.error.clone())}</p>
                </Show>
            </div>
        </main>
    }
}

#[wasm_bindgen(start)]
pub fn start() {
    mount_to_body(App);
}
