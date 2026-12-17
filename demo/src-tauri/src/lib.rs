mod microphone;
mod platform;
mod session;
mod workers;

use session::{Command, Session, Sink};
use std::time::Duration;
use tauri::ipc::Channel;
use tauri::webview::{NewWindowResponse, PermissionResponse};
use tauri::{AppHandle, Manager, Runtime, State, Url, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;
use voice_turns_protocol::{Backend, Event, Failure};

/// How long a command waits for the session to accept it.
const COMMAND_BOUND: Duration = Duration::from_secs(10);

/// The app around the session, reading models from the bundled page assets.
struct App<R: Runtime>(AppHandle<R>);

impl<R: Runtime> session::Host for App<R> {
    type Microphone = microphone::Microphone;

    fn model(&self, name: &str) -> Result<Vec<u8>, Failure> {
        self.0
            .asset_resolver()
            .get(format!("models/{name}"))
            .map(|asset| asset.bytes)
            .ok_or_else(|| Failure::Engine(format!("The app is missing models/{name}")))
    }

    fn request_microphone(&self) -> Result<(), String> {
        platform::request_microphone(&self.0)
    }

    fn open_microphone(&self, sink: Sink) -> Result<(Self::Microphone, usize), String> {
        microphone::open(sink)
    }

    fn recording(&self, active: bool) {
        platform::recording(&self.0, active);
    }
}

/// Sends a command from a blocking thread, keeping the async runtime free.
async fn send(session: State<'_, Session>, command: Command) -> Result<(), String> {
    let session = Session::clone(&session);
    tauri::async_runtime::spawn_blocking(move || session.send(command, COMMAND_BOUND))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn subscribe(session: State<'_, Session>, channel: Channel<Event>) -> Result<(), String> {
    send(
        session,
        Command::Subscribe(Box::new(move |event| {
            let _ = channel.send(event);
        })),
    )
    .await
}

#[tauri::command]
async fn listen(session: State<'_, Session>, backend: Option<Backend>) -> Result<(), String> {
    send(
        session,
        Command::Listen {
            remembered: backend,
        },
    )
    .await
}

#[tauri::command]
async fn record_voice(session: State<'_, Session>, name: String) -> Result<(), String> {
    send(session, Command::RecordVoice { name }).await
}

#[tauri::command]
async fn forget_voice(session: State<'_, Session>, name: String) -> Result<(), String> {
    send(session, Command::ForgetVoice { name }).await
}

#[tauri::command]
async fn stop(session: State<'_, Session>) -> Result<(), String> {
    send(session, Command::Stop).await
}

#[tauri::command]
async fn reset(session: State<'_, Session>) -> Result<(), String> {
    send(session, Command::Reset).await
}

fn local_navigation(address: &Url) -> bool {
    address.username().is_empty()
        && address.password().is_none()
        && address.port().is_none()
        && matches!(
            (address.scheme(), address.host_str()),
            ("tauri", Some("localhost")) | ("https", Some("tauri.localhost"))
        )
}

/// Whether an address is a public `https` page for the system browser.
fn outside(address: &Url) -> bool {
    address.scheme() == "https"
        && address.username().is_empty()
        && address.password().is_none()
        && !local_navigation(address)
}

/// Hands a public page to the system browser from another thread, because the mobile opener waits for the main thread that runs navigation handlers.
fn open_outside<R: Runtime>(app: &AppHandle<R>, address: &Url) {
    if outside(address) {
        let (app, address) = (app.clone(), address.to_string());
        std::thread::spawn(move || {
            let _ = app.opener().open_url(address, None::<&str>);
        });
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(platform::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            subscribe,
            listen,
            record_voice,
            forget_voice,
            stop,
            reset
        ])
        .setup(|app| {
            app.manage(Session::start(App(app.handle().clone())));
            let (navigating, opening) = (app.handle().clone(), app.handle().clone());
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Voice Turns")
                .inner_size(480.0, 800.0)
                .use_https_scheme(true)
                .on_navigation(move |address| {
                    let local = local_navigation(address);
                    if !local {
                        open_outside(&navigating, address);
                    }
                    local
                })
                .on_new_window(move |address, _| {
                    open_outside(&opening, &address);
                    NewWindowResponse::Deny
                })
                .on_permission_request(|_, _| PermissionResponse::Deny)
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Cannot run Voice Turns");
}

#[cfg(test)]
mod tests {
    use super::{local_navigation, outside};

    #[test]
    fn accepts_bundled_mobile_origins() {
        for address in [
            "tauri://localhost/index.html",
            "https://tauri.localhost/index.html",
        ] {
            assert!(local_navigation(&address.parse().unwrap()), "{address}");
        }
    }

    #[test]
    fn denies_external_and_disguised_origins() {
        for address in [
            "https://example.com/",
            "http://tauri.localhost/",
            "https://tauri.localhost.example.com/",
            "https://tauri.localhost@evil.example/",
            "https://user@tauri.localhost/",
            "https://tauri.localhost:8000/",
            "file:///etc/passwd",
            "data:text/html,test",
            "tauri://other/index.html",
        ] {
            assert!(!local_navigation(&address.parse().unwrap()), "{address}");
        }
    }

    #[test]
    fn opens_public_https_pages_outside() {
        for address in [
            "https://github.com/LucaCappelletti94/voice-turns",
            "https://github.com/sponsors/LucaCappelletti94",
            "https://huggingface.co/pyannote/segmentation-3.0",
        ] {
            assert!(outside(&address.parse().unwrap()), "{address}");
        }
    }

    #[test]
    fn keeps_bundled_and_unsafe_addresses_inside() {
        for address in [
            "https://tauri.localhost/credits.html",
            "tauri://localhost/index.html",
            "http://example.com/",
            "https://user@example.com/",
            "https://tauri.localhost@evil.example/",
            "file:///etc/passwd",
            "data:text/html,test",
            "javascript:alert(1)",
            "mailto:someone@example.com",
            "intent://scan/#Intent;scheme=zxing;end",
        ] {
            assert!(!outside(&address.parse().unwrap()), "{address}");
        }
    }
}
