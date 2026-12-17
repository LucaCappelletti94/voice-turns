use tauri::Runtime;

#[cfg(target_os = "android")]
use tauri::Manager;

#[cfg(target_os = "android")]
struct Microphone<R: Runtime>(tauri::plugin::PluginHandle<R>);

/// Registers native microphone support.
pub fn init<R: Runtime>() -> tauri::plugin::TauriPlugin<R> {
    tauri::plugin::Builder::new("microphone")
        .setup(|_app, _api| {
            #[cfg(target_os = "android")]
            _app.manage(Microphone(_api.register_android_plugin(
                "org.voiceturns.demo",
                "MicrophonePlugin",
            )?));
            Ok(())
        })
        .build()
}

/// Waits up to 120 seconds for microphone permission on a recording thread.
pub fn request_microphone<R: Runtime>(_app: &tauri::AppHandle<R>) -> Result<(), String> {
    #[cfg(target_os = "android")]
    {
        if !android_command(_app, "requestMicrophone", 120)? {
            return Err("Microphone permission was denied".into());
        }
    }
    #[cfg(target_os = "ios")]
    {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        _app.run_on_main_thread(move || {
            let callback = block2::RcBlock::new(move |granted: objc2::runtime::Bool| {
                let _ = sender.send(granted.as_bool());
            });
            #[expect(deprecated, reason = "Supports iOS versions before AVAudioApplication")]
            // SAFETY: The system session copies the callback and its captured sender is thread-safe.
            unsafe {
                objc2_avf_audio::AVAudioSession::sharedInstance()
                    .requestRecordPermission(&callback);
            }
        })
        .map_err(|_| "Cannot request microphone permission".to_owned())?;
        match receiver.recv_timeout(std::time::Duration::from_secs(120)) {
            Ok(true) => {}
            Ok(false) => return Err("Microphone permission was denied".into()),
            Err(_) => return Err("Microphone permission request timed out".into()),
        }
        // SAFETY: The recording thread configures the shared session before opening audio input.
        unsafe {
            use objc2_avf_audio::{
                AVAudioSession, AVAudioSessionCategoryOptions, AVAudioSessionCategoryPlayAndRecord,
            };
            let session = AVAudioSession::sharedInstance();
            session
                .setCategory_withOptions_error(
                    AVAudioSessionCategoryPlayAndRecord
                        .ok_or_else(|| "Microphone audio is unavailable".to_owned())?,
                    AVAudioSessionCategoryOptions::DefaultToSpeaker
                        | AVAudioSessionCategoryOptions::AllowBluetoothHFP,
                )
                .map_err(|_| "Cannot configure microphone audio".to_owned())?;
            session
                .setActive_error(true)
                .map_err(|_| "Cannot activate microphone audio".to_owned())?;
        }
    }
    Ok(())
}

/// Keeps mobile recording active until the input stream closes.
pub fn recording<R: Runtime>(_app: &tauri::AppHandle<R>, _active: bool) {
    #[cfg(target_os = "android")]
    {
        let command = if _active {
            "startRecording"
        } else {
            "stopRecording"
        };
        if let Err(error) = android_command(_app, command, 10) {
            eprintln!("{error}");
        }
    }
    #[cfg(target_os = "ios")]
    if !_active {
        // SAFETY: The caller has closed the input stream before deactivating the session.
        if let Err(error) =
            unsafe { objc2_avf_audio::AVAudioSession::sharedInstance().setActive_error(false) }
        {
            eprintln!("Cannot deactivate microphone audio ({error})");
        }
    }
}

/// Dispatches a correlated mobile invocation with a bounded wait.
#[cfg(target_os = "android")]
fn android_command<R: Runtime>(
    app: &tauri::AppHandle<R>,
    command: &'static str,
    seconds: u64,
) -> Result<bool, String> {
    let app = app.clone();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let pending = tauri::async_runtime::spawn(async move {
        let microphone = app.state::<Microphone<R>>();
        let result = microphone
            .0
            .run_mobile_plugin_async::<bool>(command, ())
            .await;
        let _ = sender.send(result.map_err(|error| error.to_string()));
    });
    let result = receiver
        .recv_timeout(std::time::Duration::from_secs(seconds))
        .map_err(|_| "Microphone request timed out".to_owned());
    pending.abort();
    result?
}
