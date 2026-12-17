fn main() {
    tauri_build::build();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        tauri_utils::build::update_android_manifest(
            "voice-turns-microphone",
            "manifest",
            include_str!("android-permissions.xml").to_owned(),
        )
        .expect("Cannot configure Android microphone permissions");
        tauri_utils::build::update_android_manifest(
            "voice-turns-microphone-service",
            "application",
            r#"<service android:name="org.voiceturns.demo.MicrophoneService" android:foregroundServiceType="microphone" android:exported="false" />"#.to_owned(),
        )
        .expect("Cannot configure Android microphone service");
    }
}
