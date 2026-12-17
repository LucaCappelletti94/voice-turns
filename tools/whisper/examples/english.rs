use std::path::Path;
use voice_turns_whisper::Recognizer;

fn main() -> anyhow::Result<()> {
    for variant in ["large-v3-turbo", "large-v3", "small.en"] {
        let file = Path::new("models/whisper").join(format!("ggml-{variant}.bin"));
        let mut model = Recognizer::load_file(&file)?;
        voice_turns_meetings::english::compare(&format!("whisper-{variant}"), |audio| {
            model.recognize(audio)
        })?;
    }
    Ok(())
}
