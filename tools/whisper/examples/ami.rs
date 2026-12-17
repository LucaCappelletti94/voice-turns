use std::path::Path;
use voice_turns_whisper::Recognizer;

fn main() -> anyhow::Result<()> {
    let mut model = Recognizer::load(Path::new("models/whisper"))?;
    voice_turns_meetings::recognition::compare("whisper", |audio| model.recognize(audio))
}
