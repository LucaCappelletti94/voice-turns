use std::path::Path;
use voice_turns_parakeet::Recognizer;

fn main() -> anyhow::Result<()> {
    let mut model = Recognizer::load(Path::new("models/parakeet"))?;
    voice_turns_meetings::english::compare("parakeet-tdt-v2-int8", |audio| model.recognize(audio))
}
