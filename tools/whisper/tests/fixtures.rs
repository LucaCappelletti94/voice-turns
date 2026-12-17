use std::{path::Path, time::Instant};
use voice_turns::Speaker;
use voice_turns_whisper::Recognizer;

#[test]
#[ignore = "requires models/whisper and LibriSpeech fixtures"]
fn recognizes_independent_readings_with_word_times() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let started = Instant::now();
    let mut recognizer = Recognizer::load(&root.join("models/whisper"))?;
    eprintln!("load {:?}", started.elapsed());
    for identifier in ["2277-149896-0002", "2035-147960-0001"] {
        let mut reader = hound::WavReader::open(root.join(format!("fixtures/{identifier}.wav")))?;
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().channels, 1);
        let audio = reader
            .samples::<i16>()
            .take(80_000)
            .map(|sample| sample.map(|sample| f32::from(sample) / 32768.0))
            .collect::<Result<Vec<_>, _>>()?;
        let started = Instant::now();
        let words = recognizer.recognize(&audio)?;
        eprintln!("{identifier} {:?} {words:?}", started.elapsed());
        let text = words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let expected = match identifier {
            "2277-149896-0002" => {
                "walked the floor, mentally arranging the chief points of his situation."
            }
            _ => "This change came about from an adventure we had together.",
        };
        assert!(text.contains(expected), "{text}");
        let expected_end = if identifier == "2277-149896-0002" {
            70_400
        } else {
            54_560
        };
        assert!(words.last().unwrap().end.abs_diff(expected_end) < 8_000);
        for word in &words {
            assert!(word.start < word.end);
            assert!(word.end <= u64::try_from(audio.len())?);
            assert_eq!(word.speaker, Speaker::Unknown);
            assert!(!word.text.contains(char::is_whitespace));
            assert!(!word.text.contains("[_"));
        }
        assert!(words.windows(2).all(|pair| pair[0].start <= pair[1].start));
        assert!(words.last().unwrap().end > 32_000);
    }
    Ok(())
}
