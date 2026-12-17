use std::path::Path;
use std::time::Instant;

use voice_turns::{Speaker, Word};
use voice_turns_parakeet::Recognizer;

fn audio(root: &Path, identifier: &str) -> Vec<f32> {
    let mut reader =
        hound::WavReader::open(root.join(format!("fixtures/{identifier}.wav"))).unwrap();
    assert_eq!(reader.spec().sample_rate, 16_000);
    assert_eq!(reader.spec().channels, 1);
    reader
        .samples::<i16>()
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect()
}

fn check(words: &[Word], samples: usize, expected: &[&str]) {
    let text: Vec<_> = words
        .iter()
        .map(|word| {
            word.text
                .trim_matches(|character: char| !character.is_alphabetic())
                .to_lowercase()
        })
        .collect();
    for expected in expected {
        assert!(text.iter().any(|word| word == expected), "{text:?}");
    }
    for word in words {
        assert!(word.start < word.end, "{word:?}");
        assert!(word.end <= u64::try_from(samples).unwrap(), "{word:?}");
        assert!(word.text.chars().any(char::is_alphanumeric), "{word:?}");
        assert_eq!(word.speaker, Speaker::Unknown);
        assert!(!word.text.contains('▁'));
        assert!(!word.text.contains('<'));
        assert_eq!(word.text.split_whitespace().count(), 1);
    }
    assert!(words.windows(2).all(|pair| pair[0].start <= pair[1].start));
    assert!(words.first().unwrap().start < 16_000);
    assert!(words.last().unwrap().end > u64::try_from(samples / 2).unwrap());
}

#[test]
#[ignore = "requires scripts/parakeet.sh, ORT_DYLIB_PATH and LibriSpeech fixtures"]
fn recognizes_independent_windows_with_word_times() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let started = Instant::now();
    let mut recognizer = Recognizer::load(&root.join("models/parakeet")).unwrap();
    eprintln!("load {:?}", started.elapsed());
    let first = audio(&root, "2277-149896-0002");
    let second = audio(&root, "2035-147960-0001");
    let started = Instant::now();
    let words = recognizer.recognize(&first).unwrap();
    eprintln!("first {:?} {words:?}", started.elapsed());
    check(&words, first.len(), &["floor"]);
    let started = Instant::now();
    let other = recognizer.recognize(&second).unwrap();
    eprintln!("second {:?} {other:?}", started.elapsed());
    check(&other, second.len(), &["adventure", "together"]);
    assert_eq!(words, recognizer.recognize(&first).unwrap());
    let started = Instant::now();
    let chunk = recognizer.recognize(&first[..73_123]).unwrap();
    eprintln!("truncated window {:?} {chunk:?}", started.elapsed());
    check(&chunk, 73_123, &["floor"]);
}
