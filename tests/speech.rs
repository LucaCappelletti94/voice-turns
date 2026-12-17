use std::sync::{Arc, LazyLock};
use voice_turns::{Encoder, Engine, Finalized, Phonon, Segment, Speaker, Transcript, Turn};

fn audio(identifier: &str) -> Vec<f32> {
    hound::WavReader::open(format!("fixtures/{identifier}.wav"))
        .unwrap()
        .samples::<i16>()
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect()
}

fn engine() -> Engine {
    Engine::calibrated(
        std::fs::read("models/speaker.onnx").unwrap(),
        std::fs::read("models/segmentation.onnx").unwrap(),
    )
    .unwrap()
}

#[test]
#[ignore = "requires local models"]
fn rejects_swapped_networks_before_recording() {
    let speaker = std::fs::read("models/speaker.onnx").unwrap();
    let segmentation = std::fs::read("models/segmentation.onnx").unwrap();
    assert!(matches!(
        Engine::new(segmentation, speaker),
        Err(voice_turns::Error::Model(_))
    ));
    assert!(matches!(
        Phonon::load(&std::fs::read("models/speaker.onnx").unwrap()),
        Err(voice_turns::Error::Model(_))
    ));
}

fn known() -> Engine {
    let mut engine = engine();
    engine.enroll("Alice", &audio("2277-149896-0000")).unwrap();
    engine.enroll("Bob", &audio("2035-147960-0000")).unwrap();
    engine
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn recognizes_held_out_readings_and_rejects_a_stranger() {
    let engine = known();
    for (identifier, expected) in [
        ("2277-149896-0002", Speaker::Known("Alice".into())),
        ("2035-147960-0001", Speaker::Known("Bob".into())),
        ("2086-149214-0001", Speaker::Unknown),
    ] {
        let samples = audio(identifier);
        let result = engine.analyze(&samples).unwrap();
        eprintln!("{identifier} {:?}", result.turns);
        let longest = result
            .turns
            .iter()
            .max_by_key(|turn| turn.end - turn.start)
            .unwrap();
        assert_eq!(longest.speaker, expected);
        assert!(longest.end <= u64::try_from(samples.len()).unwrap());
        assert!(
            result
                .turns
                .iter()
                .all(|turn| !matches!(turn.speaker, Speaker::Known(_)) || turn.speaker == expected)
        );
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn silence_mixture_and_tied_profiles_never_force_a_name() {
    let mut engine = known();
    let silence = vec![0.0; 48000];
    assert!(engine.enroll("Empty", &silence).is_err());
    assert!(engine.analyze(&silence).unwrap().turns.is_empty());
    let first = audio("2277-149896-0002");
    let mixture: Vec<_> = first
        .iter()
        .zip(audio("2035-147960-0001"))
        .map(|(left, right)| (left + right) * 0.5)
        .collect();
    let mixed = engine.analyze(&mixture).unwrap();
    eprintln!("mixture {:?}", mixed.turns);
    assert!(
        mixed
            .turns
            .iter()
            .any(|turn| turn.speaker == Speaker::Overlap && turn.end - turn.start > 8000)
    );
    assert!(engine.enroll("Mixed", &mixture).is_err());
    engine
        .enroll("Another", &audio("2277-149896-0000"))
        .unwrap();
    let tied = engine.analyze(&first).unwrap();
    assert!(
        tied.turns
            .iter()
            .any(|turn| turn.speaker == Speaker::Ambiguous)
    );
    assert!(
        tied.turns
            .iter()
            .all(|turn| !matches!(turn.speaker, Speaker::Known(_)))
    );
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn forgetting_a_voice_stops_naming_it_and_keeps_the_others() {
    let mut engine = known();
    assert!(engine.forget_voice("Alice").unwrap());
    assert_eq!(engine.names().collect::<Vec<_>>(), ["Bob"]);
    assert!(!engine.forget_voice("Alice").unwrap());
    let alice = engine.analyze(&audio("2277-149896-0002")).unwrap();
    assert!(
        alice
            .turns
            .iter()
            .all(|turn| !matches!(turn.speaker, Speaker::Known(_)))
    );
    let bob = engine.analyze(&audio("2035-147960-0001")).unwrap();
    assert!(
        bob.turns
            .iter()
            .any(|turn| turn.speaker == Speaker::Known("Bob".into()))
    );
    let _stream = engine.stream();
    assert!(matches!(
        engine.forget_voice("Bob"),
        Err(voice_turns::Error::Model(_))
    ));
}

#[cfg(feature = "benchmark")]
#[test]
#[ignore = "requires local models and LibriSpeech"]
fn extracted_vectors_reproduce_the_live_score_and_distinguish_windows() {
    use voice_turns::benchmark::{self, Window};

    let mut engine = Engine::new(
        std::fs::read("models/speaker.onnx").unwrap(),
        std::fs::read("models/segmentation.onnx").unwrap(),
    )
    .unwrap();
    let enrollment = audio("2277-149896-0000");
    let samples = audio("2277-149896-0002");
    engine.enroll("Alice", &enrollment).unwrap();
    let speech = benchmark::enrollment(&engine, &enrollment).unwrap();
    let profile = benchmark::embedding(&engine, &speech, Window::Povey).unwrap();
    let (interval, overlap) = benchmark::regions(&engine, &samples)
        .unwrap()
        .max_by_key(|(range, _)| range.len())
        .unwrap();
    assert!(!overlap);
    let query = &samples[interval.clone()];
    let vector = benchmark::embedding(&engine, query, Window::Povey).unwrap();
    let score = vector
        .iter()
        .zip(profile)
        .map(|(left, right)| left * right)
        .sum::<f32>();
    let turns = engine.analyze(&samples).unwrap().turns;
    let live = turns
        .iter()
        .find(|turn| turn.start == interval.start as u64)
        .unwrap();
    assert_eq!(live.score, Some(score));
    let hamming = benchmark::embedding(&engine, query, Window::Hamming).unwrap();
    assert!(
        vector
            .iter()
            .zip(hamming)
            .any(|(left, right)| (left - right).abs() > 0.0001)
    );
}

#[test]
#[ignore = "requires local models"]
fn phonon_load_reports_the_weights_read_up_to_their_total() {
    let archive = std::fs::read("models/phonon-2.bps.tar.zst").unwrap();
    let mut reports = Vec::new();
    Phonon::load_with_progress(&archive, |done, total| reports.push((done, total))).unwrap();
    let &(_, total) = reports.first().unwrap();
    assert!(reports.len() > 10);
    assert!(reports.iter().all(|&(_, reported)| reported == total));
    assert!(reports.is_sorted());
    assert_eq!(reports.last(), Some(&(total, total)));
}

static MODEL: LazyLock<Arc<Phonon>> = LazyLock::new(|| {
    let archive = std::fs::read("models/phonon-2.bps.tar.zst").unwrap();
    Arc::new(Phonon::load(&archive).unwrap())
});

fn with_english(mut engine: Engine) -> Engine {
    engine.enable_english(Arc::clone(&MODEL));
    engine
}

fn transcribe(finalized: Finalized, encoder: &mut Encoder) -> Transcript {
    let mut words = Vec::new();
    for segment in &finalized.segments {
        words.extend(pollster::block_on(MODEL.transcribe(segment, encoder)).unwrap());
    }
    Transcript {
        turns: finalized.turns,
        words,
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn transcription_preserves_sentence_case_and_punctuation_without_changing_turns() {
    let engine = with_english(known());
    let samples = audio("2277-149896-0002");
    let mut speakers = engine.stream_with_english(false);
    let mut turns = speakers.push(&samples).unwrap();
    turns.append(speakers.finish().unwrap());
    assert!(turns.segments.is_empty());

    let transcript = engine.analyze(&samples).unwrap();
    assert_eq!(transcript.turns, turns.turns);
    assert!(transcript.words[0].text.starts_with(char::is_uppercase));
    assert!(transcript.words.iter().any(|word| {
        word.text.ends_with(['.', ',', '?', '!']) && word.speaker == Speaker::Known("Alice".into())
    }));
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn engines_without_english_cut_the_segments_english_engines_transcribe() {
    let samples = audio("conversation");
    let mut stream = known().stream_with_english(true);
    let mut finalized = stream.push(&samples).unwrap();
    finalized.append(stream.finish().unwrap());
    assert!(finalized.segments.len() > 1);
    assert_eq!(
        transcribe(finalized, &mut Encoder::cpu()),
        with_english(known()).analyze(&samples).unwrap()
    );
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn isolated_english_decoding_preserves_live_token_onsets() {
    let audio = audio("84-121123-0000");
    let isolated = {
        let archive = std::fs::read("models/phonon-2.bps.tar.zst").unwrap();
        let model = phonon_core::Model::load(&archive, None, &mut |_, _, _| {}).unwrap();
        phonon_core::Engine::new(model).transcribe(&audio)
    };
    let live = with_english(engine()).analyze(&audio).unwrap();
    assert_eq!(live.words.len(), isolated.words.len());
    assert!(live.words[0].text.starts_with("Go"));
    for (word, expected) in live.words.iter().zip(isolated.words) {
        assert_eq!(word.text, expected.text);
        assert_eq!(word.start, (expected.start * 16_000.0).round() as u64);
    }
}

fn lexical(word: &str) -> String {
    word.trim_matches(|letter: char| !letter.is_alphanumeric())
        .to_lowercase()
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn estimates_word_times_against_montreal_forced_aligner() {
    let engine = with_english(engine());
    let short = [
        ("go", 490, 890),
        ("do", 1270, 1380),
        ("you", 1380, 1490),
        ("hear", 1490, 1890),
    ];
    let long = [
        ("but", 270, 420),
        ("in", 420, 530),
        ("less", 530, 730),
        ("than", 730, 870),
        ("five", 870, 1100),
        ("minutes", 1100, 1460),
        ("the", 1460, 1580),
        ("staircase", 1580, 2080),
        ("groaned", 2080, 2490),
        ("beneath", 2490, 2780),
        ("an", 2780, 2860),
        ("extraordinary", 2860, 3470),
        ("weight", 3470, 3830),
    ];
    for (clip, expected) in [
        ("84-121123-0000", short.as_slice()),
        ("84-121123-0001", long.as_slice()),
    ] {
        let result = engine.analyze(&audio(clip)).unwrap();
        eprintln!("{result:?}");
        assert_eq!(result.words.len(), expected.len());
        for (word, &(text, start, end)) in result.words.iter().zip(expected) {
            assert_eq!(lexical(&word.text), text);
            assert!(word.start.abs_diff(start * 16) <= 3200);
            assert!(word.end.abs_diff(end * 16) <= 3200);
        }
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn leading_silence_keeps_every_word_of_a_live_conversation() {
    let engine = with_english(known());
    let expected = "hurstwood walked the floor mentally arranging the chief points of his situation this change came about from an adventure we had together";
    for milliseconds in [0, 300, 800, 1400, 2200, 3100] {
        let mut samples = vec![0.0; milliseconds * 16];
        samples.extend(audio("conversation"));
        let mut stream = engine.stream();
        let mut encoder = Encoder::cpu();
        let mut live = Transcript::default();
        for chunk in samples.chunks(16_000) {
            live.append(transcribe(stream.push(chunk).unwrap(), &mut encoder));
        }
        live.append(transcribe(stream.finish().unwrap(), &mut encoder));
        let heard = live
            .words
            .iter()
            .map(|word| lexical(&word.text))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(heard, expected, "{milliseconds} ms of leading silence");
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn live_drafts_show_named_words_before_their_segments_are_final() {
    let samples = audio("conversation");
    let mut stream = known().stream_with_english(true);
    let mut encoder = Encoder::cpu();
    let mut provisional = Vec::new();
    let mut guessed = Vec::new();
    let mut settled = Vec::new();
    let mut final_turns = Vec::new();
    let mut pushed = 0;
    let covers = |turns: &[Turn], start: u64, end: u64| {
        turns
            .iter()
            .any(|turn| turn.start < end && start < turn.end)
    };
    for (batch, chunk) in samples.chunks(16_000).enumerate() {
        pushed += chunk.len() as u64;
        let finalized = stream.push(chunk).unwrap();
        final_turns.extend(finalized.turns.iter().cloned());
        let finalized = transcribe(finalized, &mut encoder);
        settled.extend(finalized.words.into_iter().map(|word| (batch, word)));
        let Some(draft) = stream.draft().unwrap() else {
            continue;
        };
        assert!(draft.draft);
        assert_eq!(draft.start + draft.samples.len() as u64, pushed);
        for word in pollster::block_on(MODEL.transcribe(&draft, &mut encoder)).unwrap() {
            assert!(covers(&draft.turns, word.start, word.end));
            if !covers(&final_turns, word.start, word.end) {
                guessed.push((lexical(&word.text), word.start, word.speaker.clone()));
            }
            provisional.push((batch, word));
        }
    }
    let last = samples.len().div_ceil(16_000);
    let tail = transcribe(stream.finish().unwrap(), &mut encoder);
    settled.extend(tail.words.into_iter().map(|word| (last, word)));
    let leads: Vec<usize> = settled
        .iter()
        .map(|(batch, word)| {
            provisional
                .iter()
                .filter(|(shown, draft)| {
                    shown <= batch
                        && lexical(&draft.text) == lexical(&word.text)
                        && draft.start.abs_diff(word.start) <= 3200
                })
                .map(|(shown, _)| batch - shown)
                .max()
                .unwrap_or(0)
        })
        .collect();
    let agreeing = guessed
        .iter()
        .filter(|(text, start, speaker)| {
            settled.iter().any(|(_, word)| {
                lexical(&word.text) == *text
                    && word.start.abs_diff(*start) <= 3200
                    && word.speaker == *speaker
            })
        })
        .count();
    eprintln!("{leads:?} {agreeing} of {} guessed", guessed.len());
    assert!(leads.iter().all(|&lead| lead >= 1));
    assert!(!guessed.is_empty());
    assert!(agreeing * 4 >= guessed.len() * 3);
}

/// Readings joined without their leading and trailing silence, so no pause cuts them.
fn run_on(identifiers: &[&str]) -> Vec<f32> {
    let mut samples = Vec::new();
    for identifier in identifiers {
        let clip = audio(identifier);
        let first = clip.iter().position(|sample| sample.abs() > 0.02).unwrap();
        let last = clip.iter().rposition(|sample| sample.abs() > 0.02).unwrap();
        samples.extend_from_slice(&clip[first..=last]);
    }
    samples
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn drafts_of_a_long_sentence_decode_its_last_seconds_and_keep_every_word_shown() {
    let samples = run_on(&[
        "2277-149896-0002",
        "2035-147960-0001",
        "2086-149214-0001",
        "84-121123-0001",
        "2277-149896-0000",
        "2035-147960-0000",
    ]);
    let mut stream = known().stream_with_english(true);
    let mut encoder = Encoder::cpu();
    let mut pushed = 0;
    let mut previous: Option<(u64, u64)> = None;
    let mut moved = false;
    let mut shown: Vec<voice_turns::Word> = Vec::new();
    for chunk in samples.chunks(16_000) {
        pushed += chunk.len() as u64;
        assert!(stream.push(chunk).unwrap().segments.is_empty());
        let Some(draft) = stream.draft().unwrap() else {
            continue;
        };
        assert_eq!(draft.start + draft.samples.len() as u64, pushed);
        assert!(pushed - draft.from <= 10 * 16_000);
        assert!(draft.from - draft.start <= 3 * 16_000);
        if let Some((from, end)) = previous {
            assert!(draft.from == from || (from < draft.from && draft.from + 2 * 16_000 <= end));
            moved |= draft.from != from;
        }
        previous = Some((draft.from, pushed));
        let words = pollster::block_on(MODEL.transcribe(&draft, &mut encoder)).unwrap();
        assert!(words.iter().all(|word| word.start >= draft.from));
        let replaced = draft.replaces(&words);
        assert!(replaced.start >= draft.from);
        shown.retain(|word| !replaced.contains(&word.start));
        shown.extend(words);
        shown.sort_by_key(|word| word.start);
    }
    assert!(moved);
    let settled = transcribe(stream.finish().unwrap(), &mut encoder).words;
    let kept = settled
        .iter()
        .filter(|word| {
            shown.iter().any(|draft| {
                lexical(&draft.text) == lexical(&word.text)
                    && draft.start.abs_diff(word.start) <= 3200
            })
        })
        .count();
    eprintln!("{kept} of {} settled words shown", settled.len());
    assert!(kept * 20 >= settled.len() * 19);
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn drafts_show_the_word_that_ended_a_fifth_of_a_second_before_their_newest_sample() {
    let samples = run_on(&["2277-149896-0000", "2035-147960-0000", "84-121123-0001"]);
    let speaker = Speaker::Known("Alice".into());
    let turn = |end| Turn {
        start: 0,
        end,
        speaker: speaker.clone(),
        score: None,
    };
    let mut encoder = Encoder::cpu();
    let mut transcribe = |end: u64, draft| {
        let segment = Segment {
            start: 0,
            samples: samples[..end as usize].to_vec(),
            turns: vec![turn(end)],
            from: 0,
            draft,
        };
        pollster::block_on(MODEL.transcribe(&segment, &mut encoder)).unwrap()
    };
    let settled = transcribe(samples.len() as u64, false);
    let ending = &settled[..settled.len() - 1];
    let shown = ending
        .iter()
        .filter(|word| {
            transcribe(word.end + 3200, true).iter().any(|draft| {
                lexical(&draft.text) == lexical(&word.text)
                    && draft.start.abs_diff(word.start) <= 3200
            })
        })
        .count();
    eprintln!("{shown} of {} words shown", ending.len());
    assert!(shown * 10 >= ending.len() * 9);
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn drafts_skip_audio_without_speech_after_the_last_sentence() {
    let mut samples = audio("conversation");
    let speech = samples.len().div_ceil(16_000);
    let mut state = 7_u32;
    samples.extend((0..8 * 16_000).map(|_| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.004
    }));
    let mut stream = known().stream_with_english(true);
    let mut drafts = Vec::new();
    for chunk in samples.chunks(16_000) {
        stream.push(chunk).unwrap();
        drafts.push(stream.draft().unwrap().is_some());
    }
    assert!(drafts[..speech].contains(&true));
    assert!(!drafts.last().unwrap());
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn drafts_drop_words_no_turn_covers_while_final_segments_keep_them_unknown() {
    let samples = audio("2277-149896-0000");
    let half = samples.len() as u64 / 2;
    let turns = vec![Turn {
        start: 0,
        end: half,
        speaker: Speaker::Known("Alice".into()),
        score: None,
    }];
    let mut encoder = Encoder::cpu();
    let mut words = |draft| {
        let segment = Segment {
            start: 0,
            samples: samples.clone(),
            turns: turns.clone(),
            from: 0,
            draft,
        };
        pollster::block_on(MODEL.transcribe(&segment, &mut encoder)).unwrap()
    };
    let (final_words, draft_words) = (words(false), words(true));
    assert!(
        final_words
            .iter()
            .any(|word| word.start >= half && word.speaker == Speaker::Unknown)
    );
    let covered = final_words
        .into_iter()
        .filter(|word| word.start < half)
        .collect::<Vec<_>>();
    assert!(!covered.is_empty());
    assert_eq!(draft_words, covered);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires local models, LibriSpeech and a GPU"]
fn gpu_encoder_transcribes_segments_like_the_cpu() {
    let engine = with_english(known());
    let samples = audio("conversation");
    let mut stream = engine.stream();
    let mut finalized = stream.push(&samples).unwrap();
    finalized.append(stream.finish().unwrap());
    assert!(finalized.segments.len() > 1);
    let mut gpu = pollster::block_on(Encoder::gpu(&MODEL)).unwrap();
    assert_eq!(gpu.backend(), voice_turns::Backend::Gpu);
    let mut cpu = Encoder::cpu();
    for segment in &finalized.segments {
        let expected = pollster::block_on(MODEL.transcribe(segment, &mut cpu)).unwrap();
        assert!(!expected.is_empty());
        assert_eq!(
            pollster::block_on(MODEL.transcribe(segment, &mut gpu)).unwrap(),
            expected
        );
    }
}

#[test]
#[ignore = "requires local models and LibriSpeech"]
fn labels_words_across_live_chunks_and_flushes_the_tail() {
    let engine = with_english(known());
    let mut samples = audio("2277-149896-0002");
    samples.extend([0.0; 8000]);
    samples.extend(audio("2035-147960-0001"));
    let mut stream = engine.stream();
    let mut encoder = Encoder::cpu();
    let mut live = Transcript::default();
    for chunk in samples.chunks(2789) {
        live.append(transcribe(stream.push(chunk).unwrap(), &mut encoder));
    }
    assert!(!live.words.is_empty());
    live.append(transcribe(stream.finish().unwrap(), &mut encoder));
    eprintln!("{live:?}");
    for (text, name) in [
        ("floor", "Alice"),
        ("adventure", "Bob"),
        ("together", "Bob"),
    ] {
        let word = live
            .words
            .iter()
            .find(|word| lexical(&word.text) == text)
            .unwrap();
        assert_eq!(word.speaker, Speaker::Known(name.into()));
    }
    assert!(
        live.words
            .windows(2)
            .all(|pair| pair[0].end <= pair[1].start)
    );
    assert_eq!(live, engine.analyze(&samples).unwrap());
}
