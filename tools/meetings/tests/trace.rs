use voice_turns::{Speaker, Turn, attribution};
use voice_turns_meetings::Trace;

#[test]
fn recovered_turns_distinguish_crossings_overlap_and_silence() {
    let trace = Trace {
        enrolled: vec!["Alice".into(), "Bob".into()],
        turns: vec![
            Turn {
                start: 20,
                end: 100,
                speaker: Speaker::Known("Alice".into()),
                score: Some(0.39),
            },
            Turn {
                start: 100,
                end: 200,
                speaker: Speaker::Known("Bob".into()),
                score: Some(0.73),
            },
            Turn {
                start: 200,
                end: 250,
                speaker: Speaker::Overlap,
                score: None,
            },
        ],
    };
    let bytes = serde_json::to_vec(&trace).unwrap();
    let recovered: Trace = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        attribution(&recovered.turns, 20, 100),
        Speaker::Known("Alice".into())
    );
    assert_eq!(attribution(&recovered.turns, 90, 110), Speaker::Ambiguous);
    assert_eq!(attribution(&recovered.turns, 180, 225), Speaker::Overlap);
    assert_eq!(attribution(&recovered.turns, 0, 20), Speaker::Unknown);
}
