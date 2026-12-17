use voice_turns_protocol::{Ticket, batches, enrollment};

#[test]
fn late_replies_cannot_answer_a_new_request_or_worker() {
    let pending = Ticket {
        generation: 1,
        sequence: 10,
    };
    assert!(!pending.accepts(Ticket {
        generation: 1,
        sequence: 9
    }));
    assert!(!pending.accepts(Ticket {
        generation: 2,
        sequence: 10
    }));
}

#[test]
fn enrollment_clips_without_rescaling_and_rejects_short_audio() {
    let mut samples = vec![0.0; 320_000];
    samples[159_999] = 0.25;
    assert!(enrollment(&samples[..31_999]).is_err());
    let clip = enrollment(&samples).unwrap();
    assert_eq!(clip.len(), 160_000);
    assert_eq!(clip.last(), Some(&0.25));
}

#[test]
fn batches_are_half_seconds_and_keep_the_partial_tail() {
    let samples = vec![0.5; 36_000];
    let lengths: Vec<_> = batches(&samples).map(<[f32]>::len).collect();
    assert_eq!(lengths, [8_000, 8_000, 8_000, 8_000, 4_000]);
}
