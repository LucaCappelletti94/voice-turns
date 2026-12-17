use crate::Session;
use core::{cmp::Ordering, ops::RangeBounds};
use voice_turns_protocol::{Segment, Update};

pub(super) struct Message {
    pub key: u64,
    pub participant: Option<usize>,
    pub end: f64,
    pub segments: Vec<Segment>,
}

impl Message {
    pub fn start(&self) -> f64 {
        self.segments[0].start
    }

    pub fn speaker(&self) -> &str {
        &self.segments[0].speaker
    }

    /// The words in spoken order, joined into runs that are all provisional or all final.
    pub fn runs(&self) -> Vec<(bool, String)> {
        let mut runs: Vec<(bool, String)> = Vec::new();
        for segment in &self.segments {
            let Some(word) = segment.text.as_deref() else {
                continue;
            };
            match runs.last_mut() {
                Some((provisional, text)) if *provisional == segment.provisional => {
                    text.push(' ');
                    text.push_str(word);
                }
                _ => runs.push((segment.provisional, word.to_owned())),
            }
        }
        runs
    }

    fn continues(&self, segment: &Segment) -> bool {
        self.speaker() == segment.speaker
            && segment.start <= self.end + 0.75
            && (segment.text.is_some() || segment.start < self.start() + 20.0)
    }
}

/// Spoken order, with turns before words and final words before provisional words that start at the same time.
fn order(left: &Segment, right: &Segment) -> Ordering {
    left.start
        .total_cmp(&right.start)
        .then(left.text.is_some().cmp(&right.text.is_some()))
        .then(left.provisional.cmp(&right.provisional))
}

impl Session {
    /// Merges finalized turns and words.
    pub fn append(&mut self, update: Update) {
        let mut segments = update.turns;
        segments.extend(update.words);
        self.merge(segments, |_| true);
    }

    /// Replaces the provisional words that start in `replaced` with the words of the newest draft.
    pub fn provisional(&mut self, mut words: Vec<Segment>, replaced: impl RangeBounds<f64>) {
        for word in &mut words {
            word.provisional = true;
        }
        self.merge(words, |segment| {
            !segment.provisional || !replaced.contains(&segment.start)
        });
    }

    /// Merges the final words of an English segment ending at `end` and drops the provisional words before it.
    pub fn settle(&mut self, words: Vec<Segment>, end: f64) {
        self.merge(words, |segment| {
            !segment.provisional || segment.start >= end
        });
    }

    /// Regroups the messages from the earliest new segment or the earliest segment `keep` drops.
    fn merge(&mut self, mut segments: Vec<Segment>, keep: impl Fn(&Segment) -> bool) {
        segments.sort_by(order);
        let mut kept = segments.first().map_or(self.messages.len(), |earliest| {
            self.messages.partition_point(|message| {
                message
                    .segments
                    .last()
                    .is_some_and(|last| order(last, earliest).is_le())
            })
        });
        if let Some(dropped) = self.messages[..kept]
            .iter()
            .position(|message| !message.segments.iter().all(&keep))
        {
            kept = dropped;
        }
        let mut regrouped: Vec<Segment> = self
            .messages
            .drain(kept..)
            .flat_map(|message| message.segments)
            .filter(&keep)
            .collect();
        regrouped.extend(segments);
        regrouped.sort_by(order);
        for segment in regrouped {
            self.push_segment(segment);
        }
    }

    fn push_segment(&mut self, segment: Segment) {
        self.next_key += 1;
        if let Some(message) = self.messages.last_mut()
            && message.continues(&segment)
        {
            message.key = self.next_key;
            message.end = message.end.max(segment.end);
            message.segments.push(segment);
        } else {
            self.messages.push(Message {
                key: self.next_key,
                participant: self.names.iter().position(|name| *name == segment.speaker),
                end: segment.end,
                segments: vec![segment],
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Message;
    use crate::Session;
    use voice_turns_protocol::{Segment, Update};

    impl Message {
        fn text(&self) -> String {
            self.runs()
                .into_iter()
                .map(|(_, text)| text)
                .collect::<Vec<_>>()
                .join(" ")
        }
    }

    fn segment(speaker: &str, start: f64, end: f64, text: Option<&str>) -> Segment {
        Segment {
            start,
            end,
            speaker: speaker.to_owned(),
            score: text.is_none().then_some(0.82),
            text: text.map(str::to_owned),
            provisional: false,
        }
    }

    #[test]
    fn drafts_replace_provisional_words_until_final_words_settle_them() {
        let mut session = Session {
            names: vec!["Alice".into()],
            ..Session::default()
        };
        session.append(Update {
            turns: vec![segment("Alice", 0.0, 2.0, None)],
            words: vec![segment("Alice", 0.2, 0.6, Some("good"))],
            ..Update::default()
        });
        session.provisional(
            vec![
                segment("Alice", 0.7, 1.0, Some("mor")),
                segment("Unknown", 2.1, 2.4, Some("ning")),
            ],
            ..,
        );
        let [first, guessed] = session.messages.as_slice() else {
            panic!("expected a message of the guessed speaker")
        };
        assert_eq!(first.runs(), [(false, "good".into()), (true, "mor".into())]);
        assert_eq!(guessed.speaker(), "Unknown");
        assert_eq!(guessed.runs(), [(true, "ning".into())]);
        session.provisional(
            vec![
                segment("Alice", 0.7, 1.2, Some("morning")),
                segment("Unknown", 2.1, 2.6, Some("everyone")),
            ],
            ..,
        );
        assert_eq!(session.messages[0].text(), "good morning");
        assert_eq!(session.messages[1].runs(), [(true, "everyone".into())]);
        session.settle(vec![segment("Alice", 0.7, 1.2, Some("morning"))], 1.5);
        assert_eq!(session.messages[0].runs(), [(false, "good morning".into())]);
        assert_eq!(session.messages[1].text(), "everyone");
        session.settle(vec![segment("Alice", 2.1, 2.6, Some("everyone"))], 2.8);
        let [message] = session.messages.as_slice() else {
            panic!("expected the guessed words to settle")
        };
        assert_eq!(message.runs(), [(false, "good morning everyone".into())]);
    }

    #[test]
    fn a_draft_replaces_only_the_provisional_words_around_its_own() {
        let mut session = Session {
            names: vec!["Alice".into()],
            ..Session::default()
        };
        session.append(Update {
            turns: vec![segment("Alice", 0.0, 12.0, None)],
            ..Update::default()
        });
        session.provisional(
            vec![
                segment("Alice", 1.0, 1.4, Some("so")),
                segment("Alice", 5.0, 5.4, Some("the")),
                segment("Alice", 9.0, 9.4, Some("summ")),
            ],
            ..,
        );
        session.provisional(
            vec![
                segment("Alice", 5.0, 5.4, Some("the")),
                segment("Alice", 9.0, 9.6, Some("summary")),
                segment("Alice", 10.0, 10.4, Some("is")),
            ],
            4.8..10.6,
        );
        let [message] = session.messages.as_slice() else {
            panic!("expected one message")
        };
        assert_eq!(message.runs(), [(true, "so the summary is".into())]);
        session.provisional(vec![segment("Alice", 9.0, 9.6, Some("summary,"))], 8.8..9.8);
        assert_eq!(session.messages[0].text(), "so the summary, is");
        session.provisional(Vec::new(), ..);
        assert_eq!(session.messages[0].text(), "");
    }

    #[test]
    fn live_continuation_keeps_word_order_and_separates_replies() {
        let mut session = Session {
            names: vec!["Alice".into(), "Bob".into()],
            ..Session::default()
        };
        session.append(Update {
            turns: vec![segment("Alice", 1.0, 4.0, None)],
            words: vec![segment("Alice", 3.8, 4.2, Some("good"))],
            ..Update::default()
        });
        session.append(Update {
            turns: vec![
                segment("Alice", 4.0, 5.0, None),
                segment("Bob", 5.0, 5.9, None),
            ],
            words: vec![
                segment("Alice", 4.2, 4.9, Some("morning")),
                segment("Bob", 5.0, 5.9, Some("hello")),
            ],
            ..Update::default()
        });
        let [first, reply] = session.messages.as_slice() else {
            panic!("expected two messages")
        };
        assert_eq!(first.text(), "good morning");
        assert_eq!(first.end, 5.0);
        assert_eq!(reply.text(), "hello");
        assert_eq!(reply.speaker(), "Bob");
        assert_ne!(first.participant, reply.participant);
    }

    #[test]
    fn late_words_fill_earlier_messages_in_spoken_order() {
        let mut session = Session {
            names: vec!["Alice".into(), "Bob".into()],
            ..Session::default()
        };
        session.append(Update {
            turns: vec![segment("Alice", 0.0, 4.0, None)],
            ..Update::default()
        });
        session.append(Update {
            turns: vec![
                segment("Alice", 4.0, 4.6, None),
                segment("Bob", 5.2, 8.0, None),
            ],
            ..Update::default()
        });
        session.append(Update {
            words: vec![
                segment("Alice", 0.4, 1.0, Some("good")),
                segment("Alice", 4.0, 4.5, Some("morning")),
            ],
            ..Update::default()
        });
        session.append(Update {
            words: vec![segment("Bob", 5.4, 6.0, Some("hello"))],
            ..Update::default()
        });
        let [first, reply] = session.messages.as_slice() else {
            panic!("expected two messages")
        };
        assert_eq!(first.text(), "good morning");
        assert_eq!(first.end, 4.6);
        assert_eq!(reply.text(), "hello");
        assert_eq!(reply.speaker(), "Bob");
        let unchanged = first.key;
        session.append(Update {
            words: vec![segment("Bob", 6.2, 6.8, Some("there"))],
            ..Update::default()
        });
        assert_eq!(session.messages[0].key, unchanged);
        assert_eq!(session.messages[1].text(), "hello there");
        assert!(session.messages[1].key > unchanged);
    }

    #[test]
    fn uncertain_words_do_not_inherit_the_surrounding_name() {
        let mut session = Session {
            names: vec!["Alice".into()],
            ..Session::default()
        };
        session.append(Update {
            turns: vec![
                segment("Alice", 0.0, 1.1, None),
                segment("Overlap", 1.1, 1.6, None),
            ],
            words: vec![
                segment("Ambiguous", 0.95, 1.1, Some("wait")),
                segment("Unknown", 1.7, 2.0, Some("here")),
            ],
            ..Update::default()
        });
        let messages = &session.messages;
        assert_eq!(
            messages
                .iter()
                .map(|message| message.speaker())
                .collect::<Vec<_>>(),
            ["Alice", "Ambiguous", "Overlap", "Unknown"]
        );
        assert!(
            messages[1..]
                .iter()
                .all(|message| message.participant.is_none())
        );
        assert_eq!(messages[1].text(), "wait");
        assert_eq!(messages[3].text(), "here");
    }

    #[test]
    fn speech_without_words_retains_scores_and_breaks_at_pauses() {
        let mut session = Session::default();
        session.append(Update {
            turns: vec![
                segment("Sam", 0.0, 2.0, None),
                segment("Sam", 2.75, 4.0, None),
                segment("Sam", 5.0, 6.0, None),
            ],
            ..Update::default()
        });
        let [first, second] = session.messages.as_slice() else {
            panic!("expected a break at the pause")
        };
        assert!(first.text().is_empty());
        assert_eq!(first.segments[1].score, Some(0.82));
        assert_eq!(second.start(), 5.0);
    }
}
