use std::fs;
use std::ops::Range;
use std::path::Path;

use crate::Reference;
use anyhow::{Context, Result, ensure};
use roxmltree::{Document, Node};
use voice_turns::SAMPLE_RATE;

const RATE: u64 = SAMPLE_RATE as u64;
pub const SCORE: Range<u64> = 600 * RATE..900 * RATE;

pub struct Meeting {
    pub name: String,
    pub participants: Vec<String>,
    pub withheld: usize,
    pub reference: Vec<Reference>,
}

fn attribute<'a>(node: Node<'a, '_>, name: &str) -> Result<&'a str> {
    node.attribute(name)
        .with_context(|| format!("Missing {name} on {}", node.tag_name().name()))
}

fn read_words(input: &str, speaker: &str, output: &mut Vec<Reference>) -> Result<()> {
    let document = Document::parse(input)?;
    for word in document
        .root_element()
        .children()
        .filter(|node| node.has_tag_name("w"))
    {
        if word.attribute("punc") == Some("true") {
            continue;
        }
        let time = |name| -> Result<u64> {
            let seconds = attribute(word, name)?.parse::<f64>()?;
            ensure!(
                seconds.is_finite() && seconds >= 0.0,
                "Invalid AMI time {seconds}"
            );
            Ok((seconds * RATE as f64).round() as u64)
        };
        let start = time("starttime")?;
        if start >= SCORE.end {
            continue;
        }
        let end = time("endtime")?;
        if end > start {
            output.push(Reference {
                start,
                end,
                speaker: speaker.to_owned(),
                text: word.text().context("Missing word text")?.to_owned(),
            });
        }
    }
    Ok(())
}

pub fn meetings(root: &Path) -> Result<Vec<Meeting>> {
    let roster = fs::read_to_string(root.join("corpusResources/meetings.xml"))?;
    let document = Document::parse(&roster)?;
    let mut natural = Vec::new();
    for meeting in document
        .root_element()
        .children()
        .filter(|node| node.has_tag_name("meeting"))
    {
        let name = attribute(meeting, "observation")?;
        if !name.starts_with("EN") && !name.starts_with("IN") {
            continue;
        }
        let mut seats = meeting
            .children()
            .filter(|node| node.has_tag_name("speaker"))
            .map(|node| {
                Ok((
                    attribute(node, "nxt_agent")?,
                    attribute(node, "global_name")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        seats.sort_unstable();
        ensure!(!seats.is_empty(), "Missing participants in {name}");
        let mut reference = Vec::new();
        let mut participants = Vec::new();
        for (seat, speaker) in seats {
            let path = root.join(format!("words/{name}.{seat}.words.xml"));
            let input = fs::read_to_string(&path).with_context(|| path.display().to_string())?;
            read_words(&input, speaker, &mut reference)
                .with_context(|| path.display().to_string())?;
            participants.push(speaker.to_owned());
        }
        reference
            .sort_by(|left, right| (left.start, &left.speaker).cmp(&(right.start, &right.speaker)));
        natural.push(Meeting {
            name: name.to_owned(),
            participants,
            withheld: 0,
            reference,
        });
    }
    natural.sort_by(|left, right| left.name.cmp(&right.name));
    ensure!(natural.len() == 26, "Expected 26 natural meetings");
    for (number, meeting) in natural.iter_mut().enumerate() {
        meeting.withheld = number % meeting.participants.len();
    }
    Ok(natural)
}

pub fn enrollment(reference: &[Reference], speaker: &str) -> Option<Range<u64>> {
    let mut best = 0..0;
    solo_passages(reference, speaker, |start, end| {
        let end = end.min(start + 8 * RATE);
        if end.saturating_sub(start) > best.end - best.start {
            best = start..end;
        }
    });
    (best.end - best.start >= 2 * RATE).then_some(best)
}

pub fn enrollment_candidates(reference: &[Reference], speaker: &str) -> Vec<Range<u64>> {
    let mut clips = Vec::new();
    solo_passages(reference, speaker, |mut start, end| {
        while end >= start + 2 * RATE {
            let stop = end.min(start + 8 * RATE);
            clips.push(start..stop);
            start = stop;
        }
    });
    clips.sort_by_key(|clip| std::cmp::Reverse(clip.end - clip.start));
    clips
}

fn solo_passages(reference: &[Reference], speaker: &str, mut consider: impl FnMut(u64, u64)) {
    let prefix = &reference[..reference.partition_point(|word| word.start < SCORE.start)];
    let mut passages: Vec<Range<u64>> = Vec::new();
    for word in prefix.iter().filter(|word| word.speaker == speaker) {
        let end = word.end.min(SCORE.start);
        if let Some(last) = passages.last_mut()
            && word.start <= last.end + RATE * 3 / 10
        {
            last.end = last.end.max(end);
        } else {
            passages.push(word.start..end);
        }
    }
    let mut others = prefix
        .iter()
        .filter(|word| word.speaker != speaker)
        .peekable();
    for passage in passages {
        let mut start = passage.start;
        while let Some(other) = others.peek().filter(|word| word.start < passage.end) {
            consider(start, other.start);
            start = start.max(other.end);
            if start >= passage.end {
                break;
            }
            others.next();
        }
        consider(start, passage.end);
    }
}

pub fn scoring_window(reference: &mut Vec<Reference>) {
    reference.retain_mut(|word| {
        if word.end <= SCORE.start || word.start >= SCORE.end {
            return false;
        }
        word.start = word.start.saturating_sub(SCORE.start);
        word.end = word.end.min(SCORE.end) - SCORE.start;
        true
    });
}
#[cfg(test)]
mod tests {
    use super::*;

    fn word(speaker: &str, start: u64, end: u64) -> Reference {
        Reference {
            start: start * RATE,
            end: end * RATE,
            speaker: speaker.to_owned(),
            text: "hello".into(),
        }
    }

    #[test]
    fn uninterrupted_enrollment_excludes_other_speakers_and_test_audio() {
        let reference = [
            word("Alice", 1, 4),
            word("Alice", 4, 7),
            word("Bob", 5, 6),
            word("Alice", 7, 9),
            word("Alice", 599, 611),
        ];
        assert_eq!(enrollment(&reference, "Alice"), Some(RATE..5 * RATE));
        assert_eq!(enrollment(&reference, "Bob"), None);
        assert_eq!(enrollment(&reference, "Carol"), None);
    }

    #[test]
    fn multiple_enrollments_do_not_reuse_audio_or_cross_an_interruption() {
        let reference = [
            word("Alice", 1, 21),
            word("Bob", 10, 11),
            word("Alice", 597, 604),
        ];
        let passages = enrollment_candidates(&reference, "Alice");
        assert_eq!(
            passages,
            [
                RATE..9 * RATE,
                11 * RATE..19 * RATE,
                597 * RATE..600 * RATE,
                19 * RATE..21 * RATE,
            ]
        );
        assert_eq!(Some(passages[0].clone()), enrollment(&reference, "Alice"));
    }

    #[test]
    fn enrollment_cannot_bridge_a_long_pause_or_a_short_interjection() {
        let mut reference = vec![word("Alice", 0, 3), word("Alice", 10, 22)];
        assert_eq!(enrollment(&reference, "Alice"), Some(10 * RATE..18 * RATE));
        let mut interruption = word("Bob", 15, 16);
        interruption.end = interruption.start + RATE / 10;
        reference.push(interruption);
        assert_eq!(
            enrollment(&reference, "Alice"),
            Some(15 * RATE + RATE / 10..22 * RATE)
        );
    }

    #[test]
    fn scoring_crops_both_boundaries_and_starts_at_zero() {
        let mut reference = vec![
            word("Alice", 599, 600),
            word("Bob", 599, 601),
            word("Alice", 899, 901),
            word("Bob", 900, 902),
        ];
        scoring_window(&mut reference);
        assert_eq!(reference.len(), 2);
        assert_eq!((reference[0].start, reference[0].end), (0, RATE));
        assert_eq!(
            (reference[1].start, reference[1].end),
            (299 * RATE, 300 * RATE)
        );
    }

    #[test]
    fn ami_word_times_exclude_punctuation_and_preserve_contractions() {
        let mut reference = Vec::new();
        read_words(
            r#"<root>
            <w starttime="12.15" endtime="12.94">Steve&#39;s</w>
            <w punc="true" starttime="12.94" endtime="12.95">?</w>
            <w starttime="12.95" endtime="12.95" trunc="true">o</w>
            <vocal starttime="13.0" endtime="14.0"/>
        </root>"#,
            "Alice",
            &mut reference,
        )
        .unwrap();
        assert_eq!(reference.len(), 1);
        assert_eq!(reference[0].text, "Steve's");
        assert_eq!(reference[0].speaker, "Alice");
        assert_eq!((reference[0].start, reference[0].end), (194400, 207040));
    }
}
