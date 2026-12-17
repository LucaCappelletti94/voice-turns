use crate::{
    Error, SAMPLE_RATE, Turn, Word,
    speakers::{Guess, Recognizer, calibration::OverlapHistory},
};
use core::ops::Range;
use phonon_core::segment;
use std::sync::Arc;

pub const CONTEXT: usize = SAMPLE_RATE;
pub const STEP: usize = SAMPLE_RATE * 4;
const PAUSE: u64 = SAMPLE_RATE as u64 / 2;
const SECOND: u64 = SAMPLE_RATE as u64;
/// The most audio a draft shows words of.
const DRAFT_LONGEST: u64 = 10 * SECOND;
/// The least audio a draft shows words of after its shown start moves.
const DRAFT_SHORTEST: u64 = 6 * SECOND;
/// Audio before a draft's shown start that gives the decoder context.
const DRAFT_CONTEXT: u64 = 3 * SECOND;
/// The end of the previous draft that a later draft shows again.
const DRAFT_OVERLAP: u64 = 2 * SECOND;
/// How far around its words a draft replaces provisional words, covering their earlier timing.
const DRAFT_MARGIN: u64 = SECOND / 5;
/// Phonon's quiet block and gate, as in its long-audio plan.
const BLOCK: usize = SAMPLE_RATE / 20;

pub struct Stream {
    recognizer: Arc<Recognizer>,
    english: Option<Segmenter>,
    buffer: Vec<f32>,
    offset: u64,
    frontier: u64,
    overlap: OverlapHistory,
    /// The previous draft's speaker guesses.
    guesses: Vec<Guess>,
}

/// Audio between pauses that Phonon-2 transcribes in one pass, with the turns overlapping it.
pub struct Segment {
    /// The first sample, counted from the start of the recording.
    pub start: u64,
    pub samples: Vec<f32>,
    pub turns: Vec<Turn>,
    /// The first sample whose words the transcription keeps. The samples before it give the decoder context.
    pub from: u64,
    /// Marks a [`Stream::draft`], whose transcription drops the words no turn covers.
    pub draft: bool,
}

/// Turns and English segments a stream finalized, in recording order.
#[derive(Default)]
pub struct Finalized {
    pub turns: Vec<Turn>,
    pub segments: Vec<Segment>,
}

impl Segment {
    /// The samples whose provisional words this draft's `words` replace, from a fifth of a second before the first word
    /// but not before its `from` sample, to a fifth of a second after the last word, and none without words.
    /// Phonon-2 can drop a sentence that a draft starts inside, and the words an earlier draft showed for it stay.
    pub fn replaces(&self, words: &[Word]) -> Range<u64> {
        match (words.first(), words.last()) {
            (Some(first), Some(last)) => {
                first.start.saturating_sub(DRAFT_MARGIN).max(self.from)..last.end + DRAFT_MARGIN
            }
            _ => self.from..self.from,
        }
    }
}

impl Finalized {
    pub fn append(&mut self, other: Self) {
        self.turns.extend(other.turns);
        self.segments.extend(other.segments);
    }
}

/// The audio after the last cut and the finalized turns overlapping it.
#[derive(Default)]
struct Segmenter {
    cut: u64,
    turns: Vec<Turn>,
    /// Where the previous draft's words started.
    shown: u64,
    /// The end of the previous draft.
    drafted: u64,
}

impl Stream {
    pub(super) fn new(recognizer: Arc<Recognizer>, english: bool) -> Self {
        Self {
            recognizer,
            english: english.then(Segmenter::default),
            buffer: Vec::with_capacity(STEP + 2 * CONTEXT),
            offset: 0,
            frontier: 0,
            overlap: OverlapHistory::default(),
            guesses: Vec::new(),
        }
    }

    /// Returns newly finalized turns and English segments in recording-relative samples.
    /// A segment arrives once a pause of half a second follows it, usually after its turns.
    pub fn push(&mut self, mut samples: &[f32]) -> Result<Finalized, Error> {
        if !samples.iter().all(|sample| sample.is_finite()) {
            return Err(Error::Audio);
        }
        let mut result = Finalized::default();
        while !samples.is_empty() {
            let end = self.frontier + (STEP + CONTEXT) as u64;
            let needed = self.index(end) - self.buffer.len();
            let (next, rest) = samples.split_at(needed.min(samples.len()));
            self.buffer.extend_from_slice(next);
            samples = rest;
            if next.len() == needed {
                result.append(self.window(self.frontier + STEP as u64, false)?);
                let keep = self
                    .english
                    .as_ref()
                    .map_or(u64::MAX, |english| english.cut);
                let start = keep.min(self.frontier - CONTEXT as u64);
                self.buffer.drain(..self.index(start));
                self.offset = start;
            }
        }
        Ok(result)
    }

    /// Returns the end of the audio after the last cut up to the newest sample, which later batches may still extend,
    /// for provisional words. It shows words of at most the last ten seconds, after three seconds of context,
    /// and inside the last plan window past 35 seconds, as a finished segment would be.
    /// Its turns past the frontier are guessed without the second of later context a window has, and change nothing.
    /// Returns `None` without English, or when no finalized or guessed turn overlaps the audio it shows.
    /// The next draft shows words from two seconds before this draft's end or earlier, so callers decode every draft they ask for.
    ///
    /// # Errors
    ///
    /// Returns the speaker models' error when guessing fails.
    pub fn draft(&mut self) -> Result<Option<Segment>, Error> {
        let Some(english) = &self.english else {
            return Ok(None);
        };
        let samples = &self.buffer[self.index(english.cut)..];
        let Some(&(left, _)) = segment::plan(samples)
            .last()
            .filter(|_| !samples.is_empty())
        else {
            return Ok(None);
        };
        let earliest = english.cut + left as u64;
        let newest = self.offset + self.buffer.len() as u64;
        let from = english.opening(&samples[left..], earliest, newest);
        let start = from.saturating_sub(DRAFT_CONTEXT).max(earliest);
        let mut overlap = self.overlap;
        let mut guesses = core::mem::take(&mut self.guesses);
        let guessed = self.analyze(newest, &mut overlap, Some(&mut guesses));
        self.guesses = guesses;
        let guessed = guessed?;
        let turns: Vec<Turn> = english
            .turns
            .iter()
            .chain(&guessed)
            .filter(|turn| from < turn.end)
            .cloned()
            .collect();
        if turns.is_empty() {
            return Ok(None);
        }
        let samples = samples[(start - english.cut) as usize..].to_vec();
        if let Some(english) = &mut self.english {
            english.shown = from;
            english.drafted = newest;
        }
        Ok(Some(Segment {
            start,
            samples,
            turns,
            from,
            draft: true,
        }))
    }

    pub fn finish(mut self) -> Result<Finalized, Error> {
        self.window(self.offset + self.buffer.len() as u64, true)
    }

    fn index(&self, position: u64) -> usize {
        (position - self.offset) as usize
    }

    /// Turns from the frontier to `end`, analyzed with every buffered sample from a second before the frontier,
    /// guessed with the previous draft's `guesses` when given.
    fn analyze(
        &self,
        end: u64,
        overlap: &mut OverlapHistory,
        guesses: Option<&mut Vec<Guess>>,
    ) -> Result<Vec<Turn>, Error> {
        let start = self.frontier.saturating_sub(CONTEXT as u64);
        let samples = &self.buffer[self.index(start)..];
        let core = self.frontier - start..end - start;
        let mut turns = match guesses {
            Some(guesses) => self
                .recognizer
                .guess(samples, start, core, overlap, guesses)?,
            None => self.recognizer.turns(samples, start, core, overlap)?,
        };
        turns.retain_mut(|turn| {
            turn.start = (turn.start + start).max(self.frontier);
            turn.end = (turn.end + start).min(end);
            turn.start < turn.end
        });
        Ok(turns)
    }

    fn window(&mut self, end: u64, finished: bool) -> Result<Finalized, Error> {
        let mut overlap = self.overlap;
        let turns = self.analyze(end, &mut overlap, None)?;
        self.overlap = overlap;
        self.frontier = end;
        let segments = match &mut self.english {
            Some(english) => {
                let samples = &self.buffer[(english.cut - self.offset) as usize..];
                english.advance(samples, &turns, end, finished)
            }
            None => Vec::new(),
        };
        Ok(Finalized { turns, segments })
    }
}

impl Segmenter {
    /// Cuts `samples`, which start at the cut and end at `end`, into segments up to the last pause.
    fn advance(
        &mut self,
        samples: &[f32],
        turns: &[Turn],
        end: u64,
        finished: bool,
    ) -> Vec<Segment> {
        for turn in turns {
            match self.turns.last_mut() {
                Some(last) if last.end == turn.start && last.speaker == turn.speaker => {
                    last.end = turn.end;
                }
                _ => self.turns.push(turn.clone()),
            }
        }
        let pause = if finished { Some(end) } else { self.pause(end) };
        let length = (pause.unwrap_or(end) - self.cut) as usize;
        let mut windows = segment::plan(&samples[..length]);
        if pause.is_none() {
            windows.pop();
        }
        let mut segments = Vec::with_capacity(windows.len());
        for &(left, right) in &windows {
            let start = self.cut + left as u64;
            let stop = self.cut + right as u64;
            let turns: Vec<Turn> = self
                .turns
                .iter()
                .filter(|turn| turn.start < stop && start < turn.end)
                .cloned()
                .collect();
            if !turns.is_empty() {
                segments.push(Segment {
                    start,
                    samples: samples[left..right].to_vec(),
                    turns,
                    from: start,
                    draft: false,
                });
            }
        }
        if let Some(&(_, right)) = windows.last() {
            self.cut += right as u64;
            self.turns.retain(|turn| turn.end > self.cut);
        }
        segments
    }

    /// Where a draft ending at `newest` shows words from, given the `samples` from `earliest`,
    /// the later of the cut and the last plan window's start.
    fn opening(&self, samples: &[f32], earliest: u64, newest: u64) -> u64 {
        let shown = self.shown.max(earliest);
        let latest = newest
            .saturating_sub(DRAFT_SHORTEST)
            .min(self.drafted.saturating_sub(DRAFT_OVERLAP));
        if newest - shown <= DRAFT_LONGEST || latest <= shown {
            return shown;
        }
        let lowest = newest - DRAFT_LONGEST;
        let lowest = if lowest < latest { lowest } else { shown };
        lowest
            + quietest(&samples[(lowest - earliest) as usize..(latest - earliest) as usize]) as u64
    }

    /// Middle of the last gap of at least [`PAUSE`] between the cut, the turns and `end`.
    fn pause(&self, end: u64) -> Option<u64> {
        let mut after = end;
        for turn in self.turns.iter().rev() {
            if after - turn.end >= PAUSE {
                return Some(turn.end + (after - turn.end) / 2);
            }
            after = turn.start;
        }
        (after.saturating_sub(self.cut) >= PAUSE).then(|| self.cut + (after - self.cut) / 2)
    }
}

/// The middle of the longest run of quiet 50 ms blocks in `samples`, ties nearest the end, or of the quietest block.
/// A block is quiet at most at the larger of a noise floor and 18% of the loudest block, as in Phonon's long-audio plan.
fn quietest(samples: &[f32]) -> usize {
    let loudness: Vec<f32> = samples
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .map(|block| {
            (block.iter().map(|sample| sample * sample).sum::<f32>() / BLOCK as f32).sqrt()
        })
        .collect();
    let peak = loudness.iter().copied().fold(0.0, f32::max);
    let gate = segment::NOISE_FLOOR_RMS.max(segment::GATE_RATIO * peak);
    let mut best: Option<(usize, usize)> = None;
    let mut block = 0;
    while block < loudness.len() {
        let run = loudness[block..]
            .iter()
            .take_while(|&&level| level <= gate)
            .count();
        if run > 0 && best.is_none_or(|(length, _)| run >= length) {
            best = Some((run, block * BLOCK + run * BLOCK / 2));
        }
        block += run.max(1);
    }
    match best {
        Some((_, middle)) => middle,
        None => (0..loudness.len())
            .rev()
            .min_by(|left, right| loudness[*left].total_cmp(&loudness[*right]))
            .map_or(samples.len(), |block| block * BLOCK + BLOCK / 2),
    }
}
