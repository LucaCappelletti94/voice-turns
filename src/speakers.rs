use crate::{
    Error, SAMPLE_RATE, Speaker, Turn, best, model_error, resnet::ResNet,
    segmentation::Segmentation, speaker_features, weights::Weights,
};
use calibration::{Evidence, MIN_MARGIN, OverlapHistory, best_match, cosine};
use core::ops::Range;
use kaldi_fbank::WindowType;

#[cfg(feature = "benchmark")]
pub mod benchmark;
pub mod calibration;
mod quality;

#[derive(Clone, Copy)]
pub(super) enum Scoring {
    Cosine,
    Calibrated,
}

impl Scoring {
    fn window(self) -> WindowType {
        match self {
            Self::Cosine => WindowType::Povey,
            Self::Calibrated => WindowType::Hamming,
        }
    }

    fn similarity(self, left: &[f32], right: &[f32]) -> f32 {
        match self {
            Self::Cosine => left
                .iter()
                .zip(right)
                .map(|(left, right)| left * right)
                .sum(),
            Self::Calibrated => cosine(left, right),
        }
    }
}

struct Profile {
    name: String,
    vector: Vec<f32>,
}

struct Region {
    start: usize,
    end: usize,
    class: usize,
}

/// Who a draft guessed for a region, in recording samples, reused while the region stays under twice that length.
#[derive(Clone)]
pub(super) struct Guess {
    start: u64,
    end: u64,
    class: usize,
    recent: bool,
    speaker: Speaker,
    score: Option<f32>,
}

/// How far a region's start may move between drafts and keep its guess, about six segmentation frames.
const SHIFT: u64 = SAMPLE_RATE as u64 / 10;

pub(super) struct Recognizer {
    speaker: ResNet,
    segmentation: Segmentation,
    profiles: Vec<Profile>,
    scoring: Scoring,
}

impl Recognizer {
    pub fn new(speaker: Vec<u8>, segmentation: Vec<u8>, scoring: Scoring) -> Result<Self, Error> {
        Ok(Self {
            speaker: ResNet::load(Weights::load(speaker)?)?,
            segmentation: Segmentation::load(Weights::load(segmentation)?)?,
            profiles: Vec::new(),
            scoring,
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.profiles.iter().map(|profile| profile.name.as_str())
    }

    pub fn forget(&mut self) {
        self.profiles.clear();
    }

    /// Drops the profile named `name`, returning whether one was.
    pub fn forget_voice(&mut self, name: &str) -> bool {
        let before = self.profiles.len();
        self.profiles.retain(|profile| profile.name != name);
        self.profiles.len() < before
    }

    pub fn enroll(&mut self, name: &str, samples: &[f32]) -> Result<(), Error> {
        let name = name.trim();
        if name.is_empty()
            || self
                .names()
                .chain(["Unknown", "Ambiguous", "Overlap"])
                .any(|existing| existing.eq_ignore_ascii_case(name))
        {
            return Err(Error::Name);
        }
        let speech = self.enrollment(samples)?;
        let vector = self.embedding(&speech, self.scoring.window())?;
        self.profiles.push(Profile {
            name: name.into(),
            vector,
        });
        Ok(())
    }

    fn enrollment(&self, samples: &[f32]) -> Result<Vec<f32>, Error> {
        if !(2 * SAMPLE_RATE..=10 * SAMPLE_RATE).contains(&samples.len()) {
            return Err(Error::Enrollment);
        }
        if !samples.iter().all(|sample| sample.is_finite()) {
            return Err(Error::Audio);
        }
        let regions = self.regions(samples)?;
        let first = regions.first().ok_or(Error::Enrollment)?;
        if first.class > 3 || regions.iter().any(|region| region.class != first.class) {
            return Err(Error::Enrollment);
        }
        let speech: Vec<_> = regions
            .iter()
            .flat_map(|region| samples[region.start..region.end].iter().copied())
            .collect();
        if speech.len() < 2 * SAMPLE_RATE {
            return Err(Error::Enrollment);
        }
        Ok(speech)
    }

    fn regions(&self, samples: &[f32]) -> Result<Vec<Region>, Error> {
        if samples.len() < 1600 || samples.iter().all(|sample| *sample == 0.0) {
            return Ok(Vec::new());
        }
        let logits = self.segmentation.forward(samples)?;
        let mut regions = Vec::new();
        let mut previous = 0;
        let mut start = 0;
        for (frame, scores) in logits.as_chunks::<7>().0.iter().enumerate() {
            let class = best(scores);
            if class != previous {
                // Midpoint between adjacent SincNet receptive fields.
                let boundary = if frame == 0 { 0 } else { frame * 270 + 360 };
                if previous != 0 {
                    regions.push(Region {
                        start,
                        end: boundary.min(samples.len()),
                        class: previous,
                    });
                }
                start = boundary.min(samples.len());
                previous = class;
            }
        }
        if previous != 0 && start < samples.len() {
            regions.push(Region {
                start,
                end: samples.len(),
                class: previous,
            });
        }
        Ok(regions)
    }

    fn embedding(&self, samples: &[f32], window: WindowType) -> Result<Vec<f32>, Error> {
        let filter = speaker_features(samples, window);
        let frames = filter.num_frames_ready();
        let size = u16::try_from(frames).map_err(model_error)?;
        let count = f32::from(size);
        let mut means = [0.0; 80];
        for frame in 0..frames {
            for (mean, value) in means.iter_mut().zip(filter.get_frame(frame)) {
                *mean += value;
            }
        }
        means.iter_mut().for_each(|mean| *mean /= count);
        let mut input = Vec::with_capacity(usize::from(size) * 80);
        for frame in 0..frames {
            input.extend(
                filter
                    .get_frame(frame)
                    .iter()
                    .zip(&means)
                    .map(|(value, mean)| value - mean),
            );
        }
        let mut vector = self.speaker.forward(input)?;
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err(Error::Model("Invalid voice embedding".into()));
        }
        vector.iter_mut().for_each(|value| *value /= norm);
        Ok(vector)
    }

    fn identify(&self, samples: &[f32], overlap: bool) -> Result<(Speaker, Option<f32>), Error> {
        if self.profiles.is_empty() {
            return Ok((Speaker::Unknown, None));
        }
        if samples.len() < SAMPLE_RATE * 3 / 4 {
            return Ok((Speaker::Ambiguous, None));
        }
        let vector = self.embedding(samples, self.scoring.window())?;
        let scores = self
            .profiles
            .iter()
            .map(|profile| self.scoring.similarity(&profile.vector, &vector));
        let (winner, best, margin) = best_match(scores).expect("nonempty profiles");
        let accepted = match self.scoring {
            Scoring::Cosine => best >= 0.35,
            Scoring::Calibrated => Evidence {
                score: best,
                margin,
                seconds: samples.len() as f32 / SAMPLE_RATE as f32,
                quality: quality::quality(samples),
                overlap,
            }
            .accepted(),
        };
        let speaker = if !accepted {
            Speaker::Unknown
        } else if margin.is_some_and(|lead| lead < MIN_MARGIN) {
            Speaker::Ambiguous
        } else {
            Speaker::Known(self.profiles[winner].name.clone())
        };
        Ok((speaker, Some(best)))
    }

    pub fn turns(
        &self,
        samples: &[f32],
        offset: u64,
        core: Range<u64>,
        history: &mut OverlapHistory,
    ) -> Result<Vec<Turn>, Error> {
        self.label(samples, offset, core, history, |speech, _, _, recent| {
            self.identify(speech, recent)
        })
    }

    /// Guesses turns like [`Recognizer::turns`], reusing the `guesses` of the previous draft and replacing them with this draft's.
    pub fn guess(
        &self,
        samples: &[f32],
        offset: u64,
        core: Range<u64>,
        history: &mut OverlapHistory,
        guesses: &mut Vec<Guess>,
    ) -> Result<Vec<Turn>, Error> {
        let previous = core::mem::take(guesses);
        self.label(
            samples,
            offset,
            core,
            history,
            |speech, span, class, recent| {
                let guess = match previous.iter().find(|guess| {
                    guess.class == class
                        && guess.recent == recent
                        && guess.start.abs_diff(span.start) <= SHIFT
                        && span.end - span.start <= 2 * (guess.end - guess.start)
                }) {
                    Some(guess) => guess.clone(),
                    None => {
                        let (speaker, score) = self.identify(speech, recent)?;
                        Guess {
                            start: span.start,
                            end: span.end,
                            class,
                            recent,
                            speaker,
                            score,
                        }
                    }
                };
                let labeled = (guess.speaker.clone(), guess.score);
                guesses.push(guess);
                Ok(labeled)
            },
        )
    }

    /// Splits `samples`, which start at `offset` in the recording, into turns and labels each solo region with `identify`,
    /// which takes its samples, its recording span, its class and whether an overlap just ended.
    fn label(
        &self,
        samples: &[f32],
        offset: u64,
        core: Range<u64>,
        history: &mut OverlapHistory,
        mut identify: impl FnMut(
            &[f32],
            Range<u64>,
            usize,
            bool,
        ) -> Result<(Speaker, Option<f32>), Error>,
    ) -> Result<Vec<Turn>, Error> {
        self.regions(samples)?
            .into_iter()
            .map(|region| {
                let start = u64::try_from(region.start).map_err(model_error)?;
                let end = u64::try_from(region.end).map_err(model_error)?;
                let visible = offset + start.max(core.start)..offset + end.min(core.end);
                let recent = history.observe(visible, region.class > 3);
                let (speaker, score) = if region.class > 3 {
                    (Speaker::Overlap, None)
                } else {
                    identify(
                        &samples[region.start..region.end],
                        offset + start..offset + end,
                        region.class,
                        recent,
                    )?
                };
                Ok(Turn {
                    start,
                    end,
                    speaker,
                    score,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::calibration::{Evidence, OverlapHistory};

    #[test]
    fn only_finalized_overlap_affects_a_borderline_match_for_a_quarter_second() {
        let mut history = OverlapHistory::default();
        let accepted = |recent| {
            Evidence {
                score: 0.4,
                margin: None,
                seconds: 2.0,
                quality: 0.8,
                overlap: recent,
            }
            .accepted()
        };
        assert!(accepted(history.observe(0..32_000, false)));
        history.observe(60_000..64_000, true);
        history.observe(70_000..70_000, true);
        assert!(!accepted(history.observe(64_000..65_000, false)));
        assert!(!accepted(history.observe(68_000..68_001, false)));
        assert!(accepted(history.observe(68_001..90_000, false)));
        assert!(accepted(
            OverlapHistory::default().observe(0..32_000, false)
        ));
    }
}
