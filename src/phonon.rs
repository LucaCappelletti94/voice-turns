use crate::{Error, SAMPLE_RATE, Segment, Turn, Word, attribution, model_error};
use core::ops::Range;
use phonon_core::{
    Model,
    encoder::{self, PosCache},
    mel::MelFrontend,
    segment, text,
};

/// Silence decoded after a draft's newest sample, so Phonon-2 finishes the words before it as before a pause.
const DRAFT_SILENCE: usize = SAMPLE_RATE / 5;

/// Undecoded audio after a draft's last word that is decoded again, as Phonon-2 can stop after a sentence.
const DRAFT_TAIL: u64 = SAMPLE_RATE as u64 * 3 / 10;

/// Turn speech the undecoded audio after a draft's last word needs before it is decoded again.
const DRAFT_TAIL_SPEECH: u64 = SAMPLE_RATE as u64 / 5;

pub struct Phonon {
    model: Model,
    frontend: MelFrontend,
}

/// Where Phonon-2's encoder runs. Decoding always runs on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    /// `wgpu`, which is WebGPU in a browser and Vulkan, Metal or Direct3D 12 natively.
    Gpu,
    /// WebGL2 in a browser worker.
    WebGl,
}

pub struct Encoder(Device);

enum Device {
    Cpu(PosCache),
    #[cfg(feature = "gpu")]
    Gpu(Box<phonon_gpu::GpuEncoder>),
    #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
    WebGl(Box<phonon_gl::GlEncoder>),
}

impl Encoder {
    pub fn cpu() -> Self {
        Self(Device::Cpu(PosCache::default()))
    }

    /// Uploads the encoder weights to the high-performance GPU adapter.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Encoder`] when no adapter offers the storage the encoder needs.
    #[cfg(feature = "gpu")]
    pub async fn gpu(model: &Phonon) -> Result<Self, Error> {
        phonon_gpu::GpuEncoder::new(&model.model, phonon_gpu::Options::default())
            .await
            .map(|encoder| Self(Device::Gpu(Box::new(encoder))))
            .map_err(|error| Error::Encoder(error.to_string()))
    }

    /// Uploads the encoder weights to WebGL2 textures on an offscreen canvas.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Encoder`] without WebGL2 float render targets.
    #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
    pub fn webgl(model: &Phonon) -> Result<Self, Error> {
        phonon_gl::GlEncoder::new(&model.model)
            .map(|encoder| Self(Device::WebGl(Box::new(encoder))))
            .map_err(Error::Encoder)
    }

    pub fn backend(&self) -> Backend {
        match &self.0 {
            Device::Cpu(_) => Backend::Cpu,
            #[cfg(feature = "gpu")]
            Device::Gpu(_) => Backend::Gpu,
            #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
            Device::WebGl(_) => Backend::WebGl,
        }
    }

    async fn encode(
        &mut self,
        model: &Model,
        features: &[f32],
        frames: usize,
    ) -> Result<(Vec<f32>, usize), Error> {
        match &mut self.0 {
            Device::Cpu(positions) => Ok(encoder::encode(model, positions, features, frames)),
            #[cfg(feature = "gpu")]
            Device::Gpu(encoder) => encoder
                .encode(features, frames)
                .await
                .map_err(|error| Error::Encoder(error.to_string())),
            #[cfg(all(feature = "webgl", target_arch = "wasm32"))]
            Device::WebGl(encoder) => encoder.encode(features, frames).map_err(Error::Encoder),
        }
    }
}

impl Phonon {
    /// Samples of audio that [`Phonon::probe`] encodes.
    pub const PROBE: usize = 4 * SAMPLE_RATE;

    /// Loads the Phonon-2 archive with its embedded vocabulary.
    pub fn load(archive: &[u8]) -> Result<Self, Error> {
        Self::load_with_progress(archive, |_, _| {})
    }

    /// Loads the Phonon-2 archive like [`Phonon::load`], calling `progress` with the bytes of weights read and their total.
    pub fn load_with_progress(
        archive: &[u8],
        mut progress: impl FnMut(u64, u64),
    ) -> Result<Self, Error> {
        let model = Model::load(archive, None, &mut |_, done, total| progress(done, total))
            .map_err(model_error)?;
        Ok(Self {
            model,
            frontend: MelFrontend::new(),
        })
    }

    /// Transcribes an English segment into recording-relative words labeled with its turns, from its `from` sample on.
    /// A draft keeps only the words some turn covers, and a final segment labels the rest unknown.
    /// A draft is decoded with silence after its newest sample and keeps no word that starts in that silence.
    /// A draft decodes the audio after its last word again while three tenths of a second of it remain with a fifth of a second of turn speech.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Encoder`] when a GPU encoder fails. The CPU encoder never fails.
    pub async fn transcribe(
        &self,
        segment: &Segment,
        encoder: &mut Encoder,
    ) -> Result<Vec<Word>, Error> {
        let samples = segment.samples.as_slice();
        if segment::is_silent(samples) {
            return Ok(Vec::new());
        }
        let silence = if segment.draft { DRAFT_SILENCE } else { 0 };
        let end = segment.start + samples.len() as u64;
        let mut begin = segment.start;
        let mut words = Vec::new();
        loop {
            let decoded = self
                .decode(
                    &samples[(begin - segment.start) as usize..],
                    begin,
                    silence,
                    &segment.turns,
                    encoder,
                )
                .await?;
            let Some(last) = decoded.last().map(|word| word.end) else {
                break;
            };
            words.extend(decoded);
            let speech: u64 = segment
                .turns
                .iter()
                .map(|turn| turn.end.min(end).saturating_sub(turn.start.max(last)))
                .sum();
            if !segment.draft || end - last < DRAFT_TAIL || speech < DRAFT_TAIL_SPEECH {
                break;
            }
            begin = last;
        }
        words.retain(|word| {
            word.start >= segment.from
                && (!segment.draft
                    || segment
                        .turns
                        .iter()
                        .any(|turn| turn.start < word.end && word.start < turn.end))
        });
        Ok(words)
    }

    /// Decodes `samples` followed by `silence` zeros into words timed from `start`, none starting in the silence.
    async fn decode(
        &self,
        samples: &[f32],
        start: u64,
        silence: usize,
        turns: &[Turn],
        encoder: &mut Encoder,
    ) -> Result<Vec<Word>, Error> {
        let padded: Vec<f32>;
        let input = if silence == 0 {
            samples
        } else {
            padded = samples
                .iter()
                .copied()
                .chain(core::iter::repeat_n(0.0, silence))
                .collect();
            padded.as_slice()
        };
        let features = self.frontend.compute(input);
        let (encoded, steps) = encoder
            .encode(&self.model, &features, MelFrontend::frames(input.len()))
            .await?;
        let tokens = self.model.dec.greedy(&encoded, steps, None);
        let pieces = text::pieces(&self.model.vocab, &tokens);
        let mut words = text::words(&pieces, 0.0, None);
        words.retain(|word| sample(word.start) < samples.len() as u64);
        let mut words = words.into_iter().peekable();
        let window = start..start + samples.len() as u64;
        let mut output = Vec::with_capacity(words.len());
        while let Some(word) = words.next() {
            let next = words.peek().map(|next| start + sample(next.start));
            output.push(timed_word(word, window.clone(), next, turns));
        }
        Ok(output)
    }

    /// Transcribes on the chosen encoder, replacing a failed GPU encoder with the CPU encoder for good.
    /// Returns the words and whether the encoder moved to the CPU.
    ///
    /// # Errors
    ///
    /// Returns the error of a CPU encoder, which only fails on samples too long for a segment.
    pub async fn transcribe_or_fall_back(
        &self,
        segment: &Segment,
        encoder: &mut Encoder,
    ) -> Result<(Vec<Word>, bool), Error> {
        match self.transcribe(segment, encoder).await {
            Ok(words) => Ok((words, false)),
            Err(_) if encoder.backend() != Backend::Cpu => {
                *encoder = Encoder::cpu();
                Ok((self.transcribe(segment, encoder).await?, true))
            }
            Err(error) => Err(error),
        }
    }

    /// Encodes [`Phonon::PROBE`] samples of deterministic noise at speech level, so callers can time an encoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Encoder`] when a GPU encoder fails.
    pub async fn probe(&self, encoder: &mut Encoder) -> Result<(), Error> {
        let mut state = 12_345_u32;
        let noise: Vec<f32> = (0..Self::PROBE)
            .map(|index| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 8) as f32 / 16_777_216.0 - 0.5)
                    * 0.1
                    * (1.0 + (index as f32 / 800.0).sin())
            })
            .collect();
        let features = self.frontend.compute(&noise);
        encoder
            .encode(&self.model, &features, MelFrontend::frames(noise.len()))
            .await
            .map(drop)
    }
}

fn sample(seconds: f64) -> u64 {
    (seconds * SAMPLE_RATE as f64).round() as u64
}

fn timed_word(word: text::Timed, window: Range<u64>, next: Option<u64>, turns: &[Turn]) -> Word {
    let start = (window.start + sample(word.start)).min(window.end - 1);
    let mut end = (window.start + sample(word.end)).clamp(start + 1, window.end);
    // A decoder token can finish before the last sound of a word preceding a pause.
    if let Some(turn) = turns
        .iter()
        .find(|turn| turn.start <= start && end < turn.end && turn.end < next.unwrap_or(window.end))
    {
        end = turn.end;
    }
    Word {
        start,
        end,
        text: word.text,
        speaker: attribution(turns, start, end),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Speaker;

    #[test]
    fn zero_duration_and_padded_words_stay_inside_the_last_turn() {
        let turns = [Turn {
            start: 1280,
            end: 2000,
            speaker: Speaker::Known("Alice".into()),
            score: None,
        }];
        for (seconds, expected) in [(0.08, (1280, 1281)), (0.16, (1999, 2000))] {
            let word = timed_word(
                text::Timed {
                    text: "Yes.".into(),
                    start: seconds,
                    end: seconds,
                },
                0..2000,
                None,
                &turns,
            );
            assert_eq!((word.start, word.end), expected);
            assert_eq!(word.speaker, turns[0].speaker);
        }
    }
}
