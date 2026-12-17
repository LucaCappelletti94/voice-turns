use crate::{Engine, Error, SAMPLE_RATE};
use kaldi_fbank::WindowType;

pub use super::calibration;
pub use super::quality::{quality, root_mean_square};
pub use crate::english::English;
pub use crate::stream::{CONTEXT, STEP};

#[derive(Clone, Copy)]
pub enum Window {
    Povey,
    Hamming,
}

pub fn enrollment(engine: &Engine, samples: &[f32]) -> Result<Vec<f32>, Error> {
    engine.recognizer.enrollment(samples)
}

pub fn regions(
    engine: &Engine,
    samples: &[f32],
) -> Result<impl Iterator<Item = (std::ops::Range<usize>, bool)> + use<>, Error> {
    Ok(engine
        .recognizer
        .regions(samples)?
        .into_iter()
        .map(|region| (region.start..region.end, region.class > 3)))
}

pub fn embedding(engine: &Engine, samples: &[f32], window: Window) -> Result<Vec<f32>, Error> {
    if samples.len() < SAMPLE_RATE * 3 / 4 {
        return Err(Error::Audio);
    }
    engine.recognizer.embedding(
        samples,
        match window {
            Window::Povey => WindowType::Povey,
            Window::Hamming => WindowType::Hamming,
        },
    )
}
