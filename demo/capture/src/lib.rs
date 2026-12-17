use speexdsp_resampler::State;
use voice_turns_protocol::{BATCH, RATE};

/// Device samples a capture callback delivers at a time in the browser.
pub const BLOCK: usize = 2048;

#[derive(Debug, thiserror::Error)]
#[error("This device cannot provide 16 kHz audio.")]
pub struct RateError;

impl From<RateError> for voice_turns_protocol::Failure {
    fn from(error: RateError) -> Self {
        Self::Input(error.to_string())
    }
}

/// Resamples device audio to 16 kHz mono up to a sample limit.
pub struct Capture {
    converter: Option<State>,
    rate: usize,
    remaining: usize,
    pub samples: Vec<f32>,
}

impl Capture {
    pub fn new(rate: usize, limit: usize) -> Result<Self, RateError> {
        let converter = if rate == RATE {
            None
        } else {
            let mut converter = State::new(1, rate, RATE, 5).map_err(|_| RateError)?;
            converter.skip_zeros();
            Some(converter)
        };
        Ok(Self {
            converter,
            rate,
            remaining: limit,
            samples: Vec::with_capacity(BATCH + (BLOCK * RATE).div_ceil(rate)),
        })
    }

    pub fn queue_capacity(&self) -> usize {
        // The sender reserves one additional slot.
        self.rate * 10 / BLOCK - 1
    }

    pub fn full(&self) -> bool {
        self.remaining == 0
    }

    pub fn push(&mut self, input: &[f32]) -> Result<(), RateError> {
        if self.full() {
            return Ok(());
        }
        let length = self.samples.len();
        if let Some(converter) = &mut self.converter {
            let capacity = (input.len() * RATE).div_ceil(self.rate);
            self.samples.resize(length + capacity, 0.0);
            let (consumed, written) = converter
                .process_float(0, input, &mut self.samples[length..])
                .map_err(|_| RateError)?;
            if consumed != input.len() {
                return Err(RateError);
            }
            self.samples.truncate(length + written.min(self.remaining));
        } else {
            self.samples
                .extend_from_slice(&input[..input.len().min(self.remaining)]);
        }
        self.remaining -= self.samples.len() - length;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<f32>, RateError> {
        if let Some(converter) = &self.converter
            && !self.full()
        {
            self.push(&vec![0.0; converter.get_input_latency()])?;
        }
        Ok(self.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn speech_keeps_pitch_duration_and_tail_across_device_blocks() {
        for rate in [8_000, 16_000, 44_100, 48_000, 96_000] {
            let tone = |index: usize, rate: usize| (TAU * 440.0 * index as f32 / rate as f32).sin();
            let signal: Vec<_> = (0..rate).map(|index| tone(index, rate)).collect();
            let mut capture = Capture::new(rate, 2 * RATE).unwrap();
            for block in signal.chunks(BLOCK) {
                capture.push(block).unwrap();
            }
            let samples = capture.finish().unwrap();
            assert_eq!(samples.len(), RATE);
            for (index, sample) in samples.iter().enumerate().take(RATE - 4).skip(4) {
                assert!(
                    (sample - tone(index, RATE)).abs() < 0.02,
                    "{rate} Hz at {index}"
                );
            }
        }
    }

    #[test]
    fn out_of_band_audio_does_not_alias_into_speech() {
        let mut capture = Capture::new(48_000, RATE).unwrap();
        let signal: Vec<_> = (0..48_000)
            .map(|index| (TAU * 12_000.0 * index as f32 / 48_000.0).sin())
            .collect();
        for block in signal.chunks(BLOCK) {
            capture.push(block).unwrap();
        }
        let samples = capture.finish().unwrap();
        assert!(
            samples[100..RATE - 100]
                .iter()
                .all(|sample| sample.abs() < 0.01)
        );
    }

    #[test]
    fn draining_a_busy_microphone_respects_the_total_capture_limit() {
        let mut capture = Capture::new(44_100, 2 * RATE).unwrap();
        let block = [0.25; BLOCK];
        for _ in 0..24 {
            capture.push(&block).unwrap();
        }
        let sent = capture.samples.len();
        capture.samples.clear();
        for _ in 0..24 {
            capture.push(&block).unwrap();
        }
        assert!(capture.full());
        assert_eq!(sent + capture.finish().unwrap().len(), 2 * RATE);
    }
}
