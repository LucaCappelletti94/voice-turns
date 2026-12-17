use crate::{Error, Speaker, Word, best, conformer::Conformer, model_error, weights::Weights};
use kaldi_fbank::{CenterPadMode, FbankOptions, OnlineFbank, WindowType};

pub struct English {
    model: Conformer,
    tokens: Vec<String>,
}

impl English {
    pub fn load(weights: Vec<u8>, vocabulary: &str) -> Result<Self, Error> {
        let mut tokens = Vec::new();
        for line in vocabulary.lines() {
            let Some((token, index)) = line.split_once(' ') else {
                return Err(Error::Model("Invalid token line".into()));
            };
            if index.parse::<usize>().ok() != Some(tokens.len()) {
                return Err(Error::Model("Unexpected token index".into()));
            }
            tokens.push(token.to_owned());
        }
        if tokens.len() != 1025 || tokens[1024] != "<blk>" {
            return Err(Error::Model(
                "Expected an English Conformer vocabulary".into(),
            ));
        }
        let model = Conformer::load(Weights::load(weights)?)?;
        Ok(Self { model, tokens })
    }

    pub fn features(samples: &[f32]) -> Result<Vec<f32>, Error> {
        let mut options = FbankOptions::whisper(80);
        options.frame_opts.window_type = WindowType::Hanning;
        options.frame_opts.round_to_power_of_two = true;
        options.frame_opts.center_pad_mode = CenterPadMode::Constant;
        let mut filter = OnlineFbank::new(options);
        let mut previous = 0.0;
        for chunk in samples.chunks(1024) {
            let mut emphasized = [0.0; 1024];
            for (output, sample) in emphasized.iter_mut().zip(chunk) {
                *output = sample - 0.97 * previous;
                previous = *sample;
            }
            filter.accept_waveform(16000.0, &emphasized[..chunk.len()]);
        }
        filter.input_finished();
        let frames = filter.num_frames_ready();
        let size = u16::try_from(frames).map_err(model_error)?;
        let count = f32::from(size);
        let mut values = Vec::with_capacity(usize::from(size) * 80);
        for band in 0..80 {
            let start = values.len();
            values.extend(
                (0..frames).map(|frame| (filter.get_frame(frame)[band] + 2.0_f32.powi(-24)).ln()),
            );
            let row = &mut values[start..];
            let mean = row.iter().sum::<f32>() / count;
            let deviation = (row.iter().map(|value| (value - mean).powi(2)).sum::<f32>()
                / (count - 1.0))
                .sqrt();
            for value in row {
                *value = (*value - mean) / (deviation + 1e-5);
            }
        }
        Ok(values)
    }

    pub fn log_probs(&self, features: &[f32]) -> Result<Vec<f32>, Error> {
        self.model.forward(features.to_vec())
    }

    pub fn greedy(&self, logits: &[f32], duration: u64) -> Vec<Word> {
        let labels = logits.as_chunks::<1025>().0.iter().map(|frame| best(frame));
        decode(&self.tokens, labels, duration)
    }

    pub fn aligned_words(&self, labels: &[usize], duration: u64) -> Vec<Word> {
        decode(&self.tokens, labels.iter().copied(), duration)
    }
}

fn decode(tokens: &[String], labels: impl Iterator<Item = usize>, duration: u64) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut previous = 1024;
    for (start, label) in (0..duration).step_by(640).zip(labels) {
        let repeated = label == previous;
        previous = label;
        if label == 1024 || label == 0 {
            continue;
        }
        let piece = &tokens[label];
        if !repeated && (piece.starts_with('▁') || words.is_empty()) {
            words.push(Word {
                start,
                end: start,
                text: String::new(),
                speaker: Speaker::Unknown,
            });
        }
        if let Some(word) = words.last_mut() {
            if !repeated {
                word.text.push_str(piece.trim_start_matches('▁'));
            }
            word.end = (start + 640).min(duration);
        }
    }
    words.retain(|word| !word.text.is_empty());
    words
}
