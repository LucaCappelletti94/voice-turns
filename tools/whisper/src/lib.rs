#![forbid(unsafe_code)]

use voice_turns::{Speaker, Word};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

pub struct Recognizer {
    state: WhisperState,
    end_token: i32,
}

impl Recognizer {
    pub fn load(directory: &std::path::Path) -> anyhow::Result<Self> {
        Self::load_file(&directory.join("ggml-small.en.bin"))
    }

    pub fn load_file(path: &std::path::Path) -> anyhow::Result<Self> {
        whisper_rs::install_logging_hooks();
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(cfg!(feature = "cuda"));
        let context = WhisperContext::new_with_params(path, parameters)?;
        Ok(Self {
            state: context.create_state()?,
            end_token: context.token_eot(),
        })
    }

    pub fn recognize(&mut self, audio: &[f32]) -> anyhow::Result<Vec<Word>> {
        let mut parameters = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        parameters.set_n_threads(4);
        parameters.set_language(Some("en"));
        parameters.set_no_context(true);
        parameters.set_token_timestamps(true);
        parameters.set_temperature(0.0);
        parameters.set_temperature_inc(0.0);
        parameters.set_no_speech_thold(1.0);
        parameters.set_print_special(false);
        parameters.set_print_progress(false);
        parameters.set_print_realtime(false);
        parameters.set_print_timestamps(false);
        self.state.full(parameters, audio)?;
        let mut words = Words::default();
        let samples = u64::try_from(audio.len())?;
        for segment in self.state.as_iter() {
            for index in 0..segment.n_tokens() {
                let token = segment.get_token(index).expect("token index is in bounds");
                if token.token_id() >= self.end_token {
                    continue;
                }
                let data = token.token_data();
                let start = u64::try_from(data.t0.max(0))?
                    .saturating_mul(160)
                    .min(samples.saturating_sub(1));
                let end = u64::try_from(data.t1.max(0))?
                    .saturating_mul(160)
                    .min(samples);
                words.push(token.to_bytes()?, start, end)?;
            }
            words.flush()?;
        }
        words.finish()
    }
}

#[derive(Default)]
struct Words {
    words: Vec<Word>,
    pending: Vec<u8>,
    start: u64,
    end: u64,
}

impl Words {
    fn push(&mut self, bytes: &[u8], start: u64, end: u64) -> anyhow::Result<()> {
        for &byte in bytes {
            if byte.is_ascii_whitespace() {
                self.flush()?;
            } else {
                if self.pending.is_empty() {
                    self.start = start.max(self.words.last().map_or(0, |word| word.start));
                    self.end = self.start + 1;
                }
                self.pending.push(byte);
                self.end = self.end.max(end);
            }
        }
        Ok(())
    }

    fn finish(mut self) -> anyhow::Result<Vec<Word>> {
        self.flush()?;
        Ok(self.words)
    }

    fn flush(&mut self) -> anyhow::Result<()> {
        if !self.pending.is_empty() {
            self.words.push(Word {
                start: self.start,
                end: self.end,
                text: String::from_utf8(std::mem::take(&mut self.pending))?,
                speaker: Speaker::Unknown,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_zero_duration_emissions() -> anyhow::Result<()> {
        let mut words = Words::default();
        words.push(b" hello", 100, 100)?;
        let words = words.finish()?;
        assert_eq!((words[0].start, words[0].end), (100, 101));
        Ok(())
    }

    #[test]
    fn joins_subwords_punctuation_and_split_utf8() -> anyhow::Result<()> {
        let mut words = Words::default();
        words.push(b" Hello", 160, 800)?;
        words.push(b",", 800, 900)?;
        words.push(b" caf\xc3", 1000, 1300)?;
        words.push(b"\xa9", 1300, 1500)?;
        words.push(b"! next word", 1500, 1800)?;
        let words = words.finish()?;
        assert_eq!(
            words
                .iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>(),
            ["Hello,", "café!", "next", "word"]
        );
        assert_eq!((words[0].start, words[0].end), (160, 900));
        assert_eq!((words[1].start, words[1].end), (1000, 1800));
        Ok(())
    }
}
