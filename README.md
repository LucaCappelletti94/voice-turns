# voice-turns

[![CI](https://github.com/LucaCappelletti94/voice-turns/actions/workflows/ci.yml/badge.svg)](https://github.com/LucaCappelletti94/voice-turns/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2024-934b27)](https://www.rust-lang.org/edition-guide/rust-2024/)

Recognize enrolled speakers and estimate English word times locally. Feed `Engine::enroll`, `Engine::analyze` or `Stream::push` normalized mono `f32` samples at 16 kHz. Call `Stream::finish` for the tail. All intervals are half-open sample offsets from the start of the recording.

`Unknown` means no match, `Ambiguous` means weak evidence or competing speakers, and `Overlap` means the model detected simultaneous voices. A score is cosine similarity, not a probability. Names are estimates and must never authorize actions. Word times can miss boundaries, especially near interruptions. The recognizer does not separate mixed voices.

## Demo

Install the `wasm32-unknown-unknown` Rust target, a nightly toolchain with `rust-src`, `wasm-bindgen-cli` version `0.2.129` and `miniserve`. Run `sh scripts/models.sh` and `sh scripts/demo.sh`, then `miniserve --index index.html --port 8137 --header Cross-Origin-Opener-Policy:same-origin --header Cross-Origin-Embedder-Policy:require-corp dist`. Open `http://localhost:8137` in a browser with `WebAssembly SIMD` and Web Audio support. Without the two headers the engine runs on one thread.

Pushing a `v*` tag deploys the page to Cloudflare Pages once CI passes. Use `HTTPS` for microphone access away from localhost. Add each person's voice alone, then start the microphone. Reload to discard profiles and results.

The chat shows new messages first. Expand a timestamp for word timings and match scores.

The demo uses `Engine::calibrated` with Hamming windows for enrollment and recognition. It weighs cosine similarity, the lead over competing voices, duration, audio quality and recent overlap. `Engine::new` uses the fixed cosine threshold for baseline comparisons.

With the [Tauri mobile prerequisites](https://v2.tauri.app/start/prerequisites/) and `tauri-cli` installed, run `sh scripts/mobile.sh android build --target aarch64 --apk` or `sh scripts/mobile.sh ios build` on a Mac with Xcode signing configured.

The [speaker models](demo/credits.html) run on `Burn Flex`. The page downloads them, and at the first English transcription the 164 MB [Phonon-2](https://huggingface.co/FermionResearch/Phonon-2) archive, from their pinned Hugging Face revisions and checks each SHA-256 digest. Transcription picks the fastest encoder among WebGPU, WebGL2 and the CPU. Pass the archive bytes to `Phonon::load` and the model to `Engine::enable_english` to label timed words with speakers. A stream then also returns English segments, as does `Engine::stream_with_english(true)` without the model, and `Phonon::transcribe` turns each into words on an `Encoder`. The encoder runs on the CPU, on `wgpu` with the `gpu` feature, or on WebGL2 in a browser with the `webgl` feature.

## Public speech tests

Run `cargo run --release --manifest-path tools/fixtures/Cargo.toml`, then `cargo test --release --test speech -- --ignored`. The Rust tool extracts [LibriSpeech dev-clean](https://www.openslr.org/12) recordings by Panayotov et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as mono `WAV` files. Word references come from [LibriSpeech Alignments](https://github.com/CorentinJ/librispeech-alignments).

## Meeting benchmark

Run `sh scripts/meetings.sh > meetings.json` on Linux. The first run streams a 7 GB archive from [OpenSLR 16](https://www.openslr.org/16). The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) by Carletta et al. supplies the [natural meetings](https://groups.inf.ed.ac.uk/ami/corpus/nonscenariomeetings.shtml) and [word annotations](https://groups.inf.ed.ac.uk/ami/download/). Four meetings also use [mixed headsets](https://huggingface.co/datasets/FluidInference/ami-corpus-mirror) for comparison.

Each meeting holds out one participant by rotating through seats. For each other participant, the benchmark tries one solo passage of up to eight seconds from the first ten minutes. It scores minutes 10–15 on a single room microphone and repeats enrollment and scoring on the headset mix for `EN2002`.

Name accuracy covers solo speech by successfully enrolled speakers. Diarization error uses optimal speaker mapping per recording with overlap and no boundary tolerance. `Unknown` forms one cluster, while `Ambiguous` and `Overlap` emit no identity.

Word error uses all speakers in start-time order, retaining fillers and stripping punctuation. Timing errors cover exact word matches. Durations in the raw counters are 16 kHz samples.

Run `sh scripts/turns.sh` to save speaker turns for the native comparisons. The `tools/meetings` examples `diagnose` and `profiles IN1001 IN1014` measure rejection thresholds and enrollment sensitivity.

Run `sh scripts/voices.sh` after `sh scripts/turns.sh` to compare speaker scoring methods and acoustic conditions. It uses a separate LibriSpeech cohort and keeps each AMI speaker in one fold. Run `sh scripts/voices.sh --score-only` to reuse the extracted features and write results under `target/voice-results`.

Run `cargo run --release --manifest-path tools/meetings/Cargo.toml --example voices -- calibrate` to fit the demo coefficients and cutoff on all cached AMI room recordings.

On Linux `x86_64`, run `sh scripts/parakeet.sh` and export the printed `ORT_DYLIB_PATH` for [Parakeet TDT](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx), or run `sh scripts/whisper.sh` for [Whisper](https://huggingface.co/ggerganov/whisper.cpp). Run `cargo run --release --example ami --manifest-path tools/parakeet/Cargo.toml` or the equivalent under `tools/whisper` to score four-second and 28-second updates with one second of context on each side.
