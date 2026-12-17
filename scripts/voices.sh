#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER='' RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="$PWD/tools/meetings/target"
worker="$CARGO_TARGET_DIR/release/examples/voices"
jobs=${MEETING_JOBS:-4}
if [ "${1:-}" != --score-only ]; then
    CARGO_TARGET_DIR="$PWD/tools/fixtures/target" cargo run --release -j4 --manifest-path tools/fixtures/Cargo.toml -p voice-turns-fixtures -- --cohort
fi
cargo build --release -j4 --manifest-path tools/meetings/Cargo.toml -p voice-turns-meetings --example voices
mkdir -p target/voice-results
"$worker" folds > target/voice-results/folds.txt
if [ "${1:-}" != --score-only ]; then
    "$worker" cohort
    for condition in original normalized quiet loud noise reverb clip combined normalized_quiet normalized_loud normalized_noise normalized_reverb normalized_clip normalized_combined; do
        cut -d' ' -f1 target/voice-results/folds.txt | xargs -P "$jobs" -n1 "$worker" extract "$condition"
    done
fi
RAYON_NUM_THREADS="$jobs" exec "$worker" compare
