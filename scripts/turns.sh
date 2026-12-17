#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/tools/meetings/target" RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER=''
export RAYON_NUM_THREADS=1
cargo build --release --manifest-path tools/meetings/Cargo.toml -p voice-turns-meetings --bin voice-turns-meetings -j4
awk -F '[ .]+' '/Array1-01/ { print $2 }' tools/meetings/recordings.sha256 |
    xargs -n1 -P "${MEETING_JOBS:-4}" "$CARGO_TARGET_DIR/release/voice-turns-meetings" --turns
