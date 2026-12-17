#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER=''
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export NEMO_REFERENCE_TENSORS="$PWD/target/english-reference"
mkdir -p target/english fixtures/edacc "$NEMO_REFERENCE_TENSORS"
fetch() {
    if [ ! -f "$1" ]; then
        curl -fsSL --max-time 900 -o "$1.part" "$3"
        echo "$2  $1.part" | sha256sum -c - >&2
        mv "$1.part" "$1"
    else
        echo "$2  $1" | sha256sum -c - >&2
    fi
}
source=https://huggingface.co/datasets/edinburghcstr/edacc/resolve/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66/data
while read -r digest file; do
    fetch "fixtures/edacc/$file" "$digest" "$source/$file"
done < tools/meetings/edacc.sha256
fetch target/english.nemo f9af79844c7160b3668f373cd62dbf28b69df0e2e441c3b5e0f20159dd8c7088 https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/e5b9941cc1b0b8a08c29b31a111c674f3040a80f/stt_en_conformer_ctc_small.nemo
tar -xOf target/english.nemo ./model_weights.ckpt > "$NEMO_REFERENCE_TENSORS/model.ckpt"
unzip -p "$NEMO_REFERENCE_TENSORS/model.ckpt" archive/data/0 > "$NEMO_REFERENCE_TENSORS/window.f32"
unzip -p "$NEMO_REFERENCE_TENSORS/model.ckpt" archive/data/1 > "$NEMO_REFERENCE_TENSORS/mel.f32"
rm "$NEMO_REFERENCE_TENSORS/model.ckpt"
sh scripts/models.sh
conformer=https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small/resolve/808a1d9d688b060b008b4fb50817e0b1cb51e572
fetch models/english.onnx 441328b21c76594232602e7bb10aad195809502093b39b16ebeba06ef86e0b17 "$conformer/model.onnx"
fetch models/tokens.txt 1adce7866285e6a4aac6208b120d5b8e4302b7cae5f2ae541c343097773fd988 "$conformer/tokens.txt"
sh scripts/whisper.sh --large
sh scripts/parakeet.sh
export ORT_DYLIB_PATH="$PWD/models/parakeet/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0"
run() {
    package=$1
    example=$2
    shift 2
    CARGO_TARGET_DIR="$PWD/tools/$package/target" cargo run --release -j4 --manifest-path "tools/$package/Cargo.toml" -p "voice-turns-$package" --example "$example" "$@"
}
export CARGO_TARGET_DIR="$PWD/tools/meetings/target"
cargo test --release -j4 --manifest-path tools/meetings/Cargo.toml -p voice-turns-meetings --example english matches_checkpoint_tensors -- --ignored
run meetings edacc
cargo build --release -j4 --manifest-path tools/meetings/Cargo.toml -p voice-turns-meetings --example english
"$CARGO_TARGET_DIR/release/examples/english" > target/english/conformer.jsonl 2> target/english/features.jsonl
run parakeet english > target/english/parakeet.jsonl
run whisper english "$@" > target/english/whisper.jsonl
run meetings english_results > target/english/recognition.csv
