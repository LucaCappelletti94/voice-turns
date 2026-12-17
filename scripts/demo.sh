#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER=''
unset CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_TARGET RUSTFLAGS
mkdir -p dist/models
rm -f dist/models/english.onnx dist/models/tokens.txt
for file in speaker.onnx segmentation.onnx phonon-2.bps.tar.zst phonon-weights.txt phonon-runtime.txt apache.txt; do
    cp "models/$file" "dist/models/$file"
done
bindgen() {
    wasm-bindgen --target web --no-typescript --out-dir "$2" --out-name "$3" "$1"
}
web="$PWD/demo/web/target"
RUSTFLAGS='-C target-feature=+simd128' CARGO_TARGET_DIR="$web" \
    cargo build --manifest-path demo/web/Cargo.toml --release --target wasm32-unknown-unknown -j 6
bindgen "$web/wasm32-unknown-unknown/release/voice_turns_web.wasm" dist app
shared='-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296'
shared="$shared -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
rm -rf dist/engine
for variant in single single-relaxed threads threads-relaxed; do
    features=+simd128
    case "$variant" in *-relaxed) features="$features,+relaxed-simd" ;; esac
    target="$PWD/demo/engine/target/$variant"
    case "$variant" in
        threads*)
            RUSTFLAGS="-C target-feature=$features,+atomics,+bulk-memory,+mutable-globals $shared" CARGO_TARGET_DIR="$target" \
                cargo +nightly build -Z build-std=panic_abort,std --manifest-path demo/engine/Cargo.toml \
                --release --target wasm32-unknown-unknown --features threads -j 6
            ;;
        *)
            RUSTFLAGS="-C target-feature=$features" CARGO_TARGET_DIR="$target" \
                cargo build --manifest-path demo/engine/Cargo.toml --release --target wasm32-unknown-unknown -j 6
            ;;
    esac
    bindgen "$target/wasm32-unknown-unknown/release/voice_turns_engine.wasm" "dist/engine/$variant" engine
done
printf '%s\n' 'import init from "./app.js"; await init();' >dist/start.js
cp demo/web/index.html demo/web/style.css demo/web/worker.js demo/web/_headers demo/credits.html dist/
