#!/bin/sh
set -eu

repository=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
platform=${1:-}
operation=${2:-build}
if [ "$#" -ge 2 ]; then shift 2; else shift "$#"; fi

case "$platform" in
    android) project=android ;;
    ios)
        project=apple
        if [ "$(uname -s)" != Darwin ]; then
            printf '%s\n' 'iPhone builds require macOS and Xcode.' >&2
            exit 1
        fi
        ;;
    *)
        printf '%s\n' 'Usage: sh scripts/mobile.sh android|ios init|build [Tauri build options]' >&2
        exit 2
        ;;
esac
case "$operation" in
    init|build) ;;
    *)
        printf '%s\n' 'The operation must be init or build.' >&2
        exit 2
        ;;
esac

export CARGO_TARGET_DIR="$repository/demo/src-tauri/target"
export GRADLE_USER_HOME="$CARGO_TARGET_DIR/gradle"
export RUSTC_WRAPPER=
export RUSTC_WORKSPACE_WRAPPER=
cd "$repository/demo"
cargo tauri icon src-tauri/icons/source.svg --output src-tauri/icons
if [ "$operation" = init ] || [ ! -d "src-tauri/gen/$project" ]; then
    cargo tauri "$platform" init --ci --skip-targets-install
fi
if [ "$platform" = android ]; then
    cp src-tauri/MainActivity.kt src-tauri/MicrophonePlugin.kt src-tauri/MicrophoneService.kt \
        src-tauri/gen/android/app/src/main/java/org/voiceturns/demo/
fi
if [ "$operation" = build ]; then
    exec cargo tauri "$platform" build "$@"
fi
