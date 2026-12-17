#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/whisper
digest() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}
fetch() {
    destination="models/whisper/$1"
    if [ ! -f "$destination" ] || [ "$(digest "$destination")" != "$2" ]; then
        curl -fsSL --max-time 900 --output "$destination.part" "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/$1"
        [ "$(digest "$destination.part")" = "$2" ] || { echo "Invalid digest for $1" >&2; exit 1; }
        mv "$destination.part" "$destination"
    fi
}
fetch ggml-small.en.bin c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d
if [ "${1:-}" = --large ]; then
    fetch ggml-large-v3-turbo.bin 1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69
    fetch ggml-large-v3.bin 64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2
fi
