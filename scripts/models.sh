#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
digest() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}
fetch() {
    destination="models/$1"
    case "$3" in
        https://*) source=$3 ;;
        *) source=https://huggingface.co/$3 ;;
    esac
    if [ ! -f "$destination" ] || [ "$(digest "$destination")" != "$2" ]; then
        curl -fsSL --max-time 180 --output "$destination.part" "$source"
        [ "$(digest "$destination.part")" = "$2" ] || { echo "Invalid digest for $1" >&2; exit 1; }
        mv "$destination.part" "$destination"
    fi
}
fetch speaker.onnx 7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068 Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx
fetch segmentation.onnx 057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25 onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx
phonon=FermionResearch/Phonon-2/resolve/3e6ab3a81d73b4d424ff34cc72535deb606378ef
fetch phonon-2.bps.tar.zst 98125795b6dda72f5c6eee9ba33d19815df65dcb18b50a357bf9f73c9935309e "$phonon/phonon-2.bps.tar.zst"
fetch phonon-weights.txt 00624a5043e7ce74029317b024132ca5286116d6fbf3191d226374bc8273789f "$phonon/NOTICE"
fetch phonon-runtime.txt 08348376722ff8e58d06cb75dc23ecb83d40daf5e2741262d4becd51432fffdc https://raw.githubusercontent.com/unvop/phonon-2-web/74e7c7279ae22a8024f1b07485166e1d5f78b866/NOTICE
fetch apache.txt cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 https://www.apache.org/licenses/LICENSE-2.0.txt
