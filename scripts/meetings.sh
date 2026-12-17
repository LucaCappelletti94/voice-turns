#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh scripts/models.sh
mkdir -p fixtures/ami
(
    cd fixtures/ami
    fetch() {
        if [ ! -f "$1" ]; then
            curl -fsSL --max-time 240 -o "$1.part" "$2/$1"
            mv "$1.part" "$1"
        fi
    }
    archive=ami_public_manual_1.6.2.zip
    fetch "$archive" https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations
    echo "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d  $archive" | sha256sum -c - >&2
    unzip -qo "$archive" 'words/[EI]N*.words.xml' corpusResources/meetings.xml
    mirror=https://huggingface.co/datasets/FluidInference/ami-corpus-mirror/resolve/722d8891643e1e4dc62cfd0d198fa05a1646c3cc/sdm
    checksums=../../tools/meetings/recordings.sha256
    while read -r digest recording; do
        case "$recording" in
            *.Mix-Headset.wav) fetch "$recording" "$mirror" ;;
            *.Array1-01.wav)
                if [ ! -f "$recording" ]; then
                    curl -fsSL --max-time 3600 https://openslr.elda.org/resources/16/Array1-01.tar.gz |
                        tar -xzf - --strip-components=2 --wildcards '[EI]N*Array1-01.wav'
                fi ;;
        esac
        echo "$digest  $recording" | sha256sum -c - >&2
    done < "$checksums"
)
export CARGO_TARGET_DIR="$PWD/tools/meetings/target" RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER=''
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
exec cargo run --release --manifest-path tools/meetings/Cargo.toml -p voice-turns-meetings
