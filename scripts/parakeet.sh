#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/parakeet
digest() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}
fetch() {
    destination="models/parakeet/$1"
    if [ ! -f "$destination" ] || [ "$(digest "$destination")" != "$2" ]; then
        curl -fsSL --max-time 300 --output "$destination.part" "$3"
        [ "$(digest "$destination.part")" = "$2" ] || { echo "Invalid digest for $1" >&2; exit 1; }
        mv "$destination.part" "$destination"
    fi
}
model=https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/109a6cdeeff6c99d6d0e487ae24cffdef58c3d84
fetch MODEL_CARD.txt 3590fbc306446d90eed06218c1e7bd2edf27added375d5641c146a7cbd42f2a9 "$model/README.md"
fetch config.json 7bca5613d27a6afbd685bc7fed04a216e75370c5e62db1d14dbd97bbdc8b29cd "$model/config.json"
fetch vocab.txt ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d "$model/vocab.txt"
fetch encoder-model.int8.onnx 3e0581fda6ab843888b51e56d7ee78b6d5bc3237ec113af1f732d1d5286aa155 "$model/encoder-model.int8.onnx"
fetch decoder_joint-model.int8.onnx a449f49acd68979d418651dd2dcb737cc0f1bf0225e009e29ee326354edbf7d3 "$model/decoder_joint-model.int8.onnx"
fetch nemo128.onnx a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f "$model/nemo128.onnx"
fetch onnxruntime-linux-x64-1.32.0.tgz bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz
tar -xzf models/parakeet/onnxruntime-linux-x64-1.32.0.tgz -C models/parakeet
printf 'ORT_DYLIB_PATH=%s/models/parakeet/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0\n' "$PWD"
