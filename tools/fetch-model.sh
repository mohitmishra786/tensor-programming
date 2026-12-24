#!/bin/sh
# Download the model of chapter 13 into models/ and check every file.
# Usage: sh tools/fetch-model.sh
# The model, its vocabulary and the reference program are by Andrej
# Karpathy, under the MIT licence. They are not part of this repository.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
if command -v sha256sum > /dev/null; then sum=sha256sum; else sum="shasum -a 256"; fi

fetch() { # NAME SHA256 URL
    if [ -f "models/$1" ]; then
        echo "$2  models/$1" | $sum -c - > /dev/null && return
        echo "models/$1 is not the expected file. Delete it first." >&2
        exit 1
    fi
    part=$(mktemp "models/$1.XXXXXX")
    curl -fsSL --retry 5 --retry-all-errors -o "$part" "$3" ||
        { rm -f "$part"; exit 1; }
    if ! echo "$2  $part" | $sum -c - > /dev/null; then
        echo "models/$1: the download is not the expected file" >&2
        rm -f "$part"
        exit 1
    fi
    chmod 644 "$part"
    mv "$part" "models/$1"
    echo "models/$1"
}

code=https://raw.githubusercontent.com/karpathy/llama2.c
code=$code/2fbf7059aab6f7e44047da1ff5c0ba53057a248e
weights=https://huggingface.co/karpathy/tinyllamas/resolve
weights=$weights/0bd21da7698eaf29a0d7de3992de8a46ef624add
fetch stories15M.bin \
    cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a \
    $weights/stories15M.bin
fetch tokenizer.bin \
    50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 \
    $code/tokenizer.bin
fetch run.c \
    9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd \
    $code/run.c
