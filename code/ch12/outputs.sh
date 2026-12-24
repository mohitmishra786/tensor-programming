#!/bin/sh
# Capture the program output that chapter 12 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch12 out=$3
mkdir -p "$out"
for p in shapes distance spread; do
    "$b/$p" > "$out/$p.txt"
done
"$b/breaks/mask" > "$out/mask.txt"
