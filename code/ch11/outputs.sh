#!/bin/sh
# Capture the program output that chapter 11 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch11 out=$3
mkdir -p "$out"
for p in numbers formats asymmetric; do
    "$b/$p" > "$out/$p.txt"
done
for p in saturate minus128 outlier; do
    "$b/breaks/$p" > "$out/$p.txt"
done
