#!/bin/sh
# Capture the program output that chapter 13 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch13 out=$3
mkdir -p "$out"
# Run a program and wrap its output. A pipe would hide its status.
wrapped() { # FILE PROGRAM ARGUMENT...
    file=$1
    shift
    "$@" > "$b/raw.txt" 2> "$b/errors.txt"
    fold -s -w 70 "$b/raw.txt" | sed 's/ *$//' > "$out/$file"
}
wrapped story.txt "$b/write" "Once upon a time" 90
wrapped int8.txt "$b/write" "Once upon a time" 90 int8
wrapped swapped.txt "$b/breaks/swapped"
wrapped tokens.txt "$b/tokens"
"$b/compare" 100 > "$out/compare.txt"
