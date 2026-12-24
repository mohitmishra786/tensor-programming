#!/bin/sh
# Capture the program output that chapter 1 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch01 cc=$2 out=$3
mkdir -p "$out"
"$b/first_try" > "$out/first_try.txt"
"$b/padding" > "$out/padding.txt"
"$b/views" > "$out/views.txt"
"$b/tests/test_tensor" > "$out/test.txt"
"$b/reshape" > "$out/reshape.txt"
"$b/breaks/overflow" > "$out/overflow.txt"
"$b/breaks/dangling" write > "$out/write.txt"
for mode in view copy; do
    sh tools/san_run.sh "$1" "$cc" address ch01/breaks/dangling error $mode \
        > "$out/$mode.txt"
done
