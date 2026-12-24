#!/bin/sh
# Capture the program output that chapter 2 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
build=$1 b=$1/ch02 cc=$2 out=$3
mkdir -p "$out"
for p in two_answers spacing growth tolerance; do
    "$b/$p" > "$out/$p.txt"
done
"$b/tests/test_ref" > "$out/test.txt"
planted() { # planted FILE SANITIZER COMPILER EXPECT BUG
    sh tools/san_run.sh "$build" "$3" "$2" ch02/breaks/planted "$4" "$5" \
        > "$out/$1.txt"
}
planted row address "$cc" clean row
planted end address "$cc" error end
planted late address "$cc" error late
planted leak address "$cc" error leak
planted align undefined "$cc" error align
"$b/breaks/planted" align > "$out/align_plain.txt"
planted uninit memory clang error uninit
