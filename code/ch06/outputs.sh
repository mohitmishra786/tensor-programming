#!/bin/sh
# Capture the program output that chapter 6 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch06 out=$3
mkdir -p "$out"
"$b/fused" > "$out/fused.txt"
"$b/breaks/fast_math" > "$out/fast_math.txt"

# What Clang says about the two loops. The loops are the same on every
# machine, but the width of the vectors is not, so show x86-64.
clang -std=c17 -O3 -ffp-contract=off --target=x86_64-linux-gnu \
    -ffreestanding -Rpass=loop-vectorize \
    -Rpass-analysis=loop-vectorize -c code/ch06/plain.c -o /dev/null \
    2> "$1/vectorize.log"
grep remark "$1/vectorize.log" | sed 's|^code/ch06/||' | fold -s -w 70 |
    sed 's/ *$//' > "$out/vectorize.txt"

# The other programs show x86-64 instructions. Elsewhere the committed
# output is kept.
if [ "$(uname -m)" = x86_64 ]; then
    "$b/tests/test_vec" > "$out/test.txt"
    "$b/breaks/aligned" > "$out/aligned.txt"
    "$b/breaks/over_read" > "$out/over_read.txt"
    sh tools/san_run.sh "$1" clang address ch06/breaks/over_read error \
        > "$out/over_read_asan.txt"
    qemu-x86_64 -cpu Nehalem "$b/tests/test_vec" > "$out/nehalem.txt"
elif ! [ "$out" -ef results/ch06/output ]; then
    for f in test aligned over_read over_read_asan nehalem; do
        cp "results/ch06/output/$f.txt" "$out/"
    done
fi
