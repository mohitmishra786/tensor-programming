#!/bin/sh
# Capture the program output that chapter 4 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch04 out=$3
mkdir -p "$out"
"$b/tests/test_orders" > "$out/test.txt"
"$b/breaks/in_place" > "$out/in_place.txt"
"$b/breaks/no_swap" > "$out/no_swap.txt"
# The rest needs GCC. Without it, keep the committed reports.
if ! command -v gcc > /dev/null; then
    cp results/ch04/output/gcc_*.txt "$out/" 2> /dev/null || true
    exit 0
fi

# What GCC says about the loops of orders.c, and about the three loops of
# the product in fixed.c, which end before line 24.
gcc="gcc -std=c17 -O3 -ffp-contract=off -D_POSIX_C_SOURCE=200809L"
$gcc -Icode/common -fopt-info-loop-optimized -c code/ch04/orders.c \
    -o /dev/null 2> "$1/loops.log"
grep -iE 'interchange|jam' "$1/loops.log" | sed 's|^code/ch04/||' |
    sort -u > "$out/gcc_loops.txt"
$gcc -Icode/common -fopt-info-loop-vec-optimized \
    -c code/ch04/bench/fixed.c -o /dev/null 2> "$1/fixed.log"
sed 's|^code/ch04/bench/||' "$1/fixed.log" | awk -F: '$2 < 24' |
    sort -u > "$out/gcc_fixed.txt"
