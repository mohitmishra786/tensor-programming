#!/bin/sh
# Capture the program output that chapter 5 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
# Everything here is the same on every machine, so CI compares it with
# the committed files.
set -eu
b=$1/ch05 cc=$2 out=$3
mkdir -p "$out"
"$b/show_pack" > "$out/show_pack.txt"
"$b/breaks/lost_block" > "$out/lost_block.txt"
"$b/breaks/edge_write" view > "$out/edge_view.txt"
"$b/breaks/edge_write" infinity > "$out/edge_infinity.txt"

sh tools/san_run.sh "$1" "$cc" address ch05/breaks/edge_write clean view \
    > "$out/edge_view_asan.txt"
sh tools/san_run.sh "$1" "$cc" address ch05/breaks/edge_write error owned \
    > "$out/edge_owned_asan.txt"
