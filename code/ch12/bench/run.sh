#!/bin/sh
# Run the measurement of chapter 12 and store it under results/ch12.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch12 does this)
set -eu
bin=$1/ch12/bench cc=$2 flags="$3 -fopenmp"
out=$(sh tools/result_dir.sh 12)
mkdir -p "$out"
{ tools/machine.sh "$cc" "$flags"; "$bin/cache"; } > "$1/cache.csv"
cp "$1/cache.csv" "$out/cache.csv"
echo "wrote $out/cache.csv"
