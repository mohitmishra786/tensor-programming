#!/bin/sh
# Run the measurements of chapter 6 and store them under results/ch06.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch06 does this)
set -eu
bin=$1/ch06/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh 06)
mkdir -p "$out"
for b in accumulators versions sizes align tail; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done
