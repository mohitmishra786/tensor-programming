#!/bin/sh
# Run the measurements of appendix A and store them under results/chA.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-chA does this)
set -eu
bin=$1/chA/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh A)
mkdir -p "$out"
for b in wide tails; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done
