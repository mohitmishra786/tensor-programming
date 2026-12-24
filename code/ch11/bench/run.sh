#!/bin/sh
# Run the measurements of chapter 11 and store them under results/ch11.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch11 does this)
set -eu
bin=$1/ch11/bench cc=$2 flags="$3 -fopenmp"
out=$(sh tools/result_dir.sh 11)
mkdir -p "$out"
if [ "$(uname)" = Linux ]; then
    export OMP_PLACES=cores OMP_PROC_BIND=spread
fi
for b in dots pairs matrix; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done
