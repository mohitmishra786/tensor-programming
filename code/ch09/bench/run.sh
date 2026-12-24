#!/bin/sh
# Run the measurements of chapter 9 and store them under results/ch09.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch09 does this)
set -eu
bin=$1/ch09/bench cc=$2 flags="$3 -fopenmp"
out=$(sh tools/result_dir.sh 09)
mkdir -p "$out"
if [ "$(uname)" = Linux ]; then
    export OMP_PROC_BIND=spread OMP_PLACES=cores
    flags="$flags, OMP_PROC_BIND=spread OMP_PLACES=cores"
fi
for b in agree compare nested; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done

# The same library, restricted to the AVX2 kernels that we also use.
if [ "$(uname -m)" = x86_64 ] && [ "$(uname)" = Linux ]; then
    { tools/machine.sh "$cc" "$flags"
      OPENBLAS_CORETYPE=Haswell "$bin/compare"; } > "$1/avx2.csv"
    cp "$1/avx2.csv" "$out/avx2.csv"
    echo "wrote $out/avx2.csv"
fi
