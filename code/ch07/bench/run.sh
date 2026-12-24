#!/bin/sh
# Run the measurements of chapter 7 and store them under results/ch07.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch07 does this)
set -eu
bin=$1/ch07/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh 07)
mkdir -p "$out"

# The kernels under every compiler that is here.
kernels() {
    echo "compiler,kernel,mr,nr,ns_per_multiply_add,q1,q3,min"
    for c in $compilers; do
        "build/$c/ch07/bench/kernels" "$c"
    done
}
compilers=
for c in clang gcc; do
    # on macOS, gcc is another name for clang
    [ "$c" = gcc ] && [ "$(uname)" = Darwin ] && continue
    command -v $c > /dev/null || continue
    compilers="$compilers $c"
    make -s "build/$c/ch07/bench/kernels" B="build/$c" CC="$c"
done
{ tools/machine.sh "$cc" "$flags"; kernels; } > "$1/kernels.csv"
cp "$1/kernels.csv" "$out/kernels.csv"
echo "wrote $out/kernels.csv"
for b in length rows products; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done
