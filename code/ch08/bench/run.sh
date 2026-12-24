#!/bin/sh
# Run the measurements of chapter 8 and store them under results/ch08.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch08 does this)
set -eu
bin=$1/ch08/bench cc=$2 flags="$3 -fopenmp"
out=$(sh tools/result_dir.sh 08)
mkdir -p "$out"

# Keep every thread on one core, and use all cores before any is shared.
# macOS has no such setting.
if [ "$(uname)" = Linux ]; then
    export OMP_PROC_BIND=spread OMP_PLACES=cores
    flags="$flags, OMP_PROC_BIND=spread OMP_PLACES=cores"
fi

# The cost of a region under the runtime of every compiler that is here.
regions() {
    echo "compiler,what,threads,ns,q1,q3,min"
    for c in $compilers; do
        "build/$c/ch08/bench/regions" "$c"
    done
}
compilers=
for c in clang gcc; do
    # on macOS, gcc is another name for clang
    [ "$c" = gcc ] && [ "$(uname)" = Darwin ] && continue
    command -v $c > /dev/null || continue
    # the other compiler may have no OpenMP
    [ "$c" = "$cc" ] || sh tools/openmp.sh $c require > /dev/null 2>&1 ||
        continue
    compilers="$compilers $c"
    make -s "build/$c/ch08/bench/regions" B="build/$c" CC="$c"
done
{ tools/machine.sh "$cc" "$flags"; regions; } > "$1/regions.csv"
cp "$1/regions.csv" "$out/regions.csv"
echo "wrote $out/regions.csv"
# One program without OpenMP, because a further library changes what
# malloc does.
make -s "build/plain/ch08/bench/buffers" B=build/plain CC="$cc" \
    OMP_FLAGS= OMP_LIBS=
{ tools/machine.sh "$cc" "$3"; build/plain/ch08/bench/buffers; } \
    > "$1/buffers.csv"
cp "$1/buffers.csv" "$out/buffers.csv"
echo "wrote $out/buffers.csv"

for b in totals memory balance splits small where; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done
{ tools/machine.sh "$cc" "$flags"; "$1/ch08/breaks/lost"; } > "$out/lost.txt"
