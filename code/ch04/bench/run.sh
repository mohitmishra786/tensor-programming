#!/bin/sh
# Run the measurements of chapter 4 and store them under results/ch04.
# Usage: run.sh BUILD_DIR COMPILER FLAGS      (make bench-ch04 does this)
set -eu
bin=$1/ch04/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh 04)
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
record() { # record FILE COMPILER COMMAND...
    file=$1 by=$2
    shift 2
    { tools/machine.sh "$by" "$flags"; "$@"; } > "$tmp/$file"
    cp "$tmp/$file" "$out/$file"
    echo "wrote $out/$file"
}
for b in swap orders sizes copy; do
    record "$b.csv" "$cc" "$bin/$b"
done
# GCC can change the order of loops by itself, so measure it as well. On
# macOS, gcc is another name for clang.
if [ "$(uname)" = Linux ] && command -v gcc > /dev/null; then
    make -s build/gcc/ch04/bench/orders B=build/gcc CC=gcc
    record orders_gcc.csv gcc build/gcc/ch04/bench/orders
fi
fixed() {
    echo "compiler,median,q1,q3,min"
    for c in gcc clang; do
        [ "$c" = gcc ] && [ "$(uname)" = Darwin ] && continue
        command -v $c > /dev/null || continue
        make -s "build/$c/ch04/bench/fixed" B="build/$c" CC="$c" >&2
        "build/$c/ch04/bench/fixed" "$c"
    done
}
record fixed.csv "$cc" fixed
command -v valgrind > /dev/null || exit 0

counted=$1/cachegrind
make -s "$counted/ch04/bench/misses" "$counted/ch04/bench/column" \
    B="$counted" CC="$cc" DEFS=-DNEED_CACHEGRIND
# count NAME PROGRAM ARGS... writes the summary line to $tmp/NAME.count
count() {
    name=$1
    shift
    valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no \
        --D1=32768,8,64 --LL=1048576,8,64 \
        --cachegrind-out-file="$tmp/$name" "$@" > /dev/null 2>&1
    # events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw
    sed -n 's/^summary: //p' "$tmp/$name" > "$tmp/$name.count"
}
orders="ijk jik ikj kij jki kji ijk_bt"
sizes="1000:1000 1024:1024 1040:1040 1024:1040"
for s in $sizes; do
    pids=
    for o in $orders; do
        count "$o.$s" "$counted/ch04/bench/misses" $o ${s%:*} ${s#*:} &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
done
misses() {
    echo "# $(valgrind --version), D1 32 KiB 8-way, LL 1 MiB 8-way"
    echo "# 32 steps of the outermost loop"
    echo "order,n,row,instructions,reads,writes,d1_misses,ll_misses"
    for s in $sizes; do
        for o in $orders; do
            awk -v o=$o -v n=${s%:*} -v r=${s#*:} \
                '{ printf "%s,%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f\n",
                   o, n, r, $1, $4, $7, $5 + $8, $6 + $9 }' \
                "$tmp/$o.$s.count"
        done
    done
}
record misses.csv "$cc" misses

columns() {
    echo "# $(valgrind --version), D1 32 KiB 8-way, LL 1 MiB 8-way"
    echo "rows,step_bytes,rounds,reads,d1_misses"
    for c in 64:1000 64:1024 64:1040 8:1024 9:1024; do
        count column "$counted/ch04/bench/column" ${c%:*} ${c#*:} 100
        awk -v r=${c%:*} -v s=${c#*:} \
            '{ printf "%d,%d,100,%.0f,%.0f\n", r, 4 * s, $4, $5 }' \
            "$tmp/column.count"
    done
}
record columns.csv "$cc" columns
