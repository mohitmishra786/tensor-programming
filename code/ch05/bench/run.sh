#!/bin/sh
# Run the measurements of chapter 5 and store them under results/ch05.
# Usage: run.sh BUILD_DIR COMPILER FLAGS      (make bench-ch05 does this)
set -eu
bin=$1/ch05/bench
cc=$2
flags=$3
out=$(sh tools/result_dir.sh 05)
mkdir -p "$out"

record() { # record FILE COMMAND...
    file=$1
    shift
    { tools/machine.sh "$cc" "$flags"; "$@"; } > "$out/$file"
    echo "wrote $out/$file"
}

# The two kernels on data in L1, under every compiler that is here.
kernels() {
    echo "# ns per multiply-add, 21 runs after one warm-up"
    echo "compiler,kernel,median,q1,q3,min"
    for c in $compilers; do
        "build/$c/ch05/bench/kernel_l1" "$c"
    done
}
compilers=
for c in gcc clang; do
    # on macOS, gcc is another name for clang
    [ "$c" = gcc ] && [ "$(uname)" = Darwin ] && continue
    command -v $c > /dev/null || continue
    compilers="$compilers $c"
    make -s "build/$c/ch05/bench/kernel_l1" B="build/$c" CC="$c"
done
record kernel_l1.csv kernels
record sweep_n.csv "$bin/sweep_n"
record sweep_kc.csv "$bin/sweep_kc"
record sweep_b.csv "$bin/sweep_b"
record sweep_shape.csv "$bin/sweep_shape"

# Cachegrind counts instructions and simulates two cache levels. The
# counts do not depend on load, so these runs can share the machine.
if command -v valgrind > /dev/null; then
    tmp=$(mktemp -d)
    # Built apart, so that it cannot be a copy without Valgrind's header.
    counted=$1/cachegrind
    make -s "$counted/ch05/bench/misses" B="$counted" CC="$cc" \
        DEFS=-DNEED_CACHEGRIND
    pids=
    for n in 1024 1040; do
        for v in ikj blocked unpacked packed; do
            valgrind --tool=cachegrind --cache-sim=yes \
                --instr-at-start=no --D1=32768,8,64 --LL=524288,8,64 \
                --cachegrind-out-file="$tmp/$v.$n" "$counted/ch05/bench/misses" $v $n \
                2> "$tmp/$v.$n.log" &
            pids="$pids $!"
        done
    done
    for p in $pids; do wait "$p"; done
    {
        tools/machine.sh "$cc" "$flags"
        echo "# $(valgrind --version), D1 32 KiB 8-way, LL 512 KiB 8-way"
        echo "# counts for one n x n x n product"
        echo "variant,n,instructions,reads,writes,d1_misses,ll_misses"
        for n in 1024 1040; do
            for v in ikj blocked unpacked packed; do
                # events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw
                sed -n 's/^summary: //p' "$tmp/$v.$n" |
                    awk -v v=$v -v n=$n '{ printf "%s,%d,%.0f,%.0f,%.0f,%.0f,%.0f\n",
                                           v, n, $1, $4, $7, $5 + $8, $6 + $9 }'
            done
        done
    } > "$out/misses.csv"
    rm -rf "$tmp"
    echo "wrote $out/misses.csv"
fi

if [ "$(uname -sm)" = "Linux aarch64" ] && command -v perf > /dev/null; then
    sh code/ch05/bench/counters.sh "$1" "$cc" "$flags"
fi
