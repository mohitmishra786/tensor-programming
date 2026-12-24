#!/bin/sh
# Run the measurements of chapter 3 and store them under results/ch03.
# Usage: run.sh BUILD_DIR COMPILER FLAGS      (make bench-ch03 does this)
set -eu
bin=$1/ch03/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh 03)
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
record() { # record FILE COMMAND...
    file=$1
    shift
    { tools/machine.sh "$cc" "$flags"; "$@"; } > "$tmp/$file"
    cp "$tmp/$file" "$out/$file"
    echo "wrote $out/$file"
}
for b in clock three runs peak; do
    record "$b.csv" "$bin/$b"
done

# Counts of one walk over a matrix. Cachegrind runs twice, to show that
# its counts do not change.
cachegrind() {
    counted=$1/cachegrind
    make -s "$counted/ch03/bench/walk" B="$counted" CC="$cc" \
        DEFS=-DNEED_CACHEGRIND >&2
    echo "# $(valgrind --version), D1 32 KiB 8-way, LL 1 MiB 16-way"
    echo "walk,run,instructions,reads,d1_misses,ll_misses"
    for how in rows columns; do
        for run in 1 2; do
            valgrind --tool=cachegrind --cache-sim=yes \
                --instr-at-start=no --D1=32768,8,64 --LL=1048576,16,64 \
                --cachegrind-out-file="$tmp/cg" \
                "$counted/ch03/bench/walk" $how > /dev/null 2>&1
            # events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw
            sed -n 's/^summary: //p' "$tmp/cg" |
                awk -v h=$how -v r=$run \
                    '{ printf "%s,%d,%.0f,%.0f,%.0f,%.0f\n",
                       h, r, $1, $4, $5, $6 }'
        done
    done
}
if command -v valgrind > /dev/null; then
    record cachegrind.csv cachegrind "$1"
fi

# The processor's own counters, where the system lets us read them.
counters() {
    echo "walk,run,cycles,instructions,l1d_refills"
    for how in none rows columns; do
        for run in 1 2; do
            perf stat -x, -o "$tmp/perf" \
                -e cycles:u,instructions:u,r03:u "$bin/walk" $how \
                > /dev/null
            counts=$(cut -d, -f1 "$tmp/perf" | grep -E '^[0-9]+$' |
                     paste -sd, -)
            echo "$counts" | grep -qE '^[0-9]+(,[0-9]+){2}$' || {
                cat "$tmp/perf" >&2
                exit 1
            }
            echo "$how,$run,$counts"
        done
    done
}
if [ "$(uname -sm)" = "Linux aarch64" ] && command -v perf > /dev/null; then
    record counters.csv counters
fi
