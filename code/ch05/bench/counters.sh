#!/bin/sh
# Count cycles, instructions and L1 accesses of one product with perf.
# For Linux on Arm. Usage: counters.sh BUILD_DIR COMPILER FLAGS
set -eu
bin=$1/ch05/bench cc=$2 flags=$3
out=$(sh tools/result_dir.sh 05)
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tools/machine.sh "$cc" "$flags" > "$tmp/csv"
echo "variant,n,cycles,instructions,l1d_accesses,l1d_refills" >> "$tmp/csv"
# Arm event numbers: 0x04 is L1D_CACHE, 0x03 is L1D_CACHE_REFILL
for n in 1024 1040; do
    for v in none ikj blocked unpacked packed; do
        perf stat -x, -o "$tmp/perf" \
            -e cycles:u,instructions:u,r04:u,r03:u "$bin/misses" $v $n
        counts=$(cut -d, -f1 "$tmp/perf" | grep -E '^[0-9]+$' | paste -sd, -)
        if ! echo "$counts" | grep -qE '^[0-9]+(,[0-9]+){3}$'; then
            echo "perf did not count all four events:" >&2
            cat "$tmp/perf" >&2
            exit 1
        fi
        echo "$v,$n,$counts" >> "$tmp/csv"
    done
done
cp "$tmp/csv" "$out/counters.csv"
echo "wrote $out/counters.csv"
