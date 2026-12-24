#!/bin/sh
# Run the measurements of chapter 10 and store them under results/ch10.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch10 does this)
set -eu
bin=$1/ch10/bench cc=$2 flags="$3"
out=$(sh tools/result_dir.sh 10)
mkdir -p "$out"
for b in speed fuse exp_error; do
    { tools/machine.sh "$cc" "$flags"; "$bin/$b"; } > "$1/$b.csv"
    cp "$1/$b.csv" "$out/$b.csv"
    echo "wrote $out/$b.csv"
done

# Cachegrind counts the misses of a simulated cache of 512 KiB, for one
# pass over arrays of 4 MiB each. The run "-1" only fills the arrays.
command -v valgrind > /dev/null || exit 0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
n=1048576
for w in -1 0 1 2; do
    valgrind --tool=cachegrind --cache-sim=yes --D1=32768,8,64 \
        --LL=524288,8,64 --cachegrind-out-file="$tmp/$w" \
        "$bin/fuse" $w $n 1 2> "$tmp/$w.log" &
done
wait
{
    tools/machine.sh "$cc" "$flags"
    echo "# $(valgrind --version), LL 512 KiB 8-way, one pass, n = $n"
    echo "way,reads_missed,writes_missed"
    for w in 0 1 2; do
        # events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw
        cat "$tmp/-1" "$tmp/$w" | sed -n 's/^summary: //p' |
            awk -v w=$w '{ r = $6 - r; s = $9 - s }
                         END { printf "%d,%.0f,%.0f\n", w, r, s }'
    done
} > "$out/traffic.csv"
echo "wrote $out/traffic.csv"
