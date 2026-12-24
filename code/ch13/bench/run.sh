#!/bin/sh
# Run the measurements of chapter 13 and store them under results/ch13.
# Usage: run.sh BUILD_DIR COMPILER FLAGS   (make bench-ch13 does this)
set -eu
bin=$1/ch13/bench cc=$2 flags="$3 -fopenmp"
out=$(sh tools/result_dir.sh 13)
mkdir -p "$out"
{ tools/machine.sh "$cc" "$flags"; "$bin/speed"; } > "$1/speed.csv"
cp "$1/speed.csv" "$out/speed.csv"
echo "wrote $out/speed.csv"
{ tools/machine.sh "$cc" "$flags"; "$1/ch13/compare" 100 int8; } \
    > "$1/int8.csv"
cp "$1/int8.csv" "$out/int8.csv"
echo "wrote $out/int8.csv"

# Where does the time go? cpu-clock needs no hardware counters.
if perf record -q -e cpu-clock -o "$1/perf.data" true 2> /dev/null; then
    { tools/machine.sh "$cc" "$flags"
      echo "stage,percent,function"
      for k in 3 4 6; do
          perf record -q -F 1999 -e cpu-clock -o "$1/perf.data" -- \
              "$bin/speed" $k > /dev/null
          perf report -i "$1/perf.data" --stdio --no-children \
              -F overhead,symbol > "$1/report.txt" 2> /dev/null
          grep -q % "$1/report.txt"
          sed -n "s/^ *\([0-9.]*\)%  *\[[.k]\] \([^ ]*\).*/$k,\1,\2/p" \
              "$1/report.txt" | sed -n 1,12p
      done; } > "$1/profile.csv"
    cp "$1/profile.csv" "$out/profile.csv"
    echo "wrote $out/profile.csv"
else
    echo "no perf here, so no profile"
fi
