#!/bin/sh
# Print "chapters=[...]" for the chapters to measure.
# Usage: pick_benches.sh [CHAPTER...]
# Without an argument, name every chapter that has benchmarks.
set -eu
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
    set -- $(ls -d code/ch[0-9][0-9]/bench code/ch[A-C]/bench 2> /dev/null |
             sed 's/^code\/ch\([0-9A-C]*\)\/bench$/\1/')
fi
for chapter in "$@"; do
    [ -d "code/ch$chapter/bench" ] || {
        echo "no benchmarks for chapter $chapter" >&2
        exit 1
    }
done
printf '%s\n' "$@" | sed 's/.*/"&"/' | paste -sd, - |
    sed 's/.*/chapters=[&]/'
