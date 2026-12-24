#!/bin/sh
# Every solution must pass its test, and every starter must fail it.
# Usage: check_exercises.sh MAKE BUILD_DIR CHAPTER...
# Compiler settings are inherited from the calling make.
make=$1 build=$2 bad=0 count=0
shift 2
for test in $(for c in "$@"; do ls code/ch"$c"/tests/ex*.c; done); do
    ch=$(echo "$test" | sed 's|code/ch\([0-9A-C]*\)/.*|\1|')
    n=$(basename "$test" .c | sed 's/ex//')
    count=$((count + 1))
    if ! $make -s solution CH="$ch" N="$n" > "$build/solution.log" 2>&1; then
        echo "FAIL chapter $ch exercise $n: the solution does not pass"
        cat "$build/solution.log"
        bad=1
    fi
    # The starter has to compile. Only then does a failing run mean
    # that the test caught the missing work.
    rm -f "$build/ch$ch/exercises/ex$n"
    if $make -s exercise CH="$ch" N="$n" > "$build/starter.log" 2>&1; then
        echo "FAIL chapter $ch exercise $n: the starter passes the test"
        bad=1
    elif [ ! -x "$build/ch$ch/exercises/ex$n" ]; then
        echo "FAIL chapter $ch exercise $n: the starter does not compile"
        cat "$build/starter.log"
        bad=1
    fi
done
echo "checked $count exercises"
exit $bad
