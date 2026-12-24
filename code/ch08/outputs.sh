#!/bin/sh
# Capture the program output that chapter 8 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch08 out=$3
mkdir -p "$out"
"$b/breaks/order" > "$out/order.txt"

# tsan NAME CC: build the programs with ThreadSanitizer in build/NAME
tsan() {
    make -s B="$1" CC="$2" OPT="-O1 -g" SAN=-fsanitize=thread \
        "$1/ch08/breaks/two_loops" "$1/ch08/breaks/lost" \
        "$1/ch08/breaks/product" >&2
}
tsan "$1/tsan-gcc" gcc
tsan "$1/tsan-clang" clang

# Ubuntu's libomp looks for libarcher.so in the system directories, where
# it is not, and says nothing. So we name the file.
archer=$(dirname "$(readlink -f "$(command -v clang)")")/../lib/libarcher.so
[ -e "$archer" ] || { echo "no $archer" >&2; exit 1; }

# run BUILD LIBRARY PROGRAM [ARG]: print "race" if one of 20 runs reports
# one, and "-" if none does. A report depends on the timing of the
# threads. The last log is kept. Without a fixed layout of memory the
# sanitizer may refuse to start.
run() {
    build=$1 library=$2 program=$3
    shift 3
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        if OMP_TOOL_LIBRARIES=$library \
            TSAN_OPTIONS=ignore_noninstrumented_modules=1 \
            setarch -R "$build/ch08/breaks/$program" "$@" \
            > "$b/tsan.log" 2>&1; then
            continue
        elif grep -q 'WARNING: ThreadSanitizer: data race' "$b/tsan.log"
        then
            echo race
            return
        fi
        cat "$b/tsan.log" >&2
        exit 1
    done
    echo "-"
}
line() {
    title=$1
    shift
    # assignments, so that a failing run ends the script
    x=$(run "$1/tsan-gcc" "" "$2" $3)
    y=$(run "$1/tsan-clang" "" "$2" $3)
    z=$(run "$1/tsan-clang" "$archer" "$2" $3)
    printf '%-26s%10s%10s%16s\n' "$title" "$x" "$y" "$z"
}
{
    printf '%-26s%10s%10s%16s\n' "program" "GCC" "Clang" "Clang, Archer"
    line "two loops, barrier" "$1" two_loops barrier
    line "two loops, nowait" "$1" two_loops nowait
    line "sum without reduction" "$1" lost ""
    # Without Archer the false reports for this one come and go with the
    # processor, so only the reliable column is part of the output.
    z=$(run "$1/tsan-clang" "$archer" product)
    printf '%-26s%36s\n' "tn_matmul" "$z"
} > "$out/tsan.txt"
run "$1/tsan-clang" "$archer" lost > /dev/null
# The compiler makes a function of the loop, or two with debug information.
# Which one is named, and whether with a line, depends on the access that
# the sanitizer sees first. So keep the file and the name in our source.
sed -n 's/^SUMMARY: \(.*\) [^ ]*\/*\(code\/.*\)/\1 \2/p' "$b/tsan.log" |
    head -1 | sed 's/\.c[:0-9]* in \([a-z_]*\).*/.c in \1/' > "$out/race.txt"
