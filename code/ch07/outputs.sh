#!/bin/sh
# Capture the program output that chapter 7 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch07 out=$3 kept=results/ch07/output
mkdir -p "$out"
"$b/breaks/row_step" > "$out/row_step.txt"
"$b/breaks/bits" > "$out/bits.txt"

# The test and the machine code are shown for x86-64. Elsewhere the
# committed output is kept.
if [ "$(uname -m)" != x86_64 ] || ! gcc --version | grep -q Free; then
    [ "$out" -ef "$kept" ] || cp "$kept"/test.txt "$kept"/loop*.txt "$out/"
    exit 0
fi
"$b/tests/test_kernel" > "$out/test.txt"

# loop CC FILE prints the loop over p in a kernel: the code between the
# target of a jump backwards and the jump, if it has at least 12 FMAs.
loop() {
    $1 -std=c17 -O3 -ffp-contract=off -Icode/common -c "$2" -o "$b/loop.o"
    objdump -d --no-show-raw-insn -M intel "$b/loop.o" | awk '
        /^ *[0-9a-f]+:/ {
            at = $1; sub(":", "", at); line[++n] = $0; where[at] = n
            if ($2 ~ /^j/ && ($3 in where) && where[$3] < n) {
                fma = 0
                for (i = where[$3]; i <= n; i++)
                    fma += line[i] ~ /vfmadd/
                if (fma >= 12) {
                    for (i = where[$3]; i <= n; i++) print line[i]
                    exit
                }
            }
        }' | sed -e 's/^ *[0-9a-f]*:[[:space:]]*//' -e 's/ *<.*//' \
            -e 's/YMMWORD PTR //; s/DWORD PTR //'
}
loop clang code/common/kernel_avx2.c > "$out/loop.txt"
{
    echo "instructions in one pass of the loop over p"
    echo
    printf '%-20s%14s%6s%17s%14s\n' "version" "instructions" "FMAs" \
        "floats in each" "on the stack"
    for f in ch07/auto ch07/arrays common/kernel_avx2; do
        for c in clang gcc; do
            loop $c code/$f.c > "$b/loop.txt"
            printf '%-20s%14d%6d%17d%14d\n' "$(basename $f).c, $c" \
                "$(grep -c . "$b/loop.txt")" \
                "$(grep -c vfmadd "$b/loop.txt")" \
                "$(grep -q 'vfmadd.*ss' "$b/loop.txt" && echo 1 || echo 8)" \
                "$(grep -c 'r[sb]p' "$b/loop.txt" || true)"
        done
    done
} > "$out/loops.txt"
