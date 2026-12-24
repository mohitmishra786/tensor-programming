#!/bin/sh
# Capture the program output that appendix B prints. The sizes and the
# instructions are those of the compiler in Ubuntu 24.04.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/chB out=$3
mkdir -p "$out"
"$b/bias" > "$out/bias.txt"
"$b/compare" > "$out/compare.txt"
"$b/breaks/wrap" > "$out/wrap.txt"
sh code/chB/board/run.sh "$b/board/main.elf" > "$out/board.txt"
sh code/chB/board/run.sh "$b/board/float_main.elf" > "$out/float.txt"

arm-none-eabi-gcc --version | head -1 > "$out/compiler.txt"
arm-none-eabi-size "$b/board/main.elf" "$b/board/float_main.elf" |
    awk '{ print $1, $2, $3 }' > "$out/size.txt"
for p in main float_main; do
    arm-none-eabi-nm -S --size-sort --radix=d "$b/board/$p.elf" |
        awk '{ print $2 + 0, $3, $4 }' | sort -k1,1nr -k3 \
        > "$out/$p-parts.txt"
done
# The loop of a function, without addresses
loop() {
    arm-none-eabi-objdump -d --no-show-raw-insn --no-addresses \
        --disassemble="$2" "$b/board/$1.elf" |
        sed -n "/<$2>:/,\$p" | sed '1d; /^$/d; s/^[[:space:]]*//' |
        expand -t 8
}
loop main small_dot > "$out/int-loop.txt"
loop float_main float_dot > "$out/float-loop.txt"
grep -o 'region.*overflowed.*' "$b/board/big.txt" > "$out/big.txt"
