#!/bin/sh
# Capture the program output that appendix A prints. Each kind of
# processor writes its own half. The other half is copied from
# results/chA, and CI checks it on the other machine.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/chA out=$3 saved=results/chA/output
mkdir -p "$out/x86" "$out/arm"
case $(uname -m) in
x86_64) mine=x86 other=arm ;;
*) mine=arm other=x86 ;;
esac
sh code/chA/emulated.sh "$b/tests/test_wide" > "$out/$mine/test.txt"
sh code/chA/emulated.sh "$b/known" > "$out/$mine/known.txt"
if [ $mine = arm ]; then
    # the QEMU of Ubuntu 24.04. It may be wrong, so failing is allowed.
    qemu-aarch64-static --version | head -1 > "$out/arm/old.txt"
    for bits in 128 256 512 2048; do
        length="sve-default-vector-length=$((bits / 8))"
        length="$length,sme-default-vector-length=$((bits / 8))"
        timeout 60 qemu-aarch64-static -cpu "max,$length" \
            "$b/tests/test_wide" 2>&1 || echo "it fails"
    done >> "$out/arm/old.txt"
fi
[ "$out" = "$saved" ] || cp "$saved/$other"/* "$out/$other/"
