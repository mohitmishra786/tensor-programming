#!/bin/sh
# Run a program on processors that this machine is not.
# Usage: emulated.sh PROGRAM
# tools/fetch-emulators.sh downloads Intel SDE or QEMU into emulators/.
set -eu
# ANCHOR: run
case $(uname -s)-$(uname -m) in
Linux-x86_64)
    NEED="AVX-512 AMX" emulators/sde/sde64 -spr -- "$1" ;;
Linux-aarch64)
    for bits in 128 256 512 2048; do
        NEED="SVE SME" emulators/qemu-aarch64 -cpu \
"max,sve-default-vector-length=$((bits / 8)),\
sme-default-vector-length=$((bits / 8))" "$1"
    done ;;
# ANCHOR_END: run
*)  echo "no emulator for wide vectors on this system" ;;
esac
