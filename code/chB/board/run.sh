#!/bin/sh
# Run a program for the board in QEMU. Usage: run.sh PROGRAM.elf
exec timeout 60 qemu-system-arm -M mps2-an385 -display none \
    -serial none -monitor none -chardev stdio,id=text \
    -semihosting-config enable=on,target=native,chardev=text \
    -kernel "$1" < /dev/null
