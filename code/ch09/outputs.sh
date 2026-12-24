#!/bin/sh
# Capture the program output that chapter 9 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch09 out=$3
mkdir -p "$out"
"$b/breaks/order" > "$out/order.txt"
"$b/breaks/leading" > "$out/leading.txt" 2>&1
