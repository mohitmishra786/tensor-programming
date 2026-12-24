#!/bin/sh
# Capture the program output that appendix C prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/chC out=$3
mkdir -p "$out"
"$b/check_gradient" > "$out/check.txt"
"$b/train" > "$out/train.txt"
"$b/train" map > "$out/map.txt"
"$b/breaks/order" > "$out/order.txt"
"$b/breaks/start" > "$out/start.txt"
