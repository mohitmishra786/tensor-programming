#!/bin/sh
# Capture the program output that chapter 10 prints.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
b=$1/ch10 out=$3
mkdir -p "$out"
"$b/shapes" > "$out/shapes.txt"
"$b/breaks/softmax" > "$out/softmax.txt"
"$b/breaks/variance" > "$out/variance.txt"
"$b/breaks/square" > "$out/square.txt"
"$b/breaks/repeated" > "$out/repeated.txt"
python3 code/ch10/fit_exp.py > "$out/fit.txt"
