#!/bin/sh
# Capture the program output that chapter 3 prints. Measurements are not
# here, because they differ between machines. See results/ch03.
# Usage: outputs.sh BUILD_DIR COMPILER OUTPUT_DIR
set -eu
mkdir -p "$3"
"$1/ch03/tests/test_bench" > "$3/test.txt"
