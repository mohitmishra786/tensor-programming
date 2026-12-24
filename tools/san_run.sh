#!/bin/sh
# Build a program with a sanitizer, run it and print what it shows.
# Usage: san_run.sh BUILD_DIR COMPILER KIND PROGRAM clean|error [ARGS]
# KIND is address, undefined, or memory. Only Clang has the last one.
#
# With "clean" the run must succeed. With "error" it must be stopped, and
# the report is cut down to the kind of error, the access, the frames of
# our own code and the place in memory. Addresses and process numbers are
# left out, because they change from run to run.
set -eu
kind=$3 san=$1/san-$3 cc=$2 program=$4 expect=$5
shift 5
make -s B="$san" CC="$cc" OPT="-O1 -g -fno-omit-frame-pointer" \
    SAN="-fsanitize=$kind -fno-sanitize-recover=all" "$san/$program" >&2
log=$(mktemp)
trap 'rm -f "$log"' EXIT
status=0
"$san/$program" "$@" > "$log" 2>&1 || status=1
if [ "$expect" = clean ]; then
    cat "$log"
    exit $status
fi
if [ $status = 0 ]; then
    echo "the $kind sanitizer did not stop $program $*" >&2
    exit 1
fi
report=$(sed -n \
    -e 's/^==[0-9]*==[A-Z]*: \([A-Za-z]*Sanitizer: .*\) on .*0x.*/\1/p;t' \
    -e 's/^==[0-9]*==[A-Z]*: \([A-Za-z]*Sanitizer: .*\)/\1/p' \
    -e 's/^\([A-Z]* of size [0-9]*\).*/\1/p' \
    -e 's/^\(Direct leak of .*\) in .*/\1/p' \
    -e 's/^\(code[^:]*:[0-9]*\):[0-9]*\(: runtime error: .*\) address 0x[0-9a-f]*\(.*\)/\1\2 address\3/p' \
    -e 's/^ *#\([0-9]\) 0x[0-9a-f]* in \([a-zA-Z_0-9]*\) .*\/\{0,1\}\(code\/.*\)/  #\1 \2 \3/p' \
    -e 's/^0x[0-9a-f]* is located \(.*region\).*/\1/p' "$log" |
    awk '/region/ { print; exit } { print }')
if [ -z "$report" ]; then
    echo "no report from the $kind sanitizer:" >&2
    cat "$log" >&2
    exit 1
fi
echo "$report" | fold -s -w 72 | sed 's/ *$//'
