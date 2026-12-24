#!/bin/sh
# Prove that a test notices a bug. Changes one library file with a sed
# command, builds the test against the changed copy, and succeeds only
# if the test then fails.
# Usage: check_mutant.sh "CC FLAGS" BUILD_DIR FILE SED_COMMAND SOURCE...
# SOURCE is the test and any other file it needs. A sed command that
# changes nothing is an error, so the check cannot go stale unnoticed.
set -eu
cc=$1 build=$2 file=$3 change=$4
shift 4
dir=$(mktemp -d "$build/mutant.XXXXXX")
trap 'rm -rf "$dir"' EXIT
name=$(basename "$file")
sed "$change" "$file" > "$dir/$name"
if cmp -s "$file" "$dir/$name"; then
    echo "FAIL the change does not apply to $file: $change" >&2
    exit 1
fi
others=$(ls code/common/*.c | grep -v "/$name\$")
$cc -Wno-error "$dir/$name" $others "$@" ${OMP_LIBS:-} -lm -o "$dir/test" 2> "$dir/log" || {
    cat "$dir/log" >&2
    exit 1
}
if "$dir/test" > "$dir/out" 2>&1; then
    echo "FAIL the test does not notice: $change" >&2
    exit 1
fi
echo "noticed: $change"
