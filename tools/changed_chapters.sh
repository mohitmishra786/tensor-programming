#!/bin/sh
# Print the chapters to test as a JSON list, for the CI matrix.
# Usage: changed_chapters.sh all | changed_chapters.sh BASE_COMMIT
# A change to shared files means every chapter. A change without any code
# means the last one, because a pull request to main tests them all.
# Appendices have a letter in place of the number.
set -eu
cd "$(dirname "$0")/.."
all=$(ls -d code/ch[0-9][0-9] code/ch[A-C] 2> /dev/null | sed 's|code/ch||')
pick=$all
if [ "$1" != all ] && git cat-file -e "$1^{commit}" 2> /dev/null; then
    files=$(git diff --name-only "$1" HEAD)
    if ! echo "$files" | grep -qE \
        '^(Makefile|code/common/|tools/[a-z_]*\.sh|\.github/workflows/ci\.yml)'; then
        pick=$(echo "$files" |
               sed -n 's/^\(code\|results\)\/ch\([0-9A-C]*\)\/.*/\2/p' |
               sort -u)
        [ -n "$pick" ] || pick=$(echo "$all" | tail -1)
    fi
fi
echo "$pick" | sed '/^$/d; s/.*/"&"/' | paste -sd, - | sed 's/.*/[&]/'
