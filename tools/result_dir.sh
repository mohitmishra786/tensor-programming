#!/bin/sh
# Print the directory for the results of a chapter on this machine, for
# example results/ch05/neoverse-n2. Usage: result_dir.sh CHAPTER
set -eu
cpu=$("$(dirname "$0")/machine.sh" | sed -n 's/^# cpu: //p' |
      tr 'A-Z' 'a-z' |
      sed -e 's/([^)]*)//g' -e 's/ @.*//' -e 's/[0-9]*-core processor//' \
          -e 's/ cpu$//' -e 's/[^a-z0-9]\{1,\}/-/g' -e 's/-$//')
test -n "$cpu"
echo "results/ch$1/$cpu"
