#!/bin/sh
# Print the header that starts every file under results/.
# Usage: tools/machine.sh [compiler] [flags]
#
# CPU model, core count, caches, OS, compiler, flags, commit and date.
# "unknown" means the system does not expose the value. A cache size is
# that of one cache, not the total of the chip.
CC=${1:-cc}
FLAGS=${2:-none}

first() { sed -n 1p; }

if [ "$(uname)" = Darwin ]; then
    cpu=$(sysctl -n machdep.cpu.brand_string)
    cores="$(sysctl -n hw.physicalcpu) physical, $(sysctl -n hw.logicalcpu) logical"
    line=$(sysctl -n hw.cachelinesize)
    # Apple Silicon reports the sizes of the performance cores in perflevel0.
    l1d=$(sysctl -n hw.perflevel0.l1dcachesize 2>/dev/null || sysctl -n hw.l1dcachesize)
    l2=$(sysctl -n hw.perflevel0.l2cachesize 2>/dev/null || sysctl -n hw.l2cachesize)
    l3=$(sysctl -n hw.l3cachesize 2>/dev/null || echo unknown)
    os="macOS $(sw_vers -productVersion), $(uname -m)"
else
    cpu=$(lscpu | sed -n 's/^Model name: *//p' | first)
    # one line per distinct pair of core and socket
    physical=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l | tr -d ' ')
    cores="$physical physical, $(nproc) logical"
    line=$(getconf LEVEL1_DCACHE_LINESIZE)
    cache() { lscpu -B -C=NAME,ONE-SIZE 2>/dev/null | awk -v n="$1" '$1 == n { print $2 }'; }
    l1d=$(cache L1d)
    l2=$(cache L2)
    l3=$(cache L3)
    os="$(. /etc/os-release && echo "$PRETTY_NAME"), Linux $(uname -r), $(uname -m)"
fi

cat <<END
# cpu: ${cpu:-unknown}
# cores: ${cores}
# cache line: ${line:-unknown} bytes
# L1d: ${l1d:-unknown} bytes
# L2: ${l2:-unknown} bytes
# L3: ${l3:-unknown} bytes
# os: ${os}
# compiler: $($CC --version 2>/dev/null | first)
# flags: ${FLAGS}
# commit: ${GITHUB_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}
# date: $(date -u +%Y-%m-%d)
END
