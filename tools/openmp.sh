#!/bin/sh
# Print the flags that switch on OpenMP: "COMPILE | LINK". Prints nothing
# but the bar if the compiler cannot build an OpenMP program.
# Usage: openmp.sh COMPILER [require]    require: fail if there is none
cc=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cat > "$dir/t.c" <<'END'
#include <omp.h>
int main(void) { return omp_get_max_threads() < 1; }
END
works() {
    # shellcheck disable=SC2086
    $cc $1 "$dir/t.c" $2 -o "$dir/t" > "$dir/log" 2>&1
}
if works -fopenmp -fopenmp; then
    echo "-fopenmp | -fopenmp"
    exit 0
fi
# Apple's Clang knows the pragmas, and tools/install-openmp.sh gets the
# library.
for p in /opt/homebrew/opt/libomp /usr/local/opt/libomp /usr/local; do
    if works "-Xclang -fopenmp -I$p/include" "-L$p/lib -lomp"; then
        echo "-Xclang -fopenmp -I$p/include | -L$p/lib -lomp"
        exit 0
    fi
done
echo "|"
[ "${2:-}" != require ] || { cat "$dir/log" >&2; exit 1; }
