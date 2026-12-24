#!/bin/sh
# Print the flags that link a BLAS with cblas_sgemm: Accelerate on
# macOS, OpenBLAS elsewhere. Prints nothing if there is none.
# Usage: blas.sh COMPILER [require]    require: fail if there is none
cc=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [ "$(uname)" = Darwin ]; then
    link="-framework Accelerate" header="Accelerate/Accelerate.h"
else
    link="-lopenblas" header="cblas.h"
fi
cat > "$dir/t.c" <<END
#define ACCELERATE_NEW_LAPACK
#include <$header>
int main(void)
{
    float a = 2, b = 3, c = 0;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1,
                1, &a, 1, &b, 1, 0, &c, 1);
    return c != 6;
}
END
# shellcheck disable=SC2086
if $cc "$dir/t.c" $link -o "$dir/t" > "$dir/log" 2>&1; then
    echo "$link"
    exit 0
fi
[ "${2:-}" != require ] || { cat "$dir/log" >&2; exit 1; }
