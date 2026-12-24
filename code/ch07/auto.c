#include "auto.h"

#include <math.h>

#if defined(__x86_64__)
#define TARGET __attribute__((target("avx2,fma")))
enum { MR = 6, NR = 16 };
#else
#define TARGET
enum { MR = 8, NR = 12 };
#endif

// ANCHOR: auto
TARGET void kernel_auto(size_t k, const float *restrict a,
                        const float *restrict b, float *restrict c,
                        ptrdiff_t rs)
{
    float sum[MR][NR] = { { 0.0f } };
    for (size_t p = 0; p < k; p++, a += MR, b += NR)
        for (int y = 0; y < MR; y++)
            for (int x = 0; x < NR; x++)
                sum[y][x] = fmaf(a[y], b[x], sum[y][x]);
    for (int y = 0; y < MR; y++, c += rs)
        for (int x = 0; x < NR; x++)
            c[x] += sum[y][x];
}
// ANCHOR_END: auto
