/* A kernel for any tile, to compare shapes. MR rows, V vectors wide. */
#ifndef CH07_SHAPES_H
#define CH07_SHAPES_H

#include "../ch06/lanes.h"

// ANCHOR: any
#define KERNEL(MR, V)                                                  \
    TARGET static void kernel_##MR##_##V(                              \
        size_t k, const float *a, const float *b, float *c,            \
        ptrdiff_t rs)                                                  \
    {                                                                  \
        vec s[MR][V];                                                  \
        for (int y = 0; y < MR; y++)                                   \
            for (int x = 0; x < V; x++)                                \
                s[y][x] = SET1(0.0f);                                  \
        for (size_t p = 0; p < k; p++, a += MR, b += V * LANES) {      \
            vec bx[V];                                                 \
            for (int x = 0; x < V; x++)                                \
                bx[x] = LOAD(b + x * LANES);                           \
            for (int y = 0; y < MR; y++) {                             \
                vec ay = SET1(a[y]);                                   \
                for (int x = 0; x < V; x++)                            \
                    s[y][x] = FMA(s[y][x], ay, bx[x]);                 \
            }                                                          \
        }                                                              \
        for (int y = 0; y < MR; y++, c += rs)                          \
            for (int x = 0; x < V; x++)                                \
                STORE(c + x * LANES,                                   \
                      ADD(LOAD(c + x * LANES), s[y][x]));              \
    }
// ANCHOR_END: any

#endif
