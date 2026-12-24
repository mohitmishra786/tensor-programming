#include "orders.h"

// ANCHOR: orders
#define FOR(x, count) for (size_t x = 0; x < (count); x++)

#define ORDER(name, outer, middle, inner)                    \
    static void name(size_t m, size_t n, size_t k,           \
                     float *restrict c, size_t cs,           \
                     const float *restrict a, size_t as,     \
                     const float *restrict b, size_t bs)     \
    {                                                        \
        outer middle inner                                   \
            c[i * cs + j] += a[i * as + p] * b[p * bs + j];  \
    }

ORDER(ijk, FOR(i, m), FOR(j, n), FOR(p, k))
ORDER(jik, FOR(j, n), FOR(i, m), FOR(p, k))
ORDER(ikj, FOR(i, m), FOR(p, k), FOR(j, n))
ORDER(kij, FOR(p, k), FOR(i, m), FOR(j, n))
ORDER(jki, FOR(j, n), FOR(p, k), FOR(i, m))
ORDER(kji, FOR(p, k), FOR(j, n), FOR(i, m))
// ANCHOR_END: orders

// ANCHOR: transposed
/* As ijk, but b holds B transposed: row j of b is column j of B. */
static void ijk_bt(size_t m, size_t n, size_t k,
                   float *restrict c, size_t cs,
                   const float *restrict a, size_t as,
                   const float *restrict b, size_t bs)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++)
            for (size_t p = 0; p < k; p++)
                c[i * cs + j] += a[i * as + p] * b[j * bs + p];
}
// ANCHOR_END: transposed

const order orders[WITH_BT] = {
    { "ijk", ijk }, { "jik", jik }, { "ikj", ikj }, { "kij", kij },
    { "jki", jki }, { "kji", kji }, { "ijk_bt", ijk_bt },
};
