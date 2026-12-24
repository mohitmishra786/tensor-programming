#include "small.h"

// ANCHOR: dot
/* A product has at most 22 bits, so 256 of them fit into the sum. */
int32_t small_dot(const int8_t *w, const int16_t *x, size_t n)
{
    int32_t sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += w[i] * x[i];
    return sum;
}
// ANCHOR_END: dot

// ANCHOR: silu
/* A cell is 1/16 wide, which is 128 units of z. */
int16_t small_silu(const int16_t *table, int16_t z)
{
    if (z < -8 * 2048)
        return 0;
    if (z >= 8 * 2048)
        return z;
    int32_t from = z + 8 * 2048, cell = from / 128, rest = from % 128;
    int32_t rise = table[cell + 1] - table[cell];
    return (int16_t)(table[cell] + shift_round(rise * rest, 7));
}
// ANCHOR_END: silu

// ANCHOR: run
int small_run(const small_net *n, const int16_t *x, int16_t *h,
              int32_t *y)
{
    int best = 0;
    for (int i = 0; i < SMALL_HIDDEN; i++) {
        int32_t z = n->b1[i] + small_dot(n->w1[i], x, SMALL_IN);
        h[i] = small_silu(n->silu, sat16(times(z, n->to_z)));
    }
    for (int c = 0; c < SMALL_CLASSES; c++) {
        y[c] = n->b2[c] + small_dot(n->w2[c], h, SMALL_HIDDEN);
        if (y[c] > y[best])
            best = c;
    }
    return best;
}
// ANCHOR_END: run
