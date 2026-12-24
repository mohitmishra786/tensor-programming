/* The network of appendix C with integers only. It needs no library and
   no malloc, so the same file runs on the board and in the tests. */
#ifndef CHB_SMALL_H
#define CHB_SMALL_H

#include "fixed.h"

// ANCHOR: small
enum { SMALL_IN = 2, SMALL_HIDDEN = 32, SMALL_CLASSES = 3,
       SMALL_CELLS = 256 };

/* x, z and h are Q4.11: the number is q / 2048, from -16 to 16. */
typedef struct {
    int8_t w1[SMALL_HIDDEN][SMALL_IN];
    int8_t w2[SMALL_CLASSES][SMALL_HIDDEN];
    int32_t b1[SMALL_HIDDEN], b2[SMALL_CLASSES];
    int16_t silu[SMALL_CELLS + 1]; /* from -8 to 8 */
    factor to_z;                   /* from a sum of layer 1 to Q4.11 */
} small_net;
// ANCHOR_END: small

int32_t small_dot(const int8_t *w, const int16_t *x, size_t n);
/* silu(z) for z in Q4.11 */
int16_t small_silu(const int16_t *table, int16_t z);
/* Returns the class of the point x. h has SMALL_HIDDEN elements, and y
   has SMALL_CLASSES. */
int small_run(const small_net *n, const int16_t *x, int16_t *h,
              int32_t *y);

/* One number that depends on every logit, to compare two machines */
static inline uint32_t small_sum(uint32_t sum, const int32_t *y)
{
    for (int c = 0; c < SMALL_CLASSES; c++)
        sum = (sum ^ (uint32_t)y[c]) * 16777619u;
    return sum;
}

#endif
