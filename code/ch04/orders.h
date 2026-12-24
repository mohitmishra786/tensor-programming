/* The six loop orders of a matrix product, C = C + A * B, for matrices
   whose rows are stored one after the other. */
#ifndef CH04_ORDERS_H
#define CH04_ORDERS_H

#include "check.h"

/* C is m x n, A is m x k, B is k x n. cs, as and bs are the distances
   between rows, in elements. */
typedef void (*order_fn)(size_t m, size_t n, size_t k,
                         float *restrict c, size_t cs,
                         const float *restrict a, size_t as,
                         const float *restrict b, size_t bs);

/* Orders are named as usual: k stands for the index we call p. The last
   one, "ijk_bt", expects B already transposed, n x k. */
enum { ORDERS = 6, WITH_BT = 7 };
typedef struct {
    const char *name;
    order_fn run;
} order;
extern const order orders[WITH_BT];

/* The product with only `part` steps of the outermost loop. */
static inline void run_part(const order *o, size_t part, tn_tensor *c,
                            const tn_tensor *a, const tn_tensor *b)
{
    size_t n = c->shape[1];
    size_t rows = o->name[0] == 'i' ? part : n;
    size_t cols = o->name[0] == 'j' ? part : n;
    size_t inner = o->name[0] == 'k' ? part : n;
    o->run(rows, cols, inner, tn_f32(c), (size_t)c->stride[0], tn_f32(a),
           (size_t)a->stride[0], tn_f32(b), (size_t)b->stride[0]);
}

/* n x n random numbers, with `row` elements from one row to the next. */
static inline tn_tensor padded(size_t n, size_t row, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ n, row }));
    MUST(tn_random(&t, seed));
    t.shape[1] = n;
    return t;
}

#endif
