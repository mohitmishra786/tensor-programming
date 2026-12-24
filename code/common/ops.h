/* Element-wise operations, with broadcasting. */
#ifndef TN_OPS_H
#define TN_OPS_H

#include "tensor.h"

/* A view of t with a larger shape. The dimensions are compared from the
   last one backwards. A dimension of size 1, or one that t does not
   have, is repeated: its stride is 0. Read such a view and do not write
   to it. */
tn_status tn_broadcast(tn_tensor *view, const tn_tensor *t, int ndim,
                       const size_t *shape);

typedef enum { TN_ADD, TN_SUB, TN_MUL, TN_DIV } tn_op;

/* out[...] = a[...] op b[...]. a and b are broadcast to the shape of
   out. out may be a or b itself, but must not overlap them in any other
   way. */
tn_status tn_apply(tn_tensor *out, tn_op op, const tn_tensor *a,
                   const tn_tensor *b);

#endif
