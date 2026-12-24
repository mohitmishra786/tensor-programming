/* Exercise 9.1: choose who does the work. */
#ifndef CH09_BACKEND_H
#define CH09_BACKEND_H

#include "tensor.h"

// ANCHOR: product
/* C = C + A * B, whoever computes it. */
typedef tn_status tn_product(tn_tensor *c, const tn_tensor *a,
                             const tn_tensor *b);

tn_product *choose_product(const char *name);
// ANCHOR_END: product

#endif
