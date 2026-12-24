/* The packed product with one of its loops split among threads. These
   are the versions that the library does not use. */
#ifndef CH08_SPLITS_H
#define CH08_SPLITS_H

#include "pack.h"

/* Loop 1: every thread computes some columns of C, all on its own. */
void split_columns(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                   int threads);
/* Loop 3, the first attempt: every thread takes blocks of A. */
void split_blocks(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                  int threads);
/* Loop 4: every thread takes slivers of the packed block of B. */
void split_slivers(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                   int threads);

#endif
