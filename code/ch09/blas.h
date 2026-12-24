/* tn_matmul's work done by the BLAS of this machine: OpenBLAS on Linux,
   Accelerate on macOS. */
#ifndef CH09_BLAS_H
#define CH09_BLAS_H

#include "tensor.h"

// ANCHOR: header
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK /* the names that are not deprecated */
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
// ANCHOR_END: header

/* C = C + A * B, with the stride rule of tn_matmul. */
tn_status blas_matmul(tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b);

/* Use one thread, or as many as the library likes. */
void blas_use_threads(int several);

/* Name and version, and the kernel that it chose. */
const char *blas_describe(void);

#endif
