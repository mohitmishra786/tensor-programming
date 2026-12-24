/* The gradient by trying: move one weight and look at the loss. */
#ifndef CHC_NUMERIC_H
#define CHC_NUMERIC_H

#include "check.h"
#include "net.h"

typedef double loss_fn(const net *n, const tn_tensor *x,
                       const int *label);

// ANCHOR: slope
/* The slope of the loss at one weight, from both sides of it. w + h is
   rounded to a float, so use the distance that is really there. */
static inline double slope_at(loss_fn *loss, net *n, float *w, float h,
                              const tn_tensor *x, const int *label)
{
    float old = *w, right = old + h, left = old - h;
    *w = right;
    double up = loss(n, x, label);
    *w = left;
    double down = loss(n, x, label);
    *w = old;
    return (up - down) / ((double)right - (double)left);
}
// ANCHOR_END: slope

/* The largest difference between g and the slopes, relative to the
   largest slope of this tensor. A NaN counts as infinitely wrong, since
   fmax would drop it. */
static inline double worst(loss_fn *loss, net *n, tn_tensor *w,
                           const tn_tensor *g, float h,
                           const tn_tensor *x, const int *label)
{
    double most = 0.0, size = 0.0;
    for (size_t i = 0; i < tn_count(w); i++) {
        double s = slope_at(loss, n, tn_f32(w) + i, h, x, label);
        double error = fabs(s - (double)tn_f32(g)[i]);
        if (!isfinite(error))
            return INFINITY;
        most = fmax(most, error);
        size = fmax(size, fabs(s));
    }
    return most / size;
}

#endif
