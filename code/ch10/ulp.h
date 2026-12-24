/* The error of a float in units of the last place. */
#ifndef CH10_ULP_H
#define CH10_ULP_H

#include <math.h>

// ANCHOR: ulps
/* One unit is the distance between two floats of the size of the exact
   result, and at least 2^-149. */
static inline double ulps(float got, double exact)
{
    if (isinf(got) && isinf((float)exact))
        return 0.0;
    int e;
    frexp(exact, &e); /* 2^(e - 1) <= exact < 2^e */
    double unit = ldexp(1.0, e > -125 ? e - 24 : -149);
    return fabs((double)got - exact) / unit;
}
// ANCHOR_END: ulps

#endif
