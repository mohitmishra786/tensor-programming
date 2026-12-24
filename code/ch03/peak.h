/* A loop that does nothing but fused multiply-adds on registers. The
   instructions are explained in chapter 6. */
#ifndef CH03_PEAK_H
#define CH03_PEAK_H

#include <stddef.h>

/* Lanes of float in one vector, 0 if this machine lacks the
   instructions. */
int peak_lanes(void);

/* Accumulators that peak_many uses. */
int peak_accumulators(void);

/* Do s = s + x * y `steps` times, in one register. */
float peak_one(size_t steps, float x, float y);

/* The same with many registers, each `steps` times. Returns the sum of
   the first lanes. */
float peak_many(size_t steps, float x, float y);

/* `count` additions, each of which needs the result of the last. One
   addition takes one cycle. count is a multiple of 16. */
unsigned long add_chain(size_t count);

#endif
