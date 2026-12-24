/* Exercise 4.1. The best inner loop for any layout.
 *
 * lines_per_step returns how many new cache lines one step of the inner
 * loop touches on average, in all three matrices together, if the inner
 * loop is `loop`, one of 'i', 'j' and 'p'. A line has 64 bytes. Ignore
 * lines that are still in the cache from earlier loops.
 *
 * best_inner_loop returns the loop with the fewest lines.
 *     make exercise CH=04 N=1
 * The starter knows the answer for matrices stored by rows only.
 */
#include "tensor.h"

double lines_per_step(char loop, const tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b);
char best_inner_loop(const tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b);

double lines_per_step(char loop, const tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b)
{
    (void)c, (void)a, (void)b;
    return loop == 'i' ? 2 : loop == 'j' ? 0.125 : 1.0625;
}

char best_inner_loop(const tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b)
{
    (void)c, (void)a, (void)b;
    return 'j';
}
