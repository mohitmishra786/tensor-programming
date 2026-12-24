/* Exercise 9.3. Why does the library win at 1 x 768 x 768?
 *
 * On the EPYC 9V45, a row of 768 floats times a 768 x 768 matrix runs
 * at 10 GFLOPS with our product and at 45 with OpenBLAS. At n = 960
 * the factor between the two is only 2.
 *
 * Our product packs. It copies every element of A and of B once. (That
 * is right as long as n is at most nc. Otherwise it copies A again for
 * every further block of B.) Return the number of copied floats for
 * each multiply-add of an m x k times k x n product, and 0 if there is
 * nothing to multiply.
 *     make exercise CH=09 N=3
 * Then compare both sizes, and explain the result.
 * The starter says that packing is free.
 */
#include <stddef.h>

double copies(size_t m, size_t k, size_t n);

double copies(size_t m, size_t k, size_t n)
{
    (void)m;
    (void)k;
    (void)n;
    return 0.0;
}
