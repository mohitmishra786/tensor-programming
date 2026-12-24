/* Solution 6.2.
 *
 * With AVX2 the mask comes from a table of LANES ones and LANES zeros. A
 * load that starts n entries before the zeros gives n ones. The masked
 * load does not touch the other lanes, not even to check whether the
 * memory is there.
 *
 * With NEON the elements go through a small array that is zero at the
 * end.
 *
 * The common wrong answer loads a whole vector and sets the surplus lanes
 * to zero afterwards. The result is right, but the load has already read
 * past the end.
 */
#include "../lanes.h"

float dot_tail(const float *x, const float *y, size_t n);

TARGET static vec first(const float *p, size_t n)
{
#if defined(__x86_64__)
    static const int mask[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    __m256i m = _mm256_loadu_si256(
        (const __m256i *)(const void *)(mask + 8 - n));
    return _mm256_maskload_ps(p, m);
#else
    float lane[LANES] = { 0.0f };
    for (size_t i = 0; i < n; i++)
        lane[i] = p[i];
    return LOAD(lane);
#endif
}

TARGET float dot_tail(const float *x, const float *y, size_t n)
{
    return sum_all(FMA(SET1(0.0f), first(x, n), first(y, n)));
}
