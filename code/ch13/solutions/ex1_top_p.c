/* Solution 13.1.
 *
 * Sort the tokens by probability, and add up until the sum reaches top.
 * The tokens that are left out have a share of the coin too, so the
 * coin is stretched over the sum of the ones that stay.
 *
 * The common wrong answer forgets that. A coin of 0.95 with a sum of
 * 0.85 runs past the end of the list, and the last token of the list is
 * chosen too often. Another one stops before the token that crosses the
 * limit. If the first token has 0.95 and top is 0.9, nothing is left.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

size_t pick(const float *p, size_t n, float top, uint64_t *seed);

/* A random number from 0 up to 1, without 1 (splitmix64) */
static float coin(uint64_t *seed)
{
    uint64_t z = (*seed += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return (float)((z ^ (z >> 31)) >> 40) * 0x1p-24f;
}

typedef struct {
    float p;
    size_t token;
} item;

/* The largest first. Equal ones keep their order. */
static int compare(const void *x, const void *y)
{
    const item *a = x, *b = y;
    if (a->p != b->p)
        return a->p < b->p ? 1 : -1;
    return a->token < b->token ? -1 : 1;
}

// ANCHOR: solution
size_t pick(const float *p, size_t n, float top, uint64_t *seed)
{
    item *all = malloc(n * sizeof *all);
    if (all == NULL)
        return n;
    for (size_t i = 0; i < n; i++)
        all[i] = (item){ p[i], i };
    qsort(all, n, sizeof *all, compare);
    size_t kept = 0;
    float sum = 0.0f;
    while (kept < n && sum < top)
        sum += all[kept++].p;
    float rest = coin(seed) * sum;
    size_t i = 0;
    while (i + 1 < kept && rest >= all[i].p)
        rest -= all[i++].p;
    size_t token = all[i].token;
    free(all);
    return token;
}
// ANCHOR_END: solution
