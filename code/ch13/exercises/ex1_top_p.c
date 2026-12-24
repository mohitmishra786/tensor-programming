/* Exercise 13.1. Not always the same story.
 *
 * p has the probabilities of n tokens. Keep the tokens with the largest
 * ones until they add up to at least top, and pick one of them at
 * random. A token with twice the probability must be chosen twice as
 * often. Return n if there is no memory.
 *     make exercise CH=13 N=1
 * The starter picks from all tokens, so a very unlikely one can spoil
 * the story.
 */
#include <stddef.h>
#include <stdint.h>

size_t pick(const float *p, size_t n, float top, uint64_t *seed);

/* A random number from 0 up to 1, without 1 (splitmix64) */
static float coin(uint64_t *seed)
{
    uint64_t z = (*seed += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return (float)((z ^ (z >> 31)) >> 40) * 0x1p-24f;
}

size_t pick(const float *p, size_t n, float top, uint64_t *seed)
{
    (void)top;
    float rest = coin(seed);
    for (size_t i = 0; i + 1 < n; i++) {
        rest -= p[i];
        if (rest < 0.0f)
            return i;
    }
    return n - 1;
}
