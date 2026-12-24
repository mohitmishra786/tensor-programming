/* Exercise 12.1. How large is the cache?
 *
 * Return the bytes that the keys and values of all layers need for the
 * full context, or 0 if the number does not fit in size_t.
 * number_size is the size of one number, 4 for f32 and 2 for f16.
 *     make exercise CH=12 N=1
 * The starter counts the keys of one head in one layer.
 */
#include "transformer.h"

size_t cache_bytes(const tn_config *c, size_t number_size);

size_t cache_bytes(const tn_config *c, size_t number_size)
{
    return c->context * (c->dim / c->heads) * number_size;
}
