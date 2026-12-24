/* Solution 12.1.
 *
 * Every layer stores a key and a value for each token and each head
 * that has its own. One of them has dim / heads numbers.
 *
 * The common wrong answer uses heads in place of kv_heads. That is
 * right for older models. Many newer ones share the keys and values between
 * several heads, just to make this cache smaller.
 */
#include "transformer.h"

size_t cache_bytes(const tn_config *c, size_t number_size);

// ANCHOR: solution
size_t cache_bytes(const tn_config *c, size_t number_size)
{
    size_t bytes = 2 * number_size;
    if (!tn_mul_size(bytes, c->dim / c->heads, &bytes)
        || !tn_mul_size(bytes, c->kv_heads, &bytes)
        || !tn_mul_size(bytes, c->context, &bytes)
        || !tn_mul_size(bytes, c->layers, &bytes))
        return 0;
    return bytes;
}
// ANCHOR_END: solution
