/* Memory from one fixed array, given back all at once. */
#ifndef CHB_ARENA_H
#define CHB_ARENA_H

#include <stddef.h>
#include <stdint.h>

// ANCHOR: arena
typedef struct {
    unsigned char *start; /* a multiple of 8 */
    size_t size, used, most;
} arena;

/* Returns NULL when the rest is too small. Set used to an earlier value
   to give back everything that was taken since then. */
static inline void *arena_take(arena *a, size_t bytes)
{
    size_t from = (a->used + 7) / 8 * 8;
    if (from > a->size || bytes > a->size - from)
        return NULL;
    a->used = from + bytes;
    if (a->used > a->most)
        a->most = a->used;
    return a->start + from;
}
// ANCHOR_END: arena

#endif
