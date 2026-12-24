/* Exercise A.1. The mask for a piece of a row.
 *
 * A row has n floats, and a vector has 16 lanes. Return the mask for
 * the vector that starts at element `from`: bit i is 1 if element
 * from + i exists. The vector may start behind the end of the row.
 *     make exercise CH=A N=1
 * The starter is right only if fewer than 16 elements are left.
 */
#include <stddef.h>
#include <stdint.h>

uint16_t row_mask(size_t n, size_t from);

uint16_t row_mask(size_t n, size_t from)
{
    return (uint16_t)((1u << ((n - from) % 32)) - 1);
}
