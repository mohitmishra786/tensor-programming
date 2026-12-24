/* Exercise B.1. A product with three formats.
 *
 * a has fa bits after the point, b has fb, and the result should have
 * fr. All three are 0 to 15. Round to the nearest number, a half up,
 * and return the largest or smallest int16_t if the result does not fit.
 *     make exercise CH=B N=1
 * The starter works only if fr is smaller than fa + fb, cuts the rest
 * off, and does not saturate.
 */
#include <stdint.h>

int16_t mul_formats(int16_t a, int fa, int16_t b, int fb, int fr);

int16_t mul_formats(int16_t a, int fa, int16_t b, int fb, int fr)
{
    return (int16_t)((int64_t)a * b >> (fa + fb - fr));
}
