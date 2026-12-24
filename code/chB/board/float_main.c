/* The same network in f32. The Cortex-M3 has no instructions for
   floats, so each operation calls the library of the compiler. */
#include <math.h>

#include "../small.h"
#include "board.h"
#include "weights.h"

float float_dot(const float *w, const float *x, size_t n);

// ANCHOR: dot
float float_dot(const float *w, const float *x, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += w[i] * x[i];
    return sum;
}
// ANCHOR_END: dot

int main(void)
{
    static float h[SMALL_HIDDEN];
    uint32_t right = 0;
    for (int i = 0; i < POINTS; i++) {
        float x[SMALL_IN], y[SMALL_CLASSES];
        int best = 0;
        for (int k = 0; k < SMALL_IN; k++)
            x[k] = (float)points[i][k] / 2048.0f;
        for (int j = 0; j < SMALL_HIDDEN; j++) {
            float z = float_b1[j]
                      + float_dot(float_w1 + j * SMALL_IN, x, SMALL_IN);
            h[j] = z / (1.0f + expf(-z));
        }
        for (int c = 0; c < SMALL_CLASSES; c++) {
            y[c] = float_b2[c] + float_dot(float_w2 + c * SMALL_HIDDEN,
                                           h, SMALL_HIDDEN);
            if (y[c] > y[best])
                best = c;
        }
        right += best == labels[i];
    }
    put("points       ");
    put_number(POINTS);
    put("\nright        ");
    put_number(right);
    put("\nstack        ");
    put_number(stack_used());
    put(" bytes\n");
    return right < POINTS * 9 / 10;
}
