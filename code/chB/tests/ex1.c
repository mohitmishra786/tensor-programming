/* Test for exercise B.1 */
#include "check.h"

int16_t mul_formats(int16_t a, int fa, int16_t b, int fb, int fr);

int main(void)
{
    static const int16_t v[] = { -32768, -32767, -2048, -3, -1, 0, 1,
                                 2, 5, 181, 2047, 12345, 32767 };
    enum { V = sizeof v / sizeof *v };
    for (int fa = 0; fa <= 15; fa++)
        for (int fb = 0; fb <= 15; fb++)
            for (int fr = 0; fr <= 15; fr++)
                for (int i = 0; i < V * V; i++) {
                    int16_t a = v[i / V], b = v[i % V];
                    /* exact: at most 31 + 30 bits, and few of them set
                       below the point */
                    double p = ldexp((double)a * b, fr - fa - fb);
                    double want = floor(p + 0.5);
                    want = fmax(-32768.0, fmin(32767.0, want));
                    int16_t got = mul_formats(a, fa, b, fb, fr);
                    if (got != want) {
                        printf("FAIL %d (%d bits) * %d (%d bits) with "
                               "%d bits is %d, expected %.0f\n", a, fa,
                               b, fb, fr, got, want);
                        return 1;
                    }
                }
    puts("exercise B.1 passed");
    return 0;
}
