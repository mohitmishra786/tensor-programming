/* An aligned load from an address that is not aligned. */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "isa.h"

#if defined(__x86_64__)
#include <immintrin.h>

// ANCHOR: aligned
__attribute__((target("avx2"))) static void
copy(float *to, const float *from, size_t n)
{
    for (size_t i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(to + i, _mm256_load_ps(from + i));
}
// ANCHOR_END: aligned

static void stop(int signal)
{
    static const char text[] = "stopped by SIGSEGV\n";
    (void)signal;
    if (write(1, text, sizeof text - 1) < 0)
        _exit(2);
    _exit(0);
}

int main(void)
{
    float *x = aligned_alloc(64, 128), y[24];
    if (x == NULL || tn_best_isa() != TN_ISA_AVX2)
        return 1;
    for (int i = 0; i < 32; i++)
        x[i] = (float)i;
    signal(SIGSEGV, stop);
    copy(y, x, 24);
    printf("from x + 0: %g to %g\n", y[0], y[23]);
    fflush(stdout);
    copy(y, x + 1, 24);
    printf("from x + 1: %g to %g\n", y[0], y[23]);
    free(x);
    return 0;
}
#else
int main(void)
{
    puts("this instruction set has no aligned loads");
    return 0;
}
#endif
