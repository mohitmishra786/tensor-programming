/* Add up a matrix of 1024 x 1024 floats, by rows or by columns, for
   Cachegrind and perf to count. Usage: walk rows|columns|none */
#include "check.h"

#if defined(__has_include)
#if __has_include(<valgrind/cachegrind.h>)
#include <valgrind/cachegrind.h>
#endif
#endif
#ifndef CACHEGRIND_START_INSTRUMENTATION
#ifdef NEED_CACHEGRIND
#error "valgrind/cachegrind.h is missing or older than Valgrind 3.22"
#endif
#define CACHEGRIND_START_INSTRUMENTATION ((void)0)
#define CACHEGRIND_STOP_INSTRUMENTATION ((void)0)
#endif

int main(int argc, char **argv)
{
    enum { N = 1024 };
    const char *how = argc > 1 ? argv[1] : "none";
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ N, N }));
    MUST(tn_random(&t, 1));
    if (strcmp(how, "columns") == 0) {
        tn_tensor v;
        MUST(tn_transpose(&v, &t, 0, 1));
        t.stride[0] = v.stride[0];
        t.stride[1] = v.stride[1];
    }
    float sum = 0.0f;
    CACHEGRIND_START_INSTRUMENTATION;
    // ANCHOR: walk
    if (strcmp(how, "none") != 0)
        for (size_t i = 0; i < N; i++) {
            const float *row = tn_at(&t, i, 0);
            for (size_t j = 0; j < N; j++)
                sum += row[(ptrdiff_t)j * t.stride[1]];
        }
    // ANCHOR_END: walk
    CACHEGRIND_STOP_INSTRUMENTATION;
    printf("%g\n", sum);
    tn_free(&t);
    return 0;
}
