/* One product, for Cachegrind to count.
   Usage: valgrind --tool=cachegrind --cache-sim=yes \
            --instr-at-start=no misses VARIANT N
   Block sizes are chosen for the simulated caches: L1 of 32 KiB and a
   last level of 512 KiB, which stands for the L2 of a small core.
   The variant "none" sets up the matrices and multiplies nothing. */
#include "variants.h"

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
    if (argc != 3)
        return 2;
    int v = 0;
    while (v < VARIANTS && strcmp(argv[1], variant_name[v]) != 0)
        v++;
    size_t n = strtoul(argv[2], NULL, 10);
    int none = strcmp(argv[1], "none") == 0;
    if ((v == VARIANTS && !none) || n == 0)
        return 2;
    choose_sizes(&(tn_caches){ 32 * 1024, 512 * 1024, 0 });
    tn_tensor a = square(n, 1), b = square(n, 2), c = square(n, 3);
    CACHEGRIND_START_INSTRUMENTATION;
    if (!none)
        run_variant(v, &c, &a, &b);
    CACHEGRIND_STOP_INSTRUMENTATION;
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
