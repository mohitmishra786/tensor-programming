#include "isa.h"

#include <stdatomic.h>

// ANCHOR: best
tn_isa tn_best_isa(void)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return TN_ISA_AVX2;
#elif defined(__aarch64__)
    return TN_ISA_NEON;
#endif
    return TN_ISA_C;
}
// ANCHOR_END: best

static atomic_int current = -1; /* -1 means not decided yet */

/* A function of its own, because `old` needs an address. With one in
   tn_current_isa, which every kernel calls, a test of appendix B was
   not ready after 7 minutes on Arm with the AddressSanitizer of GCC 13.
   Like this it takes 12 seconds. */
static __attribute__((noinline)) int decide(void)
{
    int old = -1, best = (int)tn_best_isa();
    /* keep the choice of another thread, if there is one */
    return atomic_compare_exchange_strong(&current, &old, best) ? best
                                                                : old;
}

tn_isa tn_current_isa(void)
{
    int isa = atomic_load_explicit(&current, memory_order_relaxed);
    return (tn_isa)(isa < 0 ? decide() : isa);
}

tn_status tn_use_isa(tn_isa isa)
{
    if (isa != TN_ISA_C && isa != tn_best_isa())
        return TN_ERR_ARG;
    atomic_store(&current, (int)isa);
    return TN_OK;
}

const char *tn_isa_name(tn_isa isa)
{
    static const char *const name[] = { "plain C", "AVX2", "NEON" };
    return name[isa];
}
