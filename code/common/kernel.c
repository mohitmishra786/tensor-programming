#include "pack.h"

// ANCHOR: current
const tn_kernel *tn_current_kernel(void)
{
    static const tn_kernel plain = { TN_MR, TN_NR, tn_kernel_c };
#if defined(__x86_64__)
    static const tn_kernel avx2 = { 6, 16, tn_kernel_avx2 };
    if (tn_current_isa() == TN_ISA_AVX2)
        return &avx2;
#elif defined(__aarch64__)
    static const tn_kernel neon = { 8, 12, tn_kernel_neon };
    if (tn_current_isa() == TN_ISA_NEON)
        return &neon;
#endif
    return &plain;
}
// ANCHOR_END: current
