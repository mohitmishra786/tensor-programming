/* Which instructions the kernels may use. Decided at run time. */
#ifndef TN_ISA_H
#define TN_ISA_H

#include "tensor.h"

typedef enum {
    TN_ISA_C,    /* plain C, works everywhere */
    TN_ISA_AVX2, /* x86-64 with AVX2 and FMA */
    TN_ISA_NEON  /* 64-bit Arm, where NEON is always there */
} tn_isa;

/* The best one that this processor and operating system support. */
tn_isa tn_best_isa(void);

/* The one in use. It is the best one until tn_use_isa changes it. */
tn_isa tn_current_isa(void);

/* Choose TN_ISA_C or the best one, for tests and measurements. */
tn_status tn_use_isa(tn_isa isa);

const char *tn_isa_name(tn_isa isa);

#endif
