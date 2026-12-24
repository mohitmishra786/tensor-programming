/* What this machine looks like. */
#ifndef TN_CPU_H
#define TN_CPU_H

#include <stddef.h>

/* Data cache sizes in bytes, as one core sees them. */
typedef struct {
    size_t l1, l2, l3; /* l3 is 0 when the system reports none */
} tn_caches;

/* Ask the operating system. Falls back to 32 KiB and 256 KiB. On Linux
   this reads files, which takes longer than a small matrix product. */
tn_caches tn_ask_cache_sizes(void);

/* The same, and each thread asks only once. */
tn_caches tn_cache_sizes(void);

/* Instructions that some processors have and others lack. */
typedef struct {
    int vnni;    /* x86: vpdpbusd with 256 bits */
    int dotprod; /* Arm: sdot */
    int i8mm;    /* Arm: smmla */
} tn_features;

/* Asks the processor once and remembers the answer. */
tn_features tn_cpu_features(void);

#endif
