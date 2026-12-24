#include "cpu.h"

#include <stdatomic.h>
#include <stdio.h>

#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>

static size_t ask(const char *name)
{
    long long value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0)
        return 0;
    return (size_t)value;
}

static void read_caches(tn_caches *c)
{
    /* perflevel0 is the performance cores of Apple Silicon */
    c->l1 = ask("hw.perflevel0.l1dcachesize");
    c->l2 = ask("hw.perflevel0.l2cachesize");
    if (c->l1 == 0)
        c->l1 = ask("hw.l1dcachesize");
    if (c->l2 == 0)
        c->l2 = ask("hw.l2cachesize");
    c->l3 = ask("hw.l3cachesize");
}
#else
/* Linux lists the caches of a core as index0, index1 and so on. */
static int read_word(int index, const char *file, char word[32])
{
    char path[96];
    snprintf(path, sizeof path,
             "/sys/devices/system/cpu/cpu0/cache/index%d/%s", index,
             file);
    FILE *f = fopen(path, "r");
    if (f == NULL)
        return 0;
    int ok = fscanf(f, "%31s", word) == 1;
    fclose(f);
    return ok;
}

static void read_caches(tn_caches *c)
{
    char level[32], type[32], size[32];
    for (int i = 0; read_word(i, "level", level)
                    && read_word(i, "type", type)
                    && read_word(i, "size", size); i++) {
        size_t kib;
        if (type[0] == 'I' || sscanf(size, "%zuK", &kib) != 1)
            continue;
        if (level[0] == '1')
            c->l1 = kib * 1024;
        else if (level[0] == '2')
            c->l2 = kib * 1024;
        else if (level[0] == '3')
            c->l3 = kib * 1024;
    }
}
#endif

tn_caches tn_ask_cache_sizes(void)
{
    tn_caches c = { 0, 0, 0 };
    read_caches(&c);
    if (c.l1 == 0)
        c.l1 = 32 * 1024;
    if (c.l2 == 0)
        c.l2 = 256 * 1024;
    return c;
}

// ANCHOR: remember
tn_caches tn_cache_sizes(void)
{
    static _Thread_local tn_caches known; /* zero at first */
    if (known.l1 == 0)
        known = tn_ask_cache_sizes();
    return known;
}
// ANCHOR_END: remember

// ANCHOR: features
static tn_features ask_features(void)
{
    tn_features f = { 0, 0, 0 };
#if defined(__x86_64__)
    f.vnni = __builtin_cpu_supports("avx512vnni")
             && __builtin_cpu_supports("avx512vl");
#elif defined(__linux__) && defined(__aarch64__)
    f.dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    f.i8mm = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof value;
    f.dotprod = sysctlbyname("hw.optional.arm.FEAT_DotProd", &value,
                             &size, NULL, 0) == 0 && value;
    value = 0;
    f.i8mm = sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size,
                          NULL, 0) == 0 && value;
#endif
    return f;
}
// ANCHOR_END: features

tn_features tn_cpu_features(void)
{
    static atomic_int known; /* 0 at first, then 8 and the three bits */
    int k = atomic_load_explicit(&known, memory_order_relaxed);
    if (k == 0) {
        tn_features f = ask_features();
        k = 8 | f.vnni | f.dotprod << 1 | f.i8mm << 2;
        atomic_store_explicit(&known, k, memory_order_relaxed);
    }
    return (tn_features){ k & 1, k >> 1 & 1, k >> 2 & 1 };
}
