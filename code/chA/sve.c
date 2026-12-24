/* SVE: vectors with a length that the processor chooses, 128 to 2048
   bits. SME: a matrix as a register. */
#include "wide.h"

#if defined(__aarch64__) && defined(__linux__)
#include <arm_sve.h>
#include <stdio.h>
#include <sys/auxv.h>

#define SVE __attribute__((target("+sve")))

// ANCHOR: rows
/* W is the number of floats in a vector. */
#define ZERO(y)                                                      \
    svfloat32_t s##y##0 = svdup_f32(0.0f), s##y##1 = s##y##0,        \
                s##y##2 = s##y##0
#define ROW(y, v, l)                                                 \
    s##y##0 = svmla_lane_f32(s##y##0, b0, v, l);                     \
    s##y##1 = svmla_lane_f32(s##y##1, b1, v, l);                     \
    s##y##2 = svmla_lane_f32(s##y##2, b2, v, l)
#define PUT(p, c, s) \
    svst1_f32(p, c, svadd_f32_x(p, svld1_f32(p, c), s))
#define ADD(y)                                                       \
    if (y < m) {                                                     \
        PUT(p0, c, s##y##0);                                         \
        PUT(p1, c + W, s##y##1);                                     \
        PUT(p2, c + 2 * W, s##y##2);                                 \
        c += rs;                                                     \
    }
// ANCHOR_END: rows

// ANCHOR: kernel
SVE static void run_sve(size_t k, const float *a, const float *b,
                        float *c, ptrdiff_t rs, size_t m, size_t n)
{
    const size_t W = svcntw();
    svbool_t all = svptrue_b32();
    svbool_t p0 = svwhilelt_b32_u64(0, n);
    svbool_t p1 = svwhilelt_b32_u64(W, n);
    svbool_t p2 = svwhilelt_b32_u64(2 * W, n);
    ZERO(0); ZERO(1); ZERO(2); ZERO(3);
    ZERO(4); ZERO(5); ZERO(6); ZERO(7);
    for (size_t p = 0; p < k; p++, a += 8, b += 3 * W) {
        svfloat32_t a0 = svld1rq_f32(all, a);
        svfloat32_t a1 = svld1rq_f32(all, a + 4);
        svfloat32_t b0 = svld1_f32(all, b), b1 = svld1_f32(all, b + W),
                    b2 = svld1_f32(all, b + 2 * W);
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
    }
    ADD(0) ADD(1) ADD(2) ADD(3) ADD(4) ADD(5) ADD(6) ADD(7)
}
// ANCHOR_END: kernel

// ANCHOR: dot
SVE static float dot_mask(const float *a, const float *b, size_t n)
{
    svfloat32_t sum = svdup_f32(0.0f);
    for (size_t i = 0; i < n; i += svcntw()) {
        svbool_t p = svwhilelt_b32_u64(i, n);
        sum = svmla_f32_m(p, sum, svld1_f32(p, a + i),
                          svld1_f32(p, b + i));
    }
    return svaddv_f32(svptrue_b32(), sum);
}
// ANCHOR_END: dot

SVE static float dot_rest(const float *a, const float *b, size_t n)
{
    svfloat32_t sum = svdup_f32(0.0f);
    svbool_t all = svptrue_b32();
    size_t i = 0, w = svcntw();
    for (; i + w <= n; i += w)
        sum = svmla_f32_x(all, sum, svld1_f32(all, a + i),
                          svld1_f32(all, b + i));
    float s = svaddv_f32(all, sum);
    for (; i < n; i++)
        s += a[i] * b[i];
    return s;
}

/* smstart and smstop set every vector register to 0. */
#define CLOBBERS                                                     \
    "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",  \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",     \
    "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",   \
    "v26", "v27", "v28", "v29", "v30", "v31"

// ANCHOR: sme
/* One tile of ZA: as many rows and columns as a vector has floats */
static void run_sme(size_t k, const float *a, const float *b, float *c,
                    ptrdiff_t rs, size_t m, size_t n)
{
    __asm__ volatile(
        ".arch_extension sme            \n"
        "smstart                        \n" /* ZA and long vectors on */
        "ptrue   p0.s                   \n"
        "whilelt p1.s, xzr, %[n]        \n"
        "zero    {za}                   \n"
        "1: ld1w {z0.s}, p0/z, [%[a]]   \n" /* mr floats of A */
        "ld1w    {z1.s}, p0/z, [%[b]]   \n" /* nr floats of B */
        "fmopa   za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "addvl   %[a], %[a], #1         \n"
        "addvl   %[b], %[b], #1         \n"
        "subs    %[k], %[k], #1         \n"
        "b.ne    1b                     \n"
        "mov     w12, #0                \n"
        "2: mov  z0.s, p0/m, za0h.s[w12, 0]\n" /* row w12 of ZA */
        "ld1w    {z1.s}, p1/z, [%[c]]   \n"
        "fadd    z0.s, z0.s, z1.s       \n"
        "st1w    {z0.s}, p1, [%[c]]     \n"
        "add     %[c], %[c], %[step]    \n"
        "add     w12, w12, #1           \n"
        "cmp     x12, %[m]              \n"
        "b.ne    2b                     \n"
        "smstop                         \n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [k] "+r"(k)
        : [step] "r"(rs * 4), [m] "r"(m), [n] "r"(n) : "x12", CLOBBERS);
}
// ANCHOR_END: sme

SVE static size_t sve_lanes(void)
{
    return svcntw();
}

static size_t sme_lanes(void)
{
    size_t bytes;
    __asm__(".arch_extension sme\nrdsvl %0, #1" : "=r"(bytes));
    return bytes / 4;
}

size_t wide_lanes(void)
{
    return getauxval(AT_HWCAP) >> 22 & 1 ? sve_lanes() : 0;
}

size_t wide_kernels(wide_kernel list[2])
{
    size_t count = 0, w = wide_lanes();
    if (w) {
        wide_kernel *k = &list[count++];
        *k = (wide_kernel){ "", 8, 3 * w, run_sve };
        snprintf(k->name, sizeof k->name, "SVE, %d bits", (int)w * 32);
    }
    if (getauxval(AT_HWCAP2) >> 23 & 1) { /* SME */
        wide_kernel *k = &list[count++];
        w = sme_lanes();
        *k = (wide_kernel){ "", w, w, run_sme };
        snprintf(k->name, sizeof k->name, "SME, %d bits", (int)w * 32);
    }
    return count;
}

float wide_dot_mask(const float *a, const float *b, size_t n)
{
    return wide_lanes() ? dot_mask(a, b, n) : 0.0f;
}

float wide_dot_rest(const float *a, const float *b, size_t n)
{
    return wide_lanes() ? dot_rest(a, b, n) : 0.0f;
}

#define STEP(i) s##i = svmla_f32_x(all, s##i, vx, vy)
SVE static float peak(size_t steps, float x, float y)
{
    svbool_t all = svptrue_b32();
    svfloat32_t vx = svdup_f32(x), vy = svdup_f32(y);
    svfloat32_t s0 = vx, s1 = vx, s2 = vx, s3 = vx, s4 = vx, s5 = vx;
    svfloat32_t s6 = vx, s7 = vx, s8 = vx, s9 = vx, s10 = vx, s11 = vx;
    for (size_t i = 0; i < steps; i++) {
        STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5);
        STEP(6); STEP(7); STEP(8); STEP(9); STEP(10); STEP(11);
        /* so that the compiler keeps every step */
        __asm__ volatile("" : "+w"(vx), "+w"(vy));
    }
    float sum = svaddv_f32(all, s0) + svaddv_f32(all, s1);
    sum += svaddv_f32(all, s2) + svaddv_f32(all, s3);
    sum += svaddv_f32(all, s4) + svaddv_f32(all, s5);
    sum += svaddv_f32(all, s6) + svaddv_f32(all, s7);
    sum += svaddv_f32(all, s8) + svaddv_f32(all, s9);
    return sum + svaddv_f32(all, s10) + svaddv_f32(all, s11);
}

float wide_peak(size_t steps, float x, float y)
{
    return wide_lanes() ? peak(steps, x, y) : 0.0f;
}
#endif
