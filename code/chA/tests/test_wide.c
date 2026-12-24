/* Every kernel that this machine can run, against the error bound of
   chapter 2. With NEED="AVX-512 AMX" the test fails if one of the names
   is missing, so that a wrong setup of an emulator is noticed. */
#include "check.h"

#include "../amx.h"
#include "../wide.h"

static int failures;
static char seen[200];

static void saw(const char *name)
{
    strncat(seen, name, sizeof seen - strlen(seen) - 1);
    strncat(seen, ";", sizeof seen - strlen(seen) - 1);
}

/* c is part of a wider matrix. The rest must stay as it was. */
static int product(const wide_kernel *w, size_t m, size_t k, size_t n)
{
    tn_tensor a, b, c, all, before;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ m, k }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ k, n }));
    MUST(tn_create(&all, TN_F32, 2, (size_t[]){ m + 1, n + 3 }));
    MUST(tn_create(&before, TN_F32, 2, (size_t[]){ m + 1, n + 3 }));
    MUST(tn_random(&a, m));
    MUST(tn_random(&b, k));
    MUST(tn_random(&all, n));
    MUST(tn_random(&before, n));
    c = all;
    c.owner = 0;
    c.shape[0] = m;
    c.shape[1] = n;
    MUST(wide_matmul(w, &c, &a, &b));
    tn_tensor c0 = before;
    c0.owner = 0;
    c0.shape[0] = m;
    c0.shape[1] = n;
    int bad = tn_check_matmul(&c, &c0, &a, &b) > 1.0;
    for (size_t i = 0; i <= m; i++)
        for (size_t j = i < m ? n : 0; j < n + 3; j++)
            bad |= *tn_at(&all, i, j) != *tn_at(&before, i, j);
    tn_free(&a);
    tn_free(&b);
    tn_free(&all);
    tn_free(&before);
    return bad;
}

static void test_kernel(const wide_kernel *w)
{
    static const size_t size[] = { 1, 2, 7, 8, 14, 15, 16, 17, 31, 33,
                                   50, 97 };
    enum { S = sizeof size / sizeof *size };
    int bad = 0, count = 0;
    for (size_t i = 0; i < S; i++)
        for (size_t j = 0; j < S; j++, count++)
            bad += product(w, size[i], size[(i + 5 * j) % S], size[j]);
    bad += product(w, 130, 600, 200); /* more than one block */
    count++;
    printf("%-18s tile %2zu x %-3zu  %d of %d products right\n",
           w->name, w->mr, w->nr, count - bad, count);
    failures += bad;
    saw(w->name);
}

static void test_dot(void)
{
    float a[300], b[300];
    int bad = 0;
    for (int i = 0; i < 300; i++) {
        a[i] = (float)(i % 13 - 6);
        b[i] = (float)(i % 7 - 3);
    }
    for (size_t n = 0; n <= 299; n++) {
        float want = 0.0f; /* small integers, so there is no rounding */
        for (size_t i = 0; i < n; i++)
            want += a[i] * b[i];
        a[n] = NAN; /* must not be used */
        bad += wide_dot_mask(a, b, n) != want;
        bad += wide_dot_rest(a, b, n) != want;
        a[n] = (float)((int)n % 13 - 6);
    }
    if (bad)
        printf("FAIL %d dot products\n", bad);
    failures += bad;
}

static void test_amx(void)
{
    enum { K = 192 };
    static int8_t a[32 * K], b[K * 32], grouped[K * 32];
    static int32_t c[32 * 32], want[32 * 32];
    uint32_t r = 1;
    for (int i = 0; i < 32 * K; i++) {
        r = r * 1664525u + 1013904223u;
        a[i] = (int8_t)(r >> 24);
        b[i] = (int8_t)(r >> 16);
    }
    a[0] = b[0] = -128;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            c[i * 32 + j] = want[i * 32 + j] = i - j;
            for (int p = 0; p < K; p++)
                want[i * 32 + j] += a[i * K + p] * b[p * 32 + j];
        }
    amx_group(grouped, b, 32, K, 16);
    amx_group(grouped + 16 * K, b + 16, 32, K, 16);
    amx_kernel(K, a, K, grouped, c);
    int bad = memcmp(c, want, sizeof c) != 0;
    printf("%-18s tile 32 x 32   %s\n", "AMX, int8",
           bad ? "wrong" : "right");
    failures += bad;
    saw("AMX");
}

int main(void)
{
    wide_kernel list[2];
    size_t count = wide_kernels(list);
    for (size_t i = 0; i < count; i++)
        test_kernel(&list[i]);
    if (wide_lanes())
        test_dot();
    if (amx_start()) {
        test_amx();
        amx_stop();
    }
    if (!seen[0])
        puts("no wide vectors on this machine");
    const char *need = getenv("NEED");
    char names[100];
    snprintf(names, sizeof names, "%s", need ? need : "");
    for (char *s = strtok(names, " "); s; s = strtok(NULL, " "))
        if (!strstr(seen, s)) {
            printf("FAIL %s did not run\n", s);
            failures++;
        }
    return failures != 0;
}
