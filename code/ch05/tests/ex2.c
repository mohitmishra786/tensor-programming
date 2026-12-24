/* Test for exercise 5.2: pack a view, and compare with tn_pack_b on a
   plain copy of the same values. */
#include "check.h"
#include "pack.h"

void pack_b_strided(float *dst, const float *b, ptrdiff_t rs,
                    ptrdiff_t cs, size_t k, size_t n);

static int compare(const tn_tensor *view, const char *what)
{
    size_t k = view->shape[0], n = view->shape[1];
    size_t size = k * ((n + TN_NR - 1) / TN_NR * TN_NR);
    tn_tensor copy, want, got;
    MUST(tn_create(&copy, TN_F32, 2, (size_t[]){ k, n }));
    MUST(tn_create(&want, TN_F32, 1, &size));
    MUST(tn_create(&got, TN_F32, 1, &size));
    for (size_t p = 0; p < k; p++)
        for (size_t j = 0; j < n; j++)
            *tn_at(&copy, p, j) = *tn_at(view, p, j);
    for (size_t i = 0; i < size; i++)
        tn_f32(&got)[i] = 99.0f;
    tn_pack_b(tn_f32(&want), tn_f32(&copy), copy.stride[0], k, n,
              TN_NR);
    pack_b_strided(tn_f32(&got), tn_f32(view), view->stride[0],
                   view->stride[1], k, n);
    size_t i = 0;
    while (i < size && tn_f32(&got)[i] == tn_f32(&want)[i])
        i++;
    if (i < size)
        printf("FAIL %s, %zu x %zu: dst[%zu] is %g, expected %g\n", what,
               k, n, i, tn_f32(&got)[i], tn_f32(&want)[i]);
    tn_free(&copy);
    tn_free(&want);
    tn_free(&got);
    return i < size;
}

int main(void)
{
    static const size_t size[] = { 1, 7, 8, 9, 20 };
    int failures = 0;
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) {
            tn_tensor b, t;
            MUST(tn_create(&b, TN_F32, 2, (size_t[]){ size[i], size[j] }));
            MUST(tn_random(&b, 7));
            MUST(tn_transpose(&t, &b, 0, 1));
            failures += compare(&b, "plain");
            failures += compare(&t, "transposed");
            tn_free(&b);
        }
    printf("exercise 5.2: %d failures\n", failures);
    return failures != 0;
}
