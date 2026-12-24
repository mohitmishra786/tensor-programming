/* A product with a known answer, to test an emulator before it is used
   to test anything else. Row i of A is i + 1, and column j of B is
   j + 1. So element (i, j) of the product is k (i + 1) (j + 1). */
#include "check.h"

#include "wide.h"

int main(void)
{
    enum { K = 3 };
    static float a[K * 64], b[K * 192], c[64 * 192];
    wide_kernel list[2];
    size_t count = wide_kernels(list);
    int bad = count == 0;
    for (size_t w = 0; w < count; w++) {
        size_t mr = list[w].mr, nr = list[w].nr, right = 0;
        for (size_t i = 0; i < K * mr; i++)
            a[i] = (float)(i % mr + 1);
        for (size_t j = 0; j < K * nr; j++)
            b[j] = (float)(j % nr + 1);
        memset(c, 0, sizeof c);
        list[w].run(K, a, b, c, (ptrdiff_t)nr, mr, nr);
        for (size_t i = 0; i < mr * nr; i++)
            right += c[i] == (float)(K * (i / nr + 1) * (i % nr + 1));
        printf("%-18s %4zu of %4zu numbers right\n", list[w].name,
               right, mr * nr);
        bad |= right != mr * nr;
    }
    return bad;
}
