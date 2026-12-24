/* Test for exercise 1.1: every small slice, checked element by
   element. */
#include "check.h"

tn_status my_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step);

int main(void)
{
    tn_tensor t, v;
    int failures = 0;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ 5, 5 }));
    MUST(tn_random(&t, 1));
    for (int dim = 0; dim < 2; dim++)
        for (size_t start = 0; start <= 6; start++)
            for (size_t count = 0; count <= 6; count++)
                for (ptrdiff_t step = -6; step <= 6; step++) {
                    if (step == 0)
                        continue;
                    ptrdiff_t last = (ptrdiff_t)start
                                     + ((ptrdiff_t)count - 1) * step;
                    int legal = count == 0
                                    ? start <= 5
                                    : start < 5 && last >= 0 && last < 5;
                    tn_status s = my_slice(&v, &t, dim, start, count,
                                           step);
                    int bad = (s == TN_OK) != legal;
                    for (size_t j = 0; legal && !bad && j < count; j++) {
                        size_t from = (size_t)((ptrdiff_t)start
                                               + (ptrdiff_t)j * step);
                        for (size_t o = 0; o < 5; o++)
                            bad |= dim == 0
                                       ? tn_at(&v, j, o)
                                             != tn_at(&t, from, o)
                                       : tn_at(&v, o, j)
                                             != tn_at(&t, o, from);
                    }
                    bad |= legal && v.owner;
                    if (bad && failures++ < 5)
                        printf("FAIL dim %d, start %zu, count %zu, "
                               "step %td\n", dim, start, count, step);
                }
    if (my_slice(&v, &t, 0, 1, 3, PTRDIFF_MAX) != TN_ERR_ARG) {
        puts("FAIL a huge step was accepted");
        failures++;
    }
    tn_free(&t);
    printf("exercise 1.1: %d failures\n", failures);
    return failures != 0;
}
