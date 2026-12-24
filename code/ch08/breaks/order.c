/* The same million floats, added by 1 to 4 threads, and the same product
   with 1 to 4 threads. The totals of the threads are added in the order
   of the threads, so that every run prints the same. */
#include "../team.h"
#include "check.h"
#include "pack.h"

#include <string.h>

int main(void)
{
    enum { N = 1000000, SIDE = 300 };
    tn_tensor x, a, b, c, first = { 0 };
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&x, 1));
    const float *v = tn_f32(&x);
    double exact = 0.0;
    for (size_t i = 0; i < N; i++)
        exact += (double)v[i];
    printf("%-22s%.6f\n", "in double precision", exact);
    for (int threads = 1; threads <= 4; threads++) {
        float total[4] = { 0.0f }, sum = 0.0f;
#pragma omp parallel for num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (size_t i = part(N, t, threads);
                 i < part(N, t + 1, threads); i++)
                total[t] += v[i];
        for (int t = 0; t < threads; t++)
            sum += total[t];
        printf("%d %-20s%.6f\n", threads,
               threads == 1 ? "thread" : "threads", (double)sum);
    }
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ SIDE, SIDE }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ SIDE, SIDE }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    int same = 0;
    for (int threads = 1; threads <= 4; threads++) {
        tn_workspace work = { .threads = threads };
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ SIDE, SIDE }));
        MUST(tn_fill(&c, 0.0f));
        MUST(tn_matmul(&c, &a, &b, &work));
        tn_workspace_free(&work);
        if (threads == 1) {
            first = c;
            continue;
        }
        same += memcmp(tn_f32(&c), tn_f32(&first),
                       SIDE * SIDE * sizeof(float)) == 0;
        tn_free(&c);
    }
    printf("\nproducts with 2 to 4 threads that equal the one of 1 "
           "thread: %d\n", same);
    tn_free(&first);
    tn_free(&x);
    tn_free(&a);
    tn_free(&b);
    return same != 3;
}
