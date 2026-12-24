/* Walk down one column again and again, for Cachegrind to count.
   Usage: column ROWS STEP ROUNDS, with STEP elements between rows. */
#include "check.h"
#include "count.h"

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    size_t rows = strtoul(argv[1], NULL, 10);
    size_t step = strtoul(argv[2], NULL, 10);
    size_t rounds = strtoul(argv[3], NULL, 10);
    if (rows == 0 || step == 0)
        return 2;
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, step }));
    MUST(tn_random(&t, 1));
    const float *x = tn_f32(&t);
    float sum = 0.0f;
    CACHEGRIND_START_INSTRUMENTATION;
    // ANCHOR: column
    for (size_t r = 0; r < rounds; r++)
        for (size_t i = 0; i < rows; i++)
            sum += x[i * step];
    // ANCHOR_END: column
    CACHEGRIND_STOP_INSTRUMENTATION;
    printf("%g\n", sum);
    tn_free(&t);
    return 0;
}
