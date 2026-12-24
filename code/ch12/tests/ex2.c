/* Test for exercise 12.2. */
#include "check.h"

void mask(tn_tensor *score, size_t pos);

int main(void)
{
    int failures = 0;
    for (size_t rows = 1; rows <= 4; rows++)
        for (size_t pos = 0; pos <= 5; pos += 5) {
            tn_tensor s;
            MUST(tn_create(&s, TN_F32, 2,
                           (size_t[]){ rows, pos + rows }));
            MUST(tn_fill(&s, 1.0f));
            mask(&s, pos);
            int bad = 0;
            for (size_t t = 0; t < rows; t++)
                for (size_t j = 0; j < pos + rows; j++) {
                    int hidden = *tn_at(&s, t, j) == -INFINITY;
                    bad += hidden != (j > pos + t);
                }
            if (bad) {
                printf("FAIL %zu new tokens at position %zu: %d wrong "
                       "elements\n", rows, pos, bad);
                failures++;
            }
            tn_free(&s);
        }
    printf("exercise 12.2: %d failures\n", failures);
    return failures != 0;
}
