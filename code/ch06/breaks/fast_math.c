/* Built with -ffast-math: count the values that are not numbers. */
#include <stdio.h>
#include <stdlib.h>

// ANCHOR: count
static int count_nan(const float *x, int n)
{
    int count = 0;
    for (int i = 0; i < n; i++)
        count += x[i] != x[i]; /* true only for NaN */
    return count;
}
// ANCHOR_END: count

int main(void)
{
    /* read as text, so that the compiler cannot know the values */
    const char *text[] = { "1", "nan", "2", "nan" };
    float x[4];
    for (int i = 0; i < 4; i++)
        x[i] = strtof(text[i], NULL);
    printf("found %d of 2\n", count_nan(x, 4));
    return 0;
}
