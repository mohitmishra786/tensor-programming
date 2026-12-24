/* Test for exercise 1.3. */
#include <stdint.h>
#include <stdio.h>

int matrix_bytes(size_t rows, size_t cols, size_t *bytes);

int main(void)
{
    static const struct {
        size_t rows, cols;
        int fits;
    } cases[] = {
        { 3, 4, 1 },
        { 0, 4, 1 },
        { 4, 0, 1 },
        { 1, 1, 1 },
        { 1000000, 1000000, 1 },
        { (size_t)1 << 32, (size_t)1 << 32, 0 },
        { (size_t)1 << 33, ((size_t)1 << 30) + 1, 0 },
        { SIZE_MAX / 4 + 2, 1, 0 },
        { SIZE_MAX, SIZE_MAX, 0 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        size_t rows = cases[i].rows, cols = cases[i].cols, bytes = 1;
        int ok = matrix_bytes(rows, cols, &bytes);
        if (ok != cases[i].fits
            || (ok && bytes != rows * cols * sizeof(float))) {
            printf("FAIL %zu x %zu: %s, %zu bytes\n", rows, cols,
                   ok ? "accepted" : "refused", bytes);
            failures++;
        }
    }
    printf("exercise 1.3: %d failures\n", failures);
    return failures != 0;
}
