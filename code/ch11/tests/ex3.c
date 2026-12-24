/* Test for exercise 11.3. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

int32_t dot_u8(const uint8_t *u, const int8_t *w, size_t n);
int32_t dot_with_zero(const uint8_t *u, int zero, const int8_t *w,
                      int32_t sum_w, size_t n);

static int calls;

int32_t dot_u8(const uint8_t *u, const int8_t *w, size_t n)
{
    int32_t sum = 0;
    calls++;
    for (size_t i = 0; i < n; i++)
        sum += u[i] * w[i];
    return sum;
}

int main(void)
{
    enum { N = 200 };
    uint8_t u[N];
    int8_t w[N];
    int failures = 0;
    for (int zero = 0; zero <= 255; zero += 51) {
        int32_t want = 0, sum_w = 0;
        for (int i = 0; i < N; i++) {
            u[i] = (uint8_t)(i * 37 % 256);
            w[i] = (int8_t)(i * 91 % 255 - 100);
            want += (u[i] - zero) * w[i];
            sum_w += w[i];
        }
        calls = 0;
        int32_t got = dot_with_zero(u, zero, w, sum_w, N);
        if (got != want || calls != 1) {
            printf("FAIL zero = %d: got %d with %d calls of dot_u8, "
                   "expected %d with 1\n", zero, got, calls, want);
            failures++;
        }
    }
    printf("exercise 11.3: %d failures\n", failures);
    return failures != 0;
}
