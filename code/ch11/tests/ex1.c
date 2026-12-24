/* Test for exercise 11.1. */
#include "../maddubs.h"

#include <stdio.h>
#include <stdlib.h>

void wrong_input(uint8_t a[32], int8_t b[32]);
int safe_limit(void);

static int saturates(int m)
{
    for (int sign = -1; sign <= 1; sign += 2) {
        uint8_t a[2] = { 255, 255 };
        int8_t b[2] = { (int8_t)(sign * m), (int8_t)(sign * m) };
        if (maddubs(a, b) != 2 * 255 * sign * m)
            return 1;
    }
    return 0;
}

int main(void)
{
    uint8_t a[32];
    int8_t b[32];
    int exact = 0, sum = 0, failures = 0, m = safe_limit();
    wrong_input(a, b);
    for (int i = 0; i < 32; i++)
        exact += a[i] * b[i];
    for (int i = 0; i < 32; i += 2)
        sum += maddubs(a + i, b + i);
    if (abs(exact - sum) < 100000) {
        printf("FAIL exact %d, with maddubs %d\n", exact, sum);
        failures++;
    }
    if (m < 1 || m > 126 || saturates(m) || !saturates(m + 1)) {
        printf("FAIL safe_limit: %d\n", m);
        failures++;
    }
    printf("exercise 11.1: %d failures\n", failures);
    return failures != 0;
}
