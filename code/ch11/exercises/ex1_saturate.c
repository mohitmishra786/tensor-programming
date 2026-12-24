/* Exercise 11.1. Find the input that saturates.
 *
 * _mm256_maddubs_epi16 multiplies unsigned bytes a by signed bytes b,
 * and adds neighbours in 16 bits. The test uses the model of it in
 * code/ch11/maddubs.h, so it runs on every processor.
 *     wrong_input  fill a and b so that the dot product of 32 pairs is
 *                  off by at least 100000
 *     safe_limit   the largest m so that no input saturates when all b
 *                  are between -m and m
 *     make exercise CH=11 N=1
 */
#include <stdint.h>

void wrong_input(uint8_t a[32], int8_t b[32]);
int safe_limit(void);

void wrong_input(uint8_t a[32], int8_t b[32])
{
    for (int i = 0; i < 32; i++) {
        a[i] = 100;
        b[i] = 100;
    }
}

int safe_limit(void)
{
    return 127;
}
