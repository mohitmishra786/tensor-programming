/* Three ways to calculate a dot product of 1000 numbers in Q16.16. The
   errors are in units of 1/65536. */
#include "check.h"
#include "fixed.h"

enum { N = 1000, TIMES = 100 };

int main(void)
{
    static q16 a[N], b[N];
    double sum[3] = { 0.0 }, square[3] = { 0.0 };
    tn_tensor r;
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ 2 * TIMES, N }));
    MUST(tn_random(&r, 1)); /* from -1 to 1 */
    for (size_t t = 0; t < TIMES; t++) {
        int64_t exact = 0, way[3] = { 0 };
        for (size_t i = 0; i < N; i++) {
            a[i] = (q16)(*tn_at(&r, 2 * t, i) * 65536.0f);
            b[i] = (q16)(*tn_at(&r, 2 * t + 1, i) * 65536.0f);
            exact += (int64_t)a[i] * b[i];
            way[0] += ((int64_t)a[i] * b[i]) >> 16;
            way[1] += q16_mul(a[i], b[i]);
        }
        way[2] = q16_dot(a, b, N);
        for (int w = 0; w < 3; w++) {
            double error = (double)(way[w] * 65536 - exact) / 65536.0;
            sum[w] += error;
            square[w] += error * error;
        }
    }
    static const char *const name[3] = {
        "shift each product", "round each product", "round the sum"
    };
    puts("                     mean error  typical size");
    for (int w = 0; w < 3; w++)
        printf("%-20s %10.1f %13.1f\n", name[w], sum[w] / TIMES,
               sqrt(square[w] / TIMES));
    tn_free(&r);
    return 0;
}
