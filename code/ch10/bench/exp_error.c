/* The error of exp for every float from -104 to 89. */
#include "../../ch08/team.h"
#include "../ulp.h"
#include "nn.h"
#include "vexp.h"

#include <stdio.h>

typedef void function(const float *x, float *y, size_t n);

static void library(const float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] = expf(x[i]);
}

/* The largest error and its place, and how often the result is the
   float next to the exact value. */
typedef struct {
    double worst;
    float at;
    double exact;
} report;

static report try_all(function *f)
{
    enum { N = 1024 };
    report all = { 0.0, 0.0f, 0.0 };
    double count = 0.0;
    for (int sign = 0; sign < 2; sign++) {
        /* below 2^-26 every version returns 1 */
        int64_t start = tn_bits_of(0x1p-26f);
        int64_t end = tn_bits_of(sign ? 104.0f : 89.0f);
#pragma omp parallel
        {
            float x[N], y[N];
            report mine = { 0.0, 0.0f, 0.0 };
#pragma omp for schedule(static) reduction(+ : count)
            for (int64_t block = start; block < end; block += N) {
                for (int i = 0; i < N; i++)
                    x[i] = tn_float_of((uint32_t)(block + i)
                                       | (uint32_t)sign << 31);
                f(x, y, N);
                for (int i = 0; i < N; i++) {
                    double e = exp((double)x[i]), u = ulps(y[i], e);
                    if (u > mine.worst) {
                        mine.worst = u;
                        mine.at = x[i];
                    }
                    mine.exact += y[i] == (float)e;
                }
                count += N;
            }
#pragma omp critical
            {
                all.exact += mine.exact;
                if (mine.worst > all.worst) {
                    all.worst = mine.worst;
                    all.at = mine.at;
                }
            }
        }
    }
    all.exact /= count;
    return all;
}

int main(void)
{
    static const struct {
        const char *name;
        function *f;
    } way[] = { { "expf of the C library", library },
                { "plain C", tn_exp_c },
#if defined(__x86_64__)
                { "vectors", tn_exp_avx2 } };
#else
                { "vectors", tn_exp_neon } };
#endif
    puts("version,largest_error_ulp,at,nearest_float");
    for (size_t w = 0; w < sizeof way / sizeof way[0]; w++) {
        report r = try_all(way[w].f);
        printf("\"%s\",%.4f,%.9g,%.4f\n", way[w].name, r.worst,
               (double)r.at, r.exact);
        fflush(stdout);
    }
    return 0;
}
