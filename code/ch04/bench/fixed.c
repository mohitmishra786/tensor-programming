/* The order ijk on arrays whose shape the compiler knows. */
#include "bench.h"
#include "check.h"

enum { N = 1024, PART = 32 };

void product(float c[restrict N][N], float a[restrict N][N],
             float b[restrict N][N]);

// ANCHOR: fixed
void product(float c[restrict N][N], float a[restrict N][N],
             float b[restrict N][N])
{
    for (int i = 0; i < PART; i++)
        for (int j = 0; j < N; j++)
            for (int p = 0; p < N; p++)
                c[i][j] += a[i][p] * b[p][j];
}
// ANCHOR_END: fixed

static float a[N][N], b[N][N], c[N][N];

static void work(void *unused)
{
    (void)unused;
    product(c, a, b);
    tn_keep(c);
}

int main(int argc, char **argv)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            a[i][j] = (float)(i + j) / N;
            b[i][j] = (float)(i - j) / N;
        }
    tn_stats s = tn_measure(work, NULL);
    double count = (double)PART * N * N;
    printf("%s,%.4f,%.4f,%.4f,%.4f\n", argc > 1 ? argv[1] : "cc",
           s.median / count, s.q1 / count, s.q3 / count, s.min / count);
    return 0;
}
