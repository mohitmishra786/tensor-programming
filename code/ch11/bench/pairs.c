/* Eight int8 rows times 64 int8 rows, with sdot for each pair of rows
   and with smmla for two pairs at a time. */
#include "../pairs.h"
#include "bench.h"
#include "check.h"
#include "cpu.h"
#include "quant.h"

enum { M = 8, ROWS = 64, COLS = 768, TIMES = 20 };

#if HAVE_PAIRS
static int8_t x[M][COLS], w[ROWS][COLS];
static int8_t px[M / 2][2 * COLS], pw[ROWS / 2][2 * COLS];
static int32_t y[M][ROWS];

static void with_sdot(void *arg)
{
    (void)arg;
    tn_dot_i8_fn *dot = tn_current_dot_i8();
    for (int t = 0; t < TIMES; t++) {
        for (int j = 0; j < ROWS; j++)
            for (int i = 0; i < M; i++)
                y[i][j] = dot(x[i], w[j], COLS);
        tn_keep(y);
    }
}

static void store(int i, int j, const int32_t s[4])
{
    y[i][j] = s[0];
    y[i][j + 1] = s[1];
    y[i + 1][j] = s[2];
    y[i + 1][j + 1] = s[3];
}

static void unpacked(void *arg)
{
    int32_t s[4];
    (void)arg;
    for (int t = 0; t < TIMES; t++) {
        for (int j = 0; j < ROWS; j += 2)
            for (int i = 0; i < M; i += 2) {
                pair_unpacked(x[i], x[i + 1], w[j], w[j + 1], COLS, s);
                store(i, j, s);
            }
        tn_keep(y);
    }
}

/* w is packed once and for all, x for each product */
static void packed(void *arg)
{
    int32_t s[4];
    (void)arg;
    for (int t = 0; t < TIMES; t++) {
        for (int i = 0; i < M; i += 2)
            pack_pair(x[i], x[i + 1], px[i / 2], COLS);
        for (int j = 0; j < ROWS; j += 2)
            for (int i = 0; i < M; i += 2) {
                pair_product(px[i / 2], pw[j / 2], COLS, s);
                store(i, j, s);
            }
        tn_keep(y);
    }
}

static void report(const char *name, void (*work)(void *))
{
    tn_stats t = tn_measure(work, NULL);
    double each = (double)M * ROWS * COLS * TIMES;
    printf("%s,%.5f,%.5f,%.5f,%.5f\n", name, t.median / each,
           t.q1 / each, t.q3 / each, t.min / each);
}
#endif

int main(void)
{
    puts("way,ns_per_multiply_add,q1,q3,min");
#if HAVE_PAIRS
    if (!tn_cpu_features().i8mm)
        return 0;
    for (int j = 0; j < COLS; j++) {
        for (int i = 0; i < M; i++)
            x[i][j] = (int8_t)((i * 31 + j * 17) % 255 - 127);
        for (int i = 0; i < ROWS; i++)
            w[i][j] = (int8_t)((i * 13 + j * 29) % 255 - 127);
    }
    for (int j = 0; j < ROWS; j += 2)
        pack_pair(w[j], w[j + 1], pw[j / 2], COLS);
    report("sdot", with_sdot);
    report("smmla", unpacked);
    report("\"smmla, packed\"", packed);
#endif
    return 0;
}
