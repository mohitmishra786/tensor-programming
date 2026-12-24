/* The integer functions against the same calculation in double */
#include "check.h"

#include "../arena.h"
#include "../trained.h"

static int failures;

static void check(int ok, const char *what)
{
    if (!ok) {
        printf("FAIL %s\n", what);
        failures++;
    }
}

static void test_numbers(void)
{
    tn_tensor r;
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ 2, 5000 }));
    MUST(tn_random(&r, 3));
    int bad = 0, bad_factor = 0;
    for (size_t i = 0; i < 5000; i++) {
        /* up to 200, so that some products are too large */
        q16 a = (q16)((double)*tn_at(&r, 0, i) * 200.0 * 65536.0);
        q16 b = (q16)((double)*tn_at(&r, 1, i) * 200.0 * 65536.0);
        double exact = (double)a * b / 65536.0; /* at most 48 bits */
        exact = fmin(floor(exact + 0.5), INT32_MAX);
        exact = fmax(exact, INT32_MIN);
        bad += (double)q16_mul(a, b) != exact;
        double by = ldexp(fabs((double)*tn_at(&r, 0, i)) + 1e-6,
                          (int)(i % 20) - 14);
        factor f = factor_from(by);
        bad_factor += f.m < 1 << 30;
        int32_t x = b / 1000;
        bad_factor += fabs(times(x, f) - x * by) > 0.5001;
    }
    check(bad == 0, "q16_mul rounds and saturates");
    check(bad_factor == 0, "times is x * factor, rounded");
    factor one = factor_from(1.0 - 0x1p-40);
    check(times(12345, one) == 12345, "a factor just below 1");
    check(shift_round(-3, 1) == -1 && shift_round(3, 1) == 2,
          "a half is rounded up");
    check(sat16(40000) == 32767 && sat16(-40000) == -32768, "sat16");
    tn_free(&r);
}

static void test_silu(const small_net *s)
{
    double worst = 0.0;
    int large = 0;
    for (int z = -32768; z < 32768; z++) {
        double x = z / 2048.0, want = x / (1.0 + exp(-x)) * 2048.0;
        double error = fabs(small_silu(s->silu, (int16_t)z) - want);
        if (z >= -8 * 2048 && z < 8 * 2048)
            worst = fmax(worst, error);
        else
            large += error > 6.0; /* 8 / (1 + exp(8)) is 5.5 units */
    }
    printf("silu from the table: at most %.2f units wrong\n", worst);
    /* half a unit each for the table, the line and the rounding */
    check(worst <= 1.6, "silu from the table");
    check(large == 0, "silu outside the table");
}

static void test_net(const small_net *s, const net *n)
{
    static int label[POINTS];
    int right = 0;
    tn_tensor x;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, SMALL_IN }));
    new_points(&x, label);
    double worst = 0.0, unit = 0.0;
    for (size_t j = 0; j < tn_count(&n->w2); j++)
        unit = fmax(unit, fabs((double)tn_f32(&n->w2)[j]) / 127.0);
    for (size_t i = 0; i < POINTS; i++) {
        int16_t q[SMALL_IN], h[SMALL_HIDDEN];
        int32_t y[SMALL_CLASSES];
        for (size_t k = 0; k < SMALL_IN; k++)
            q[k] = to_q11((double)*tn_at(&x, i, k));
        right += small_run(s, q, h, y) == label[i];
        for (size_t c = 0; c < SMALL_CLASSES; c++) {
            double want = (double)tn_f32(&n->b2)[c];
            for (size_t j = 0; j < SMALL_HIDDEN; j++) {
                double z = (double)tn_f32(&n->b1)[j];
                for (size_t k = 0; k < SMALL_IN; k++)
                    z += (double)*tn_at(&x, i, k)
                         * (double)*tn_at(&n->w1, j, k);
                want += z / (1.0 + exp(-z))
                        * (double)*tn_at(&n->w2, c, j);
            }
            worst = fmax(worst, fabs(y[c] * unit / 2048.0 - want));
        }
    }
    printf("%d of %d points right, logits at most %.2f wrong\n", right,
           POINTS, worst);
    check(right >= POINTS * 9 / 10, "the integer network");
    /* a limit that we chose, not a derived bound */
    check(worst < 1.0, "the logits of the integer network");
    tn_free(&x);
}

static void test_arena(void)
{
    static _Alignas(8) unsigned char memory[64];
    arena a = { memory, sizeof memory, 0, 0 };
    unsigned char *p = arena_take(&a, 3), *q = arena_take(&a, 16);
    check(p == memory && q == memory + 8, "the parts are aligned");
    check(arena_take(&a, 41) == NULL, "a part that is too large");
    check(arena_take(&a, SIZE_MAX) == NULL, "SIZE_MAX bytes");
    check(arena_take(&a, 40) != NULL, "the last 40 bytes");
    a.used = 0;
    check(arena_take(&a, 64) == memory, "everything was given back");
    check(a.most == 64, "the largest use");
}

int main(void)
{
    static small_net s;
    net n = trained_net();
    small_from(&s, &n);
    test_numbers();
    test_silu(&s);
    test_net(&s, &n);
    test_arena();
    net_free(&n);
    if (!failures)
        puts("appendix B: all tests passed");
    return failures != 0;
}
