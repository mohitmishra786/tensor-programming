/* One large weight, with one scale for the matrix and one per row. */
#include "check.h"
#include "quant.h"

static void show(const int8_t *q)
{
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 4; j++)
            printf("%5d", q[4 * i + j]);
        puts("");
    }
}

int main(void)
{
    static float w[8] = { 0.10f, -0.20f, 0.30f, 40.0f,
                          0.15f, 0.05f,  -0.10f, 0.12f };
    int8_t q[8];
    float scale = tn_q8_row(w, q, 8);
    printf("one scale, %.4f\n", (double)scale);
    show(q);
    float s0 = tn_q8_row(w, q, 4), s1 = tn_q8_row(w + 4, q + 4, 4);
    printf("\na scale per row, %.4f and %.4f\n", (double)s0, (double)s1);
    show(q);
    return 0;
}
