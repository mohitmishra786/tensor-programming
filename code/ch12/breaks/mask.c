/* Which outputs change when the last of five tokens changes? With the
   right mask only the last one. */
#include "../plain.h"

int main(void)
{
    enum { ROWS = 5 };
    tn_config c = { .dim = 32, .hidden = 64, .layers = 1, .heads = 4,
                    .kv_heads = 4, .vocab = 1, .context = ROWS };
    tn_layer w = random_layer(&c, 1);
    tn_tensor r = random_matrix(ROWS, c.dim, 1.0f, 99);
    puts("token              0      1      2      3      4");
    for (size_t ahead = 0; ahead < 2; ahead++) {
        double x[ROWS * 32], y[ROWS * 32];
        for (size_t i = 0; i < ROWS * c.dim; i++)
            x[i] = y[i] = (double)tn_f32(&r)[i];
        for (size_t i = 0; i < c.dim; i++)
            y[(ROWS - 1) * c.dim + i] += 1.0;
        plain_layer(&c, &w, x, ROWS, ahead);
        plain_layer(&c, &w, y, ROWS, ahead);
        printf("%s", ahead ? "one too far  " : "right mask   ");
        for (size_t t = 0; t < ROWS; t++) {
            int same = memcmp(x + t * c.dim, y + t * c.dim,
                              c.dim * sizeof *x) == 0;
            printf("%7s", same ? "same" : "new");
        }
        puts("");
    }
    free_layer(&w);
    tn_free(&r);
    return 0;
}
