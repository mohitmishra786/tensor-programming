/* The time for one more token at several positions, with the cache and
   with everything computed again. Six layers with random weights. */
#include "../random_layer.h"
#include "bench.h"

typedef struct {
    tn_state s;
    tn_layer w[6];
    tn_tensor start, x;
    size_t from, rows; /* the tokens to run */
} job;

static void run(void *arg)
{
    job *j = arg;
    tn_tensor part;
    MUST(tn_slice(&part, &j->x, 0, 0, j->rows, 1));
    memcpy(part.data, tn_at(&j->start, j->from, 0),
           j->rows * stories.dim * sizeof(float));
    for (size_t l = 0; l < stories.layers; l++)
        MUST(tn_run_layer(&j->s, l, &j->w[l], &part, j->from));
    tn_keep(part.data);
}

int main(void)
{
    job j = { .rows = stories.context };
    MUST(tn_state_create(&j.s, &stories));
    j.s.threads = 1;
    for (uint64_t l = 0; l < stories.layers; l++)
        j.w[l] = random_layer(&stories, l + 1);
    j.start = random_matrix(stories.context, stories.dim, 1.0f, 99);
    MUST(tn_create(&j.x, TN_F32, 2, j.start.shape));
    run(&j); /* fills the cache for all positions */
    puts("position,way,ms,q1,q3,min");
    for (size_t p = 1; p <= stories.context; p *= 2)
        for (int cache = 0; cache < 2; cache++) {
            j.from = cache ? p - 1 : 0;
            j.rows = cache ? 1 : p;
            tn_stats t = tn_measure(run, &j);
            printf("%zu,%s,%.4f,%.4f,%.4f,%.4f\n", p,
                   cache ? "cache" : "again", t.median / 1e6,
                   t.q1 / 1e6, t.q3 / 1e6, t.min / 1e6);
            fflush(stdout);
        }
    for (size_t l = 0; l < stories.layers; l++)
        free_layer(&j.w[l]);
    tn_free(&j.start);
    tn_free(&j.x);
    tn_state_free(&j.s);
    return 0;
}
