/* Short dot products: the rest one by one, or with a mask */
#include "../wide.h"
#include "bench.h"
#include "check.h"

enum { CALLS = 20000 };
static float a[256], b[256], sum;
static size_t n;

static void rest(void *arg)
{
    (void)arg;
    for (int i = 0; i < CALLS; i++) {
        sum = wide_dot_rest(a, b, n);
        tn_keep(&sum);
    }
}
static void mask(void *arg)
{
    (void)arg;
    for (int i = 0; i < CALLS; i++) {
        sum = wide_dot_mask(a, b, n);
        tn_keep(&sum);
    }
}

int main(void)
{
    size_t w = wide_lanes();
    puts("n,way,ns_per_call,q1,q3,min");
    if (w == 0)
        return 0;
    for (int i = 0; i < 256; i++)
        a[i] = b[i] = (float)i / 256.0f;
    const size_t size[] = { 2 * w, 2 * w + 1, 2 * w + w / 2, 3 * w - 1,
                            3 * w };
    for (size_t i = 0; i < 5; i++) {
        n = size[i];
        tn_stats r = tn_measure(rest, NULL), m = tn_measure(mask, NULL);
        printf("%zu,one by one,%.3f,%.3f,%.3f,%.3f\n", n,
               r.median / CALLS, r.q1 / CALLS, r.q3 / CALLS,
               r.min / CALLS);
        printf("%zu,mask,%.3f,%.3f,%.3f,%.3f\n", n, m.median / CALLS,
               m.q1 / CALLS, m.q3 / CALLS, m.min / CALLS);
    }
    return 0;
}
