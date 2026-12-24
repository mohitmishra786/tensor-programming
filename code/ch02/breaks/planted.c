/* Six bugs. Usage: planted row | end | late | uninit | align | leak */
#include "check.h"
#include "matmul.h"

static tn_tensor zeros(size_t rows, size_t cols)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_fill(&t, 0.0f));
    return t;
}

// ANCHOR: write
/* Set every element to 1. The last column is one too far. */
static void ones(tn_tensor *t)
{
    for (size_t i = 0; i < t->shape[0]; i++)
        for (size_t j = 0; j <= t->shape[1]; j++)
            *tn_at(t, i, j) = 1.0f;
}
// ANCHOR_END: write

// ANCHOR: row
static void past_the_row(void)
{
    tn_tensor a = zeros(3, 4), top;
    MUST(tn_slice(&top, &a, 0, 0, 2, 1)); /* rows 0 and 1 */
    ones(&top);
    tn_print(&a);
    tn_free(&a);
}
// ANCHOR_END: row

static void past_the_end(void)
{
    tn_tensor a = zeros(3, 4);
    ones(&a);
    tn_free(&a);
}

static void too_late(void)
{
    tn_tensor a = zeros(3, 4);
    float *first = tn_at(&a, 0, 0);
    tn_free(&a);
    printf("%g\n", *first);
}

// ANCHOR: uninit
/* C = C + A * B, but nobody has set C to zero. */
static void not_set(void)
{
    tn_tensor a = zeros(2, 2), b = zeros(2, 2), c;
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ 2, 2 }));
    MUST(tn_matmul_ref(&c, &a, &b));
    if (*tn_at(&c, 0, 0) != 0.0f)
        puts("the product of zeros is not zero");
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
}
// ANCHOR_END: uninit

// ANCHOR: align
/* A file with a header of 5 bytes, then floats. */
static void crooked(void)
{
    static const unsigned char file[13]
        = { "TN01\n\0\0\x80\x3f\0\0\0\x40" }; /* 1 and 2 */
    const float *data = (const float *)(const void *)(file + 5);
    printf("%g %g\n", data[0], data[1]);
}
// ANCHOR_END: align

static void forgotten(void)
{
    tn_tensor a = zeros(3, 4);
    a = zeros(1, 1); /* the first buffer has no owner now */
    tn_free(&a);
}

int main(int argc, char **argv)
{
    static const struct {
        const char *name;
        void (*run)(void);
    } bugs[] = {
        { "row", past_the_row },  { "end", past_the_end },
        { "late", too_late },     { "uninit", not_set },
        { "align", crooked },     { "leak", forgotten },
    };
    for (size_t i = 0; i < sizeof bugs / sizeof bugs[0]; i++)
        if (argc > 1 && strcmp(argv[1], bugs[i].name) == 0)
            bugs[i].run();
    return 0;
}
