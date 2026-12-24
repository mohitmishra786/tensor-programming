/* Test for exercise 1.2. */
#include "check.h"

int is_contiguous(const tn_tensor *t);

static int failures;

static void expect(const tn_tensor *t, int want, const char *what)
{
    if (is_contiguous(t) != want) {
        printf("FAIL %s: expected %d\n", what, want);
        failures++;
    }
}

int main(void)
{
    tn_tensor t, v, w;
    MUST(tn_create(&t, TN_F32, 3, (size_t[]){ 4, 5, 6 }));
    expect(&t, 1, "a new tensor");
    MUST(tn_transpose(&v, &t, 0, 1));
    expect(&v, 0, "two dimensions exchanged");
    MUST(tn_slice(&v, &t, 0, 1, 2, 1));
    expect(&v, 1, "two whole blocks");
    MUST(tn_slice(&v, &t, 1, 0, 2, 1));
    expect(&v, 0, "two rows of each block");
    MUST(tn_slice(&v, &t, 2, 0, 5, 1));
    expect(&v, 0, "five of six columns");
    MUST(tn_slice(&v, &t, 0, 3, 4, -1));
    expect(&v, 0, "backwards");
    MUST(tn_slice(&w, &t, 0, 2, 1, 1));
    MUST(tn_slice(&v, &w, 1, 3, 1, 1));
    MUST(tn_slice(&w, &v, 2, 1, 4, 1));
    expect(&w, 1, "part of a single row");
    MUST(tn_slice(&w, &v, 2, 1, 1, 1));
    expect(&w, 1, "a single element");
    MUST(tn_slice(&w, &t, 1, 0, 0, 1));
    expect(&w, 1, "no elements");
    tn_free(&t);
    printf("exercise 1.2: %d failures\n", failures);
    return failures != 0;
}
