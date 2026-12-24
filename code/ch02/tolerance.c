/* Three ways to decide whether a dot product is right, on five cases. */
#include "check.h"
#include "sums.h"

static void judge(const char *name, float got, const float *x,
                  const float *y, size_t n)
{
    double exact = 0.0, size = 0.0;
    for (size_t i = 0; i < n; i++) {
        double term = (double)x[i] * y[i];
        exact += term;
        size += fabs(term);
    }
    // ANCHOR: rules
    double error = fabs(got - exact);
    int fixed = error <= 1e-6;
    int relative = error <= 1e-5 * fabs(exact);
    int bound = error <= tn_gamma((double)n, 0x1p-24) * size;
    // ANCHOR_END: rules
    printf("%-22s %8.1e  %-6s  %-8s  %s\n", name, error,
           fixed ? "pass" : "fail", relative ? "pass" : "fail",
           bound ? "pass" : "fail");
}

int main(void)
{
    enum { N = 1000, LONG = 100000 };
    tn_tensor x, y, small, zero;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, LONG }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, LONG }));
    MUST(tn_create(&small, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_create(&zero, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    const float *a = tn_f32(&x), *b = tn_f32(&y);
    float *s = tn_f32(&small), *z = tn_f32(&zero);
    for (size_t i = 0; i < N; i++) {
        s[i] = a[i] * 0x1p-24f;
        /* the second half takes back what the first half added */
        z[i] = i < N / 2 ? b[i] : -b[i - N / 2];
    }
    for (size_t i = 0; i < N / 2; i++)
        s[i + N / 2] = s[i];

    puts("case                      error  1e-6    relative  bound");
    judge("right", dot_chain(a, b, N), a, b, N);
    judge("right, sum near zero", dot_chain(s, z, N), s, z, N);
    puts("");
    /* these forget the first term */
    judge("wrong", dot_chain(a + 1, b + 1, N - 1), a, b, N);
    judge("wrong, small numbers", dot_chain(s + 1, b + 1, N - 1), s, b,
          N);
    judge("wrong, 100000 terms", dot_chain(a + 1, b + 1, LONG - 1), a, b,
          LONG);
    tn_free(&x);
    tn_free(&y);
    tn_free(&small);
    tn_free(&zero);
    return 0;
}
