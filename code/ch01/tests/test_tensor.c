/* Tests of tensor.c and view.c. */
#include "check.h"

static int failures, reshapes, possible;

static void expect(int ok, const char *what)
{
    if (!ok) {
        printf("FAIL %s\n", what);
        failures++;
    }
}

static void test_create(void)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 4, (size_t[]){ 2, 3, 4, 5 }));
    expect(t.stride[0] == 60 && t.stride[1] == 20 && t.stride[2] == 5
               && t.stride[3] == 1, "row-major strides");
    expect((uintptr_t)t.data % TN_ALIGN == 0, "alignment");
    expect(tn_count(&t) == 120, "count");
    tn_free(&t);
    expect(t.data == NULL, "tn_free clears the tensor");
    tn_free(&t);

    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ 0, 5 }));
    expect(tn_count(&t) == 0, "an empty tensor");
    tn_free(&t);

    size_t big = (size_t)1 << 32;
    expect(tn_create(&t, TN_F32, 2, (size_t[]){ big, big })
               == TN_ERR_OVERFLOW, "the count overflows");
    expect(tn_create(&t, TN_F32, 1, (size_t[]){ SIZE_MAX / 4 + 2 })
               == TN_ERR_OVERFLOW, "the bytes overflow");
    expect(tn_create(&t, TN_F32, 5, (size_t[]){ 1, 1, 1, 1, 1 })
               == TN_ERR_ARG, "five dimensions");
}

/* The offsets of all elements in row-major order. */
static size_t offsets(const tn_tensor *t, ptrdiff_t *out)
{
    size_t n = tn_count(t);
    for (size_t e = 0; e < n; e++) {
        size_t rest = e;
        out[e] = 0;
        for (int d = t->ndim - 1; d >= 0; d--) {
            out[e] += (ptrdiff_t)(rest % t->shape[d]) * t->stride[d];
            rest /= t->shape[d];
        }
    }
    return n;
}

/* Find the answer in another way. If strides exist, each one is the
   distance between element 0 and the element with a single 1 in its
   index. Try those strides on all elements. */
static void test_reshape(const tn_tensor *t, int ndim,
                         const size_t *shape)
{
    ptrdiff_t want[64], got[64];
    size_t n = offsets(t, want), step = 1;
    tn_tensor r = { .ndim = ndim }, v;
    for (int d = ndim - 1; d >= 0; d--) {
        r.shape[d] = shape[d];
        r.stride[d] = shape[d] > 1 ? want[step] - want[0] : 0;
        step *= shape[d];
    }
    if (step != n)
        return;
    offsets(&r, got);
    int can = memcmp(want, got, n * sizeof *want) == 0;
    tn_status s = tn_reshape(&v, t, ndim, shape);
    reshapes++;
    possible += can;
    expect(s == (can ? TN_OK : TN_ERR_STRIDE), "reshape status");
    if (s == TN_OK) {
        offsets(&v, got);
        expect(memcmp(want, got, n * sizeof *want) == 0,
               "reshape keeps the order");
        expect(!v.owner && v.data == t->data, "reshape makes a view");
    }
}

static void all_reshapes(const tn_tensor *t)
{
    size_t n = tn_count(t), s[4];
    for (s[0] = 1; s[0] <= n; s[0]++)
        for (s[1] = 1; s[1] <= n; s[1]++)
            for (s[2] = 1; s[2] <= n; s[2]++) {
                size_t part = s[0] * s[1] * s[2];
                if (part > n || n % part != 0)
                    continue;
                s[3] = n / part;
                test_reshape(t, 4, s);
            }
    test_reshape(t, 1, &n);
}

static void test_views(void)
{
    tn_tensor t, v, w;
    MUST(tn_create(&t, TN_F32, 3, (size_t[]){ 4, 3, 4 }));
    for (size_t i = 0; i < 48; i++)
        tn_f32(&t)[i] = (float)i;
    all_reshapes(&t);
    for (int d0 = 0; d0 < 3; d0++)
        for (int d1 = 0; d1 < 3; d1++) {
            MUST(tn_transpose(&v, &t, d0, d1));
            all_reshapes(&v);
            MUST(tn_transpose(&w, &v, d0, d1));
            expect(memcmp(w.stride, t.stride, sizeof t.stride) == 0,
                   "two transposes cancel");
        }
    for (int d = 0; d < 3; d++) {
        MUST(tn_slice(&v, &t, d, 0, 2, 2));
        all_reshapes(&v);
        MUST(tn_slice(&v, &t, d, 2, 3, -1));
        all_reshapes(&v);
        MUST(tn_slice(&v, &t, d, 1, 1, 1));
        all_reshapes(&v);
    }
    MUST(tn_slice(&v, &t, 0, 3, 2, -2));
    expect(tn_f32(&v)[0] == 36 && tn_f32(&v)[v.stride[0]] == 12,
           "a backward slice");
    expect(tn_slice(&v, &t, 0, 3, 3, -2) == TN_ERR_ARG,
           "a slice that starts before 0");
    expect(tn_slice(&v, &t, 0, 0, 3, PTRDIFF_MAX) == TN_ERR_ARG,
           "a step that would overflow");
    expect(tn_reshape(&v, &t, 1, (size_t[]){ 47 }) == TN_ERR_SHAPE,
           "a reshape to another count");
    expect(tn_transpose(&t, &t, 0, 1) == TN_ERR_ARG
               && tn_slice(&t, &t, 0, 0, 1, 1) == TN_ERR_ARG
               && tn_reshape(&t, &t, 1, (size_t[]){ 48 }) == TN_ERR_ARG,
           "an owner cannot become its own view");
    MUST(tn_slice(&v, &t, 1, 3, 0, 1));
    MUST(tn_reshape(&w, &v, 2, (size_t[]){ 0, 9 }));
    tn_free(&v);
    expect(t.data != NULL && tn_f32(&t)[47] == 47,
           "freeing a view leaves the buffer");
    tn_free(&t);
}

/* The offsets in figure 1.3. */
_Static_assert(sizeof(void *) != 8
                   || (offsetof(tn_tensor, shape) == 8
                       && offsetof(tn_tensor, stride) == 40
                       && offsetof(tn_tensor, data) == 72
                       && offsetof(tn_tensor, dtype) == 80
                       && offsetof(tn_tensor, owner) == 84
                       && sizeof(tn_tensor) == 88),
               "figure 1.3 shows another layout");

int main(void)
{
    test_create();
    test_views();
    printf("%d reshapes tried, %d possible without a copy, "
           "%d failures\n", reshapes, possible, failures);
    return failures != 0;
}
