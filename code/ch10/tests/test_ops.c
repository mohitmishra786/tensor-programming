/* Broadcasting against a plain index formula, for all shapes of up to
   four dimensions with sizes 1 to 3. */
#include "check.h"
#include "ops.h"

/* Element `index` of t in the shape of out: a missing dimension or one
   of size 1 always gives element 0. */
static float value(const tn_tensor *t, int ndim, const size_t *index)
{
    ptrdiff_t at = 0;
    for (int d = 0; d < t->ndim; d++) {
        size_t i = index[d + ndim - t->ndim];
        at += (ptrdiff_t)(t->shape[d] == 1 ? 0 : i) * t->stride[d];
    }
    return tn_f32(t)[at];
}

/* The operand gets size 1 where a bit of ones is set, and loses its
   first `fewer` dimensions. Its elements lie two apart. */
static tn_tensor operand(int ndim, const size_t *shape, int ones,
                         int fewer, float start)
{
    size_t s[TN_MAX_DIMS + 1], count = 1;
    int n = 0;
    for (int d = fewer; d < ndim; d++)
        count *= s[n++] = ones >> d & 1 ? 1 : shape[d];
    tn_tensor t;
    if (n == TN_MAX_DIMS) {
        MUST(tn_create(&t, TN_F32, n, s));
    } else {
        s[n++] = 2;
        MUST(tn_create(&t, TN_F32, n, s));
        count *= 2;
        t.ndim--; /* keep only the first of each pair */
    }
    for (size_t i = 0; i < count; i++)
        tn_f32(&t)[i] = start + (float)i;
    return t;
}

static int check(int ndim, const size_t *shape, int ones, int fewer)
{
    tn_tensor a = operand(ndim, shape, ones, fewer, 1.0f);
    tn_tensor b = operand(ndim, shape, ~ones, 0, 5.0f), out;
    MUST(tn_create(&out, TN_F32, ndim, shape));
    int bad = 0;
    for (int op = TN_ADD; op <= TN_DIV; op++) {
        MUST(tn_apply(&out, (tn_op)op, &a, &b));
        size_t index[TN_MAX_DIMS] = { 0 };
        for (size_t i = 0; i < tn_count(&out); i++) {
            float x = value(&a, ndim, index);
            float y = value(&b, ndim, index);
            float want = op == TN_ADD ? x + y : op == TN_SUB ? x - y
                       : op == TN_MUL ? x * y : x / y;
            bad += tn_f32(&out)[i] != want;
            int d = ndim - 1;
            while (d >= 0 && ++index[d] == shape[d])
                index[d--] = 0;
        }
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&out);
    return bad != 0;
}

static int refusals(void)
{
    tn_tensor a, b, wide;
    int bad = 0;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 4 }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ 3, 2 }));
    MUST(tn_fill(&a, 1.0f));
    MUST(tn_fill(&b, 1.0f));
    bad += tn_apply(&a, TN_ADD, &a, &b) != TN_ERR_SHAPE;
    /* a view that repeats its rows is no place for results */
    tn_tensor one = a;
    one.shape[0] = 1;
    one.owner = 0;
    MUST(tn_broadcast(&wide, &one, 2, (size_t[]){ 3, 4 }));
    bad += tn_apply(&wide, TN_ADD, &a, &a) != TN_ERR_STRIDE;
    /* fewer dimensions than the tensor has */
    bad += tn_broadcast(&wide, &a, 1, (size_t[]){ 4 }) != TN_ERR_ARG;
    /* the result may be one of the operands */
    bad += tn_apply(&a, TN_ADD, &a, &a) != TN_OK || *tn_f32(&a) != 2.0f;
    tn_free(&a);
    tn_free(&b);
    return bad;
}

int main(void)
{
    int failures = refusals(), cases = 0;
    for (int ndim = 1; ndim <= TN_MAX_DIMS; ndim++)
        for (int code = 0; code < 81; code++) {
            size_t shape[TN_MAX_DIMS];
            for (int d = 0, c = code; d < TN_MAX_DIMS; d++, c /= 3)
                shape[d] = (size_t)(c % 3) + 1;
            for (int ones = 0; ones < 1 << ndim; ones++)
                for (int fewer = 0; fewer < ndim; fewer++, cases++)
                    failures += check(ndim, shape, ones, fewer);
        }
    printf("%d pairs of shapes, %d failures\n", cases, failures);
    return failures != 0;
}
