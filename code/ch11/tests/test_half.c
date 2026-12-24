/* The 16-bit floats: all values, the rounding, and the dot products. */
#include "check.h"
#include "half.h"

static float (*const from[])(uint16_t) = { tn_from_f16, tn_from_bf16 };
static uint16_t (*const to[])(float) = { tn_to_f16, tn_to_bf16 };

/* Every value survives the way to f32 and back. A float between two
   neighbours goes to the nearer one, and from the middle to the even
   one. */
static int test_values(int f)
{
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; h++) {
        float x = from[f]((uint16_t)h);
        uint16_t back = to[f](x);
        if (isnan(x)) {
            bad += !isnan(from[f](back));
            continue;
        }
        bad += back != h;
        float y = from[f]((uint16_t)(h + 1));
        if (isinf(x) || isinf(y) || isnan(y) || (h & 0x7fff) == 0x7fff)
            continue;
        float middle = (float)(((double)x + (double)y) / 2);
        uint32_t even = h + (h & 1);
        bad += to[f](middle) != even;
        bad += to[f](nextafterf(middle, x)) != h;
        bad += to[f](nextafterf(middle, y)) != h + 1;
    }
    bad += !isinf(from[f](to[f](INFINITY))) || to[f](-0.0f) != 0x8000;
    return bad;
}

static int test_limits(void)
{
    int bad = tn_from_f16(tn_to_f16(65504.0f)) != 65504.0f;
    bad += tn_from_f16(tn_to_f16(65519.0f)) != 65504.0f;
    bad += !isinf(tn_from_f16(tn_to_f16(65520.0f)));
    bad += tn_from_f16(tn_to_f16(0x1p-24f)) != 0x1p-24f;
    bad += tn_from_f16(tn_to_f16(0x1p-25f)) != 0.0f;
    bad += tn_from_bf16(tn_to_bf16(1e30f)) == INFINITY;
    return bad;
}

static int test_dots(size_t n)
{
    int bad = 0;
    for (int f = 0; f < 2; f++) {
        tn_tensor w, x, h, back;
        size_t shape[] = { 1, n };
        MUST(tn_create(&w, TN_F32, 2, shape));
        MUST(tn_create(&back, TN_F32, 2, shape));
        MUST(tn_create(&x, TN_F32, 2, shape));
        MUST(tn_create(&h, f ? TN_BF16 : TN_F16, 2, shape));
        MUST(tn_random(&w, n));
        MUST(tn_random(&x, n + 1));
        MUST(tn_convert(&h, &w));
        MUST(tn_convert(&back, &h));
        double sum = 0.0, size = 0.0;
        for (size_t i = 0; i < n; i++) {
            double t = (double)tn_f32(&back)[i] * (double)tn_f32(&x)[i];
            sum += t;
            size += fabs(t);
        }
        float got = (f ? tn_dot_bf16 : tn_dot_f16)(h.data, tn_f32(&x),
                                                   n);
        bad += !(fabs((double)got - sum)
                 <= tn_gamma((double)n + 1, 0x1p-24) * size);
        tn_free(&w);
        tn_free(&back);
        tn_free(&x);
        tn_free(&h);
    }
    return bad;
}

int main(void)
{
    int failures = test_values(0) + test_values(1) + test_limits();
    for (int isa = 0; isa < 2; isa++) {
        MUST(tn_use_isa(isa ? tn_best_isa() : TN_ISA_C));
        for (size_t n = 0; n < 200; n++)
            failures += test_dots(n);
    }
    printf("16-bit floats: %d failures\n", failures);
    return failures != 0;
}
