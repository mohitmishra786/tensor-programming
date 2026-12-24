/* Test for exercise 2.2: one right copy and five wrong ones. The wrong
   ones use a number from the shape where a stride belongs. They stay
   inside a 9 x 17 buffer, so the sanitizers do not give them away. */
#include "check.h"

typedef void (*copy_fn)(tn_tensor *dst, const tn_tensor *src);

int copy_is_right(copy_fn copy);

/* Copy with the given strides in place of the real ones. */
static void with(tn_tensor *dst, const tn_tensor *src, ptrdiff_t dr,
                 ptrdiff_t dc, ptrdiff_t sr, ptrdiff_t sc)
{
    for (size_t i = 0; i < src->shape[0]; i++)
        for (size_t j = 0; j < src->shape[1]; j++)
            tn_f32(dst)[(ptrdiff_t)i * dr + (ptrdiff_t)j * dc]
                = tn_f32(src)[(ptrdiff_t)i * sr + (ptrdiff_t)j * sc];
}

#define DR dst->stride[0]
#define DC dst->stride[1]
#define SR src->stride[0]
#define SC src->stride[1]
#define COLS (ptrdiff_t)src->shape[1]

static void right(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, DR, DC, SR, SC);
}

static void dense_source(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, DR, DC, COLS, SC);
}

static void dense_target(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, COLS, DC, SR, SC);
}

static void no_column_stride(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, DR, 1, SR, 1);
}

static void one_row_stride(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, DR, DC, DR, SC);
}

static void one_column_stride(tn_tensor *dst, const tn_tensor *src)
{
    with(dst, src, DR, SC, SR, SC);
}

int main(void)
{
    static const struct {
        const char *name;
        copy_fn run;
        int right;
    } copies[] = {
        { "a right copy", right, 1 },
        { "columns used as row stride of the source", dense_source, 0 },
        { "columns used as row stride of the target", dense_target, 0 },
        { "column strides ignored", no_column_stride, 0 },
        { "row stride of the target used for both", one_row_stride, 0 },
        { "column stride of the source used for both",
          one_column_stride, 0 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof copies / sizeof copies[0]; i++)
        if (copy_is_right(copies[i].run) != copies[i].right) {
            printf("FAIL %s: your test says %s\n", copies[i].name,
                   copies[i].right ? "wrong" : "right");
            failures++;
        }
    printf("exercise 2.2: %d failures\n", failures);
    return failures != 0;
}
