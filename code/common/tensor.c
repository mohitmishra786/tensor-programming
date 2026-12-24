#include "tensor.h"

#include <stdlib.h>
#include <string.h>

size_t tn_dtype_size(tn_dtype dtype)
{
    switch (dtype) {
    case TN_F32: return 4;
    case TN_F16: return 2;
    case TN_BF16: return 2;
    case TN_I8: return 1;
    }
    return 0;
}

// ANCHOR: mul
int tn_mul_size(size_t a, size_t b, size_t *product)
{
    if (b != 0 && a > SIZE_MAX / b)
        return 0;
    *product = a * b;
    return 1;
}
// ANCHOR_END: mul

// ANCHOR: create
tn_status tn_create(tn_tensor *t, tn_dtype dtype, int ndim,
                    const size_t *shape)
{
    if (t == NULL || shape == NULL || ndim < 1 || ndim > TN_MAX_DIMS
        || tn_dtype_size(dtype) == 0)
        return TN_ERR_ARG;

    tn_tensor r = { .ndim = ndim, .dtype = dtype, .owner = 1 };
    size_t count = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        r.shape[d] = shape[d];
        r.stride[d] = (ptrdiff_t)count;
        if (!tn_mul_size(count, shape[d], &count))
            return TN_ERR_OVERFLOW;
    }
    size_t bytes;
    if (!tn_mul_size(count, tn_dtype_size(dtype), &bytes)
        || bytes > PTRDIFF_MAX)
        return TN_ERR_OVERFLOW;

    /* posix_memalign accepts any size, so an access one element past
       the end is outside the block and AddressSanitizer reports it. */
    if (posix_memalign(&r.data, TN_ALIGN, bytes ? bytes : 1) != 0)
        return TN_ERR_MEMORY;
    *t = r;
    return TN_OK;
}
// ANCHOR_END: create

// ANCHOR: free
void tn_free(tn_tensor *t)
{
    if (t == NULL)
        return;
    if (t->owner)
        free(t->data);
    memset(t, 0, sizeof *t);
}
// ANCHOR_END: free

static int is_f32_matrix(const tn_tensor *t)
{
    return t != NULL && t->ndim == 2 && t->dtype == TN_F32;
}

tn_status tn_random(tn_tensor *t, uint64_t seed)
{
    if (!is_f32_matrix(t))
        return TN_ERR_ARG;
    for (size_t i = 0; i < t->shape[0]; i++)
        for (size_t j = 0; j < t->shape[1]; j++) {
            /* splitmix64, by Sebastiano Vigna, public domain */
            uint64_t z = (seed += 0x9e3779b97f4a7c15u);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
            z ^= z >> 31;
            /* 24 random bits: a multiple of 2^-23, stored exactly */
            *tn_at(t, i, j) = (float)(z >> 40) * 0x1p-23f - 1.0f;
        }
    return TN_OK;
}

tn_status tn_fill(tn_tensor *t, float value)
{
    if (!is_f32_matrix(t))
        return TN_ERR_ARG;
    for (size_t i = 0; i < t->shape[0]; i++)
        for (size_t j = 0; j < t->shape[1]; j++)
            *tn_at(t, i, j) = value;
    return TN_OK;
}

const char *tn_strerror(tn_status s)
{
    switch (s) {
    case TN_OK: return "ok";
    case TN_ERR_ARG: return "bad argument";
    case TN_ERR_SHAPE: return "shapes do not match";
    case TN_ERR_STRIDE: return "unsupported stride";
    case TN_ERR_OVERFLOW: return "size overflow";
    case TN_ERR_MEMORY: return "out of memory";
    case TN_ERR_FILE: return "cannot read the file";
    }
    return "unknown status";
}
