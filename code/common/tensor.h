/* libtensor: the tensor type and its memory. */
#ifndef TN_TENSOR_H
#define TN_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#define TN_MAX_DIMS 4
#define TN_ALIGN 64 /* bytes, the start of every owned buffer */

// ANCHOR: status
typedef enum {
    TN_OK = 0,
    TN_ERR_ARG,      /* a null pointer, or a number out of range */
    TN_ERR_SHAPE,    /* the shapes do not fit together */
    TN_ERR_STRIDE,   /* this function needs neighbours in a row */
    TN_ERR_OVERFLOW, /* the size in bytes does not fit in size_t */
    TN_ERR_MEMORY,   /* the allocator returned nothing */
    TN_ERR_FILE      /* missing, cut off or not what we expect */
} tn_status;
// ANCHOR_END: status

typedef enum {
    TN_F32,
    TN_F16,  /* half precision, chapter 11 */
    TN_BF16, /* the upper half of an f32 */
    TN_I8
} tn_dtype;

// ANCHOR: tensor
typedef struct {
    int ndim;                      /* 1 to TN_MAX_DIMS */
    size_t shape[TN_MAX_DIMS];     /* elements in each dimension */
    ptrdiff_t stride[TN_MAX_DIMS]; /* elements between neighbours */
    void *data;                    /* the first element */
    tn_dtype dtype;
    int owner;                     /* 1 if tn_free releases data */
} tn_tensor;
// ANCHOR_END: tensor

/* Create a row-major tensor. The elements are not initialised. */
tn_status tn_create(tn_tensor *t, tn_dtype dtype, int ndim,
                    const size_t *shape);

/* Release the buffer if t owns it, and clear t. Safe to call twice. */
void tn_free(tn_tensor *t);

/* Views. A view uses the buffer of t and owns nothing. No element
   moves. view may be t itself only if t is a view too: a tensor that
   turned into a view would lose its buffer. */

/* Exchange dimensions d0 and d1. */
tn_status tn_transpose(tn_tensor *view, const tn_tensor *t, int d0,
                       int d1);

/* Keep count elements of dimension dim: start, start + step, and so on.
   A negative step walks backwards. */
tn_status tn_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step);

/* The same elements in the same order, in another shape. Returns
   TN_ERR_STRIDE when that is impossible without a copy. */
tn_status tn_reshape(tn_tensor *view, const tn_tensor *t, int ndim,
                     const size_t *shape);

/* Print an f32 tensor, row by row. */
void tn_print(const tn_tensor *t);

/* The number of elements. */
size_t tn_count(const tn_tensor *t);

/* Bytes per element. */
size_t tn_dtype_size(tn_dtype dtype);

/* Fill a two-dimensional f32 tensor with numbers from [-1, 1). */
tn_status tn_random(tn_tensor *t, uint64_t seed);

/* Set every element of a two-dimensional f32 tensor. */
tn_status tn_fill(tn_tensor *t, float value);

/* Set *product to a * b, or return 0 if it does not fit. */
int tn_mul_size(size_t a, size_t b, size_t *product);

const char *tn_strerror(tn_status s);

static inline float *tn_f32(const tn_tensor *t)
{
    return (float *)t->data;
}

// ANCHOR: at
/* The address of element (i, j) of a two-dimensional f32 tensor. */
static inline float *tn_at(const tn_tensor *t, size_t i, size_t j)
{
    return tn_f32(t) + (ptrdiff_t)i * t->stride[0]
                     + (ptrdiff_t)j * t->stride[1];
}
// ANCHOR_END: at

#endif
